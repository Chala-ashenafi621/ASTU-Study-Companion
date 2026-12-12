"""Secure user registration, bcrypt authentication, session management, profile updates, and password resets."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import smtplib
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

import bcrypt

from config.prompts import ANSWER_STYLES, DEFAULT_ANSWER_STYLE
from config.settings import AppConfig
from storage.database import Database, utc_now_iso
from utils.error_utils import (
    AuthenticationError,
    AuthorizationError,
    UsageLimitError,
    ValidationError,
    redact_api_key,
)
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.auth")

EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
MIN_PASSWORD_LEN = 8
MAX_PASSWORD_LEN = 128
VALID_ROLES = {"student", "admin"}
VALID_ACCOUNT_STATUSES = {"active", "suspended"}


@dataclass(frozen=True)
class User:
    """Authenticated user account profile."""

    id: str
    name: str
    email: str
    department: str
    preferred_answer_style: str
    created_at: str
    updated_at: str
    role: str = "student"
    status: str = "active"
    ai_calls_used: int = 0


@dataclass(frozen=True)
class PasswordResetResult:
    """Outcome of a password reset request (never exposes secrets in UI message)."""

    message: str
    delivery_channel: str  # "smtp", "outbox", or "noop"
    outbox_file: Path | None = None


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _prepare_bcrypt_secret(password: str) -> bytes:
    """Pre-hash passwords with SHA-256 + base64 so arbitrary lengths/Unicode stay within bcrypt's 72-byte limit."""
    digest = hashlib.sha256(password.encode("utf-8")).digest()
    return base64.b64encode(digest)


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt with a random salt."""
    prepared = _prepare_bcrypt_secret(password)
    hashed = bcrypt.hashpw(prepared, bcrypt.gensalt(rounds=12))
    return hashed.decode("ascii")


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    if not password or not stored_hash:
        return False
    try:
        prepared = _prepare_bcrypt_secret(password)
        return bcrypt.checkpw(prepared, stored_hash.encode("ascii"))
    except ValueError:
        return False


def validate_name(name: str) -> str:
    cleaned = " ".join((name or "").split())
    if len(cleaned) < 2:
        raise ValidationError("Full name must be at least 2 characters long.")
    if len(cleaned) > 80:
        raise ValidationError("Full name must be 80 characters or fewer.")
    return cleaned


def validate_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not cleaned or not EMAIL_RE.match(cleaned) or len(cleaned) > 254:
        raise ValidationError("Please enter a valid email address.")
    return cleaned


def validate_password_strength(password: str) -> str:
    if not password:
        raise ValidationError("Password cannot be empty.")
    if len(password) < MIN_PASSWORD_LEN:
        raise ValidationError(f"Password must be at least {MIN_PASSWORD_LEN} characters long.")
    if len(password) > MAX_PASSWORD_LEN:
        raise ValidationError(f"Password must be {MAX_PASSWORD_LEN} characters or fewer.")
    if not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        raise ValidationError("Password must include at least one letter and one number.")
    return password


def _row_to_user(row) -> User:
    keys = row.keys()
    return User(
        id=row["id"],
        name=row["name"],
        email=row["email"],
        department=row["department"] or "",
        preferred_answer_style=row["preferred_answer_style"] or DEFAULT_ANSWER_STYLE,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        role=(row["role"] if "role" in keys and row["role"] else "student"),
        status=(row["status"] if "status" in keys and row["status"] else "active"),
        ai_calls_used=int(row["ai_calls_used"]) if "ai_calls_used" in keys and row["ai_calls_used"] is not None else 0,
    )


class AuthService:
    """Handles registration, login/logout, session checks, profile updates, and password resets."""

    def __init__(self, db: Database, config: AppConfig) -> None:
        self.db = db
        self.config = config

    def ensure_user_workspace(self, user_id: str) -> tuple[Path, Path]:
        """Ensure isolated data and vector index directories exist for the given user."""
        user_data_dir = self.config.data_dir / "users" / user_id
        user_chroma_dir = self.config.chroma_dir / "users" / user_id
        user_data_dir.mkdir(parents=True, exist_ok=True)
        user_chroma_dir.mkdir(parents=True, exist_ok=True)
        return user_data_dir, user_chroma_dir

    def register_user(
        self,
        name: str,
        email: str,
        password: str,
        department: str = "",
    ) -> User:
        """Create a new student account with a securely hashed password and isolated workspace."""
        clean_name = validate_name(name)
        clean_email = validate_email(email)
        validate_password_strength(password)
        clean_dept = " ".join((department or "").split())[:80]

        user_id = uuid.uuid4().hex
        now = utc_now_iso()
        pw_hash = hash_password(password)
        assigned_role = "admin" if (self.config.admin_email and clean_email == self.config.admin_email) else "student"

        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if existing is not None:
                raise ValidationError("An account with this email address already exists.")

            conn.execute(
                """
                INSERT INTO users (
                    id, name, email, password_hash, department, preferred_answer_style,
                    role, status, ai_calls_window_start, ai_calls_used, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, 0, ?, ?)
                """,
                (
                    user_id,
                    clean_name,
                    clean_email,
                    pw_hash,
                    clean_dept,
                    DEFAULT_ANSWER_STYLE,
                    assigned_role,
                    now,
                    now,
                    now,
                ),
            )
            self._insert_audit_log(
                conn,
                actor_user_id=user_id,
                target_user_id=user_id,
                event_type="user_registered",
                severity="info",
                details={"role": assigned_role},
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

        self.ensure_user_workspace(user_id)
        logger.info("Registered new user id=%s", user_id)
        return _row_to_user(row)

    def _create_session(self, conn, user_id: str, ttl_hours: int | None = None) -> str:
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)
        now_dt = datetime.now(timezone.utc)
        effective_ttl = ttl_hours if ttl_hours is not None else self.config.session_ttl_hours
        expires_dt = now_dt + timedelta(hours=effective_ttl)
        conn.execute(
            """
            INSERT INTO sessions (id, user_id, token_hash, expires_at, created_at, revoked_at)
            VALUES (?, ?, ?, ?, ?, NULL)
            """,
            (
                uuid.uuid4().hex,
                user_id,
                token_hash,
                expires_dt.isoformat(),
                now_dt.isoformat(),
            ),
        )
        return raw_token

    def login_user(self, email: str, password: str, remember_me: bool = False) -> tuple[User, str]:
        """Authenticate email and password, returning (User, raw_session_token)."""
        clean_email = validate_email(email)
        if not password:
            raise ValidationError("Please enter your password.")

        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?",
                (clean_email,),
            ).fetchone()
            if row is None or not verify_password(password, row["password_hash"]):
                raise AuthenticationError("Invalid email or password.")
            if (row["status"] or "active") != "active":
                raise AuthenticationError("Your account is currently suspended. Please contact an administrator.")

            session_ttl = max(self.config.session_ttl_hours, 24 * 7) if remember_me else self.config.session_ttl_hours
            token = self._create_session(conn, row["id"], ttl_hours=session_ttl)
            self._insert_audit_log(
                conn,
                actor_user_id=row["id"],
                target_user_id=row["id"],
                event_type="user_login",
                severity="info",
                details={"remember_me": bool(remember_me)},
            )
            user = _row_to_user(row)

        self.ensure_user_workspace(user.id)
        logger.info("User logged in id=%s", user.id)
        return user, token

    def authenticate_session(self, raw_token: str | None) -> User | None:
        """Validate an active session token and return the owning User, or None if invalid/expired."""
        if not raw_token or not raw_token.strip():
            return None

        token_hash = _hash_token(raw_token.strip())
        now_iso = utc_now_iso()
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT u.*, s.expires_at, s.revoked_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if row["revoked_at"] is not None:
                return None
            if (row["status"] or "active") != "active":
                return None
            if row["expires_at"] <= now_iso:
                conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE token_hash = ?",
                    (now_iso, token_hash),
                )
                return None
            return _row_to_user(row)

    def logout_session(self, raw_token: str | None) -> None:
        """Revoke the given session token if present."""
        if not raw_token or not raw_token.strip():
            return
        token_hash = _hash_token(raw_token.strip())
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE sessions SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL",
                (now, token_hash),
            )

    def get_user_by_id(self, user_id: str) -> User | None:
        """Fetch a user profile by ID."""
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return _row_to_user(row) if row is not None else None

    def update_profile(
        self,
        user_id: str,
        name: str,
        email: str,
        department: str = "",
        preferred_answer_style: str = DEFAULT_ANSWER_STYLE,
    ) -> User:
        """Update user profile information and default study preferences."""
        clean_name = validate_name(name)
        clean_email = validate_email(email)
        clean_dept = " ".join((department or "").split())[:80]
        if preferred_answer_style not in ANSWER_STYLES:
            raise ValidationError("Invalid preferred answer style.")

        now = utc_now_iso()
        with self.db.transaction() as conn:
            existing_email = conn.execute(
                "SELECT id FROM users WHERE email = ? AND id != ?",
                (clean_email, user_id),
            ).fetchone()
            if existing_email is not None:
                raise ValidationError("Another account is already using this email address.")

            cur = conn.execute(
                """
                UPDATE users
                SET name = ?, email = ?, department = ?, preferred_answer_style = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_name, clean_email, clean_dept, preferred_answer_style, now, user_id),
            )
            if cur.rowcount == 0:
                raise AuthenticationError("Account not found.")
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()

        return _row_to_user(row)

    def change_password(
        self,
        user_id: str,
        current_password: str,
        new_password: str,
    ) -> str:
        """Verify current password, set new password, revoke old sessions, and return a fresh session token."""
        if not current_password:
            raise ValidationError("Please enter your current password.")
        validate_password_strength(new_password)
        if current_password == new_password:
            raise ValidationError("New password must be different from your current password.")

        now = utc_now_iso()
        new_hash = hash_password(new_password)
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise AuthenticationError("Account not found.")
            if not verify_password(current_password, row["password_hash"]):
                raise AuthenticationError("Current password is incorrect.")

            conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (new_hash, now, user_id),
            )
            conn.execute(
                "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                (now, user_id),
            )
            fresh_token = self._create_session(conn, user_id)
            self._insert_audit_log(
                conn,
                actor_user_id=user_id,
                target_user_id=user_id,
                event_type="password_changed",
                severity="info",
                details={},
            )

        logger.info("Password changed and prior sessions revoked for user id=%s", user_id)
        return fresh_token

    def _deliver_reset_token(self, recipient_email: str, recipient_name: str, raw_token: str, expires_at: str) -> tuple[str, Path | None]:
        """Deliver a password reset token via SMTP when configured, or a restricted local outbox file."""
        if self.config.smtp_host:
            msg = EmailMessage()
            msg["Subject"] = "ASTU AI Assistant — Password Reset Code"
            msg["From"] = self.config.smtp_from or self.config.smtp_user or "noreply@astu-companion.local"
            msg["To"] = recipient_email
            msg.set_content(
                f"Hello {recipient_name},\n\n"
                f"Use the following password reset token within {self.config.reset_token_ttl_minutes} minutes:\n\n"
                f"{raw_token}\n\n"
                "If you did not request a password reset, you can safely ignore this message.\n"
            )
            with smtplib.SMTP(self.config.smtp_host, self.config.smtp_port, timeout=15) as server:
                server.starttls()
                if self.config.smtp_user and self.config.smtp_password:
                    server.login(self.config.smtp_user, self.config.smtp_password)
                server.send_message(msg)
            return "smtp", None

        outbox_dir = self.config.resolved_reset_outbox_dir()
        outbox_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(outbox_dir, 0o700)
        except OSError:
            pass

        safe_slug = re.sub(r"[^a-zA-Z0-9._-]", "_", recipient_email)
        outbox_file = outbox_dir / f"reset_{safe_slug}_{uuid.uuid4().hex[:8]}.json"
        payload = {
            "to": recipient_email,
            "subject": "ASTU AI Assistant Password Reset",
            "reset_token": raw_token,
            "expires_at": expires_at,
        }
        outbox_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            os.chmod(outbox_file, 0o600)
        except OSError:
            pass
        return "outbox", outbox_file

    def request_password_reset(self, email: str) -> PasswordResetResult:
        """
        Issue a single-use, expiring password reset token for the account if it exists.

        Always returns a non-enumerating generic message.
        """
        clean_email = validate_email(email)
        generic_msg = (
            "If an account with that email exists, password reset instructions have been sent. "
            f"Reset codes expire in {self.config.reset_token_ttl_minutes} minutes."
        )

        with self.db.transaction() as conn:
            row = conn.execute("SELECT id, name, email FROM users WHERE email = ?", (clean_email,)).fetchone()
            if row is None:
                return PasswordResetResult(message=generic_msg, delivery_channel="noop", outbox_file=None)

            now_dt = datetime.now(timezone.utc)
            now_iso = now_dt.isoformat()
            expires_iso = (now_dt + timedelta(minutes=self.config.reset_token_ttl_minutes)).isoformat()

            # Invalidate any previously issued unused tokens for this user.
            conn.execute(
                "UPDATE password_reset_tokens SET used_at = ? WHERE user_id = ? AND used_at IS NULL",
                (now_iso, row["id"]),
            )

            raw_token = secrets.token_urlsafe(24)
            conn.execute(
                """
                INSERT INTO password_reset_tokens (id, user_id, token_hash, expires_at, created_at, used_at)
                VALUES (?, ?, ?, ?, ?, NULL)
                """,
                (uuid.uuid4().hex, row["id"], _hash_token(raw_token), expires_iso, now_iso),
            )

        channel, outbox_file = self._deliver_reset_token(
            recipient_email=row["email"],
            recipient_name=row["name"],
            raw_token=raw_token,
            expires_at=expires_iso,
        )
        logger.info("Password reset token generated for user id=%s via %s", row["id"], channel)
        return PasswordResetResult(message=generic_msg, delivery_channel=channel, outbox_file=outbox_file)

    def confirm_password_reset(self, reset_token: str, new_password: str) -> None:
        """Verify a single-use reset token, update the user's password, and revoke active sessions."""
        cleaned_token = (reset_token or "").strip()
        if not cleaned_token:
            raise ValidationError("Please enter the password reset token.")
        validate_password_strength(new_password)

        token_hash = _hash_token(cleaned_token)
        now_iso = utc_now_iso()
        new_hash = hash_password(new_password)

        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT id, user_id, expires_at, used_at FROM password_reset_tokens WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            if row is None or row["used_at"] is not None:
                raise AuthenticationError("Invalid or already used password reset token.")
            if row["expires_at"] <= now_iso:
                raise AuthenticationError("This password reset token has expired. Please request a new one.")

            user_id = row["user_id"]
            conn.execute(
                "UPDATE password_reset_tokens SET used_at = ? WHERE id = ?",
                (now_iso, row["id"]),
            )
            conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (new_hash, now_iso, user_id),
            )
            conn.execute(
                "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                (now_iso, user_id),
            )
            self._insert_audit_log(
                conn,
                actor_user_id=user_id,
                target_user_id=user_id,
                event_type="password_reset_completed",
                severity="info",
                details={},
            )

        logger.info("Password reset completed and sessions revoked for user id=%s", user_id)

    # --- Audit, Usage Quotas, Account Deletion & Administration ---

    def _insert_audit_log(
        self,
        conn,
        actor_user_id: str | None,
        target_user_id: str | None,
        event_type: str,
        severity: str = "info",
        details: dict | None = None,
    ) -> None:
        safe_details = dict(details or {})
        for forbidden in ("password", "password_hash", "api_key", "token", "secret"):
            safe_details.pop(forbidden, None)
        serialized = redact_api_key(json.dumps(safe_details), self.config.api_key)
        conn.execute(
            """
            INSERT INTO audit_logs (id, actor_user_id, target_user_id, event_type, severity, details_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (uuid.uuid4().hex, actor_user_id, target_user_id, event_type, severity, serialized, utc_now_iso()),
        )

    def record_audit_event(
        self,
        actor_user_id: str | None,
        target_user_id: str | None,
        event_type: str,
        severity: str = "info",
        details: dict | None = None,
    ) -> None:
        with self.db.transaction() as conn:
            self._insert_audit_log(conn, actor_user_id, target_user_id, event_type, severity, details)

    def record_system_event(
        self,
        user_id: str | None,
        event_type: str,
        status: str,
        message: str,
    ) -> None:
        safe_msg = redact_api_key((message or "")[:400], self.config.api_key)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO system_events (id, user_id, event_type, status, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (uuid.uuid4().hex, user_id, event_type, status, safe_msg, utc_now_iso()),
            )

    def consume_ai_quota(self, user_id: str) -> tuple[int, int]:
        """Increment user's hourly AI call counter and raise UsageLimitError if exceeded."""
        limit = self.config.max_ai_calls_per_hour
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT ai_calls_window_start, ai_calls_used, status FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                raise AuthenticationError("Account not found.")
            if (row["status"] or "active") != "active":
                raise AuthenticationError("Account is suspended.")

            win_start_raw = row["ai_calls_window_start"]
            used = int(row["ai_calls_used"] or 0)
            reset_window = True
            if win_start_raw:
                try:
                    win_dt = datetime.fromisoformat(win_start_raw)
                    if (now_dt - win_dt) < timedelta(hours=1):
                        reset_window = False
                except ValueError:
                    reset_window = True

            if reset_window:
                used = 1
                win_start_raw = now_iso
            else:
                if used >= limit:
                    raise UsageLimitError(
                        f"Hourly AI usage limit reached ({limit} requests/hour). Please wait before sending more AI requests."
                    )
                used += 1

            conn.execute(
                "UPDATE users SET ai_calls_window_start = ?, ai_calls_used = ? WHERE id = ?",
                (win_start_raw, used, user_id),
            )
            return used, limit

    def delete_own_account(self, user_id: str, current_password: str) -> None:
        """Verify password, permanently delete user data, workspace files, vectors, and write anonymized audit log."""
        if not current_password:
            raise ValidationError("Please enter your password to confirm account deletion.")

        with self.db.transaction() as conn:
            row = conn.execute("SELECT id, role, status, password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise AuthenticationError("Account not found.")
            if not verify_password(current_password, row["password_hash"]):
                raise AuthenticationError("Password is incorrect.")
            if row["role"] == "admin" and row["status"] == "active":
                other_admins = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND status = 'active' AND id != ?",
                    (user_id,),
                ).fetchone()["cnt"]
                if other_admins == 0:
                    raise ValidationError("Cannot delete the last active administrator account.")

            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            self._insert_audit_log(
                conn,
                actor_user_id=None,
                target_user_id=None,
                event_type="account_permanently_deleted",
                severity="warning",
                details={"anonymized_ref": hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]},
            )

        from rag.store import invalidate_chroma_caches

        invalidate_chroma_caches(self.config.chroma_dir / "users" / user_id)
        for workspace_dir in (
            (self.config.data_dir / "users" / user_id),
            (self.config.chroma_dir / "users" / user_id),
        ):
            if workspace_dir.exists():
                shutil.rmtree(workspace_dir, ignore_errors=True)
        logger.info("User account permanently deleted and workspace purged.")

    def _require_admin(self, actor_user_id: str) -> User:
        actor = self.get_user_by_id(actor_user_id)
        if actor is None or actor.status != "active":
            raise AuthenticationError("Active authenticated session required.")
        if actor.role != "admin":
            self.record_audit_event(
                actor_user_id=actor_user_id,
                target_user_id=None,
                event_type="unauthorized_admin_access_attempt",
                severity="warning",
                details={},
            )
            raise AuthorizationError("Administrator privileges are required for this action.")
        return actor

    def admin_list_users(self, actor_user_id: str) -> list[dict]:
        """Return safe account administration records (no password hashes or private documents)."""
        self._require_admin(actor_user_id)
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT u.id, u.name, u.email, u.department, u.role, u.status, u.ai_calls_used,
                       u.created_at, u.updated_at,
                       (SELECT COUNT(*) FROM documents d WHERE d.user_id = u.id) AS document_count,
                       (SELECT COALESCE(SUM(d.size_bytes), 0) FROM documents d WHERE d.user_id = u.id) AS storage_bytes,
                       (SELECT COUNT(*) FROM conversations c WHERE c.user_id = u.id) AS conversation_count
                FROM users u
                ORDER BY u.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def admin_set_user_status(self, actor_user_id: str, target_user_id: str, new_status: str) -> User:
        """Activate or suspend a user account; revokes sessions on suspension."""
        self._require_admin(actor_user_id)
        if new_status not in VALID_ACCOUNT_STATUSES:
            raise ValidationError(f"Invalid account status '{new_status}'.")
        if actor_user_id == target_user_id and new_status != "active":
            raise ValidationError("Administrators cannot suspend their own account.")

        now = utc_now_iso()
        with self.db.transaction() as conn:
            target = conn.execute("SELECT * FROM users WHERE id = ?", (target_user_id,)).fetchone()
            if target is None:
                raise ValidationError("Target user account not found.")
            if target["role"] == "admin" and new_status == "suspended":
                other_admins = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND status = 'active' AND id != ?",
                    (target_user_id,),
                ).fetchone()["cnt"]
                if other_admins == 0:
                    raise ValidationError("Cannot suspend the last active administrator.")

            conn.execute(
                "UPDATE users SET status = ?, updated_at = ? WHERE id = ?",
                (new_status, now, target_user_id),
            )
            if new_status == "suspended":
                conn.execute(
                    "UPDATE sessions SET revoked_at = ? WHERE user_id = ? AND revoked_at IS NULL",
                    (now, target_user_id),
                )
            self._insert_audit_log(
                conn,
                actor_user_id=actor_user_id,
                target_user_id=target_user_id,
                event_type=f"admin_user_{new_status}",
                severity="warning" if new_status == "suspended" else "info",
                details={"new_status": new_status},
            )
            updated = conn.execute("SELECT * FROM users WHERE id = ?", (target_user_id,)).fetchone()
        return _row_to_user(updated)

    def admin_set_user_role(self, actor_user_id: str, target_user_id: str, new_role: str) -> User:
        """Promote or demote a user's role with last-admin protection."""
        self._require_admin(actor_user_id)
        if new_role not in VALID_ROLES:
            raise ValidationError(f"Invalid role '{new_role}'.")
        if actor_user_id == target_user_id and new_role != "admin":
            raise ValidationError("Administrators cannot demote their own account.")

        now = utc_now_iso()
        with self.db.transaction() as conn:
            target = conn.execute("SELECT * FROM users WHERE id = ?", (target_user_id,)).fetchone()
            if target is None:
                raise ValidationError("Target user account not found.")
            if target["role"] == "admin" and new_role != "admin":
                other_admins = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND status = 'active' AND id != ?",
                    (target_user_id,),
                ).fetchone()["cnt"]
                if other_admins == 0:
                    raise ValidationError("Cannot demote the last active administrator.")

            conn.execute(
                "UPDATE users SET role = ?, updated_at = ? WHERE id = ?",
                (new_role, now, target_user_id),
            )
            self._insert_audit_log(
                conn,
                actor_user_id=actor_user_id,
                target_user_id=target_user_id,
                event_type="admin_role_updated",
                severity="warning",
                details={"previous_role": target["role"], "new_role": new_role},
            )
            updated = conn.execute("SELECT * FROM users WHERE id = ?", (target_user_id,)).fetchone()
        return _row_to_user(updated)

    def admin_get_system_health(self, actor_user_id: str) -> dict:
        """Return aggregated system metrics, processing failures, and non-sensitive error events."""
        self._require_admin(actor_user_id)
        with self.db.transaction() as conn:
            user_stats = conn.execute(
                """
                SELECT COUNT(*) AS total_users,
                       SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END) AS active_users,
                       SUM(CASE WHEN status = 'suspended' THEN 1 ELSE 0 END) AS suspended_users,
                       SUM(CASE WHEN role = 'admin' THEN 1 ELSE 0 END) AS admin_users,
                       COALESCE(SUM(ai_calls_used), 0) AS total_ai_calls_window
                FROM users
                """
            ).fetchone()
            doc_stats = conn.execute(
                """
                SELECT COUNT(*) AS total_documents,
                       SUM(CASE WHEN status = 'indexed' THEN 1 ELSE 0 END) AS indexed_documents,
                       SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_documents,
                       COALESCE(SUM(size_bytes), 0) AS total_storage_bytes,
                       COALESCE(SUM(chunk_count), 0) AS total_chunks
                FROM documents
                """
            ).fetchone()
            usage_stats = conn.execute(
                """
                SELECT (SELECT COUNT(*) FROM conversations) AS total_conversations,
                       (SELECT COUNT(*) FROM messages) AS total_messages,
                       (SELECT COUNT(*) FROM quiz_attempts) AS total_attempts,
                       (SELECT COUNT(*) FROM study_summaries) AS total_summaries,
                       (SELECT COUNT(*) FROM flashcards) AS total_flashcards
                """
            ).fetchone()
            failed_docs = conn.execute(
                """
                SELECT id, user_id, file_type, status, error_message, uploaded_at, updated_at
                FROM documents
                WHERE status = 'failed'
                ORDER BY updated_at DESC
                LIMIT 25
                """
            ).fetchall()
            recent_errors = conn.execute(
                """
                SELECT id, user_id, event_type, status, message, created_at
                FROM system_events
                WHERE status = 'error'
                ORDER BY created_at DESC
                LIMIT 25
                """
            ).fetchall()

        return {
            "users": dict(user_stats),
            "documents": dict(doc_stats),
            "usage": dict(usage_stats),
            "failed_documents": [dict(r) for r in failed_docs],
            "recent_errors": [dict(r) for r in recent_errors],
            "db_exists": self.db.db_path.exists(),
        }

    def admin_list_audit_logs(self, actor_user_id: str, limit: int = 100) -> list[dict]:
        """Return recent security/administration audit logs."""
        self._require_admin(actor_user_id)
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
        return [dict(r) for r in rows]
