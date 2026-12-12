"""Tests for user registration, bcrypt authentication, sessions, password resets, and workspace isolation."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth import AuthService
from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from services import MaterialService, QAService
from storage import Database
from utils.error_utils import AuthenticationError, AuthorizationError, ValidationError


@pytest.fixture
def env_services(tmp_path: Path):
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_auth_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=2 * 1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="INFO",
        db_path=tmp_path / "data" / "app.db",
        session_ttl_hours=24,
        reset_token_ttl_minutes=15,
        reset_outbox_dir=tmp_path / "outbox",
    )
    db = Database(cfg.resolved_db_path())
    auth = AuthService(db, cfg)
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    qa = QAService(db, cfg, materials)
    return cfg, db, auth, materials, qa


def test_registration_validation_bcrypt_hashing_and_login_logout(env_services):
    _, db, auth, _, _ = env_services

    with pytest.raises(ValidationError, match="Full name"):
        auth.register_user("A", "a@astu.edu.et", "StrongPass1")
    with pytest.raises(ValidationError, match="valid email"):
        auth.register_user("Alice", "not-an-email", "StrongPass1")
    with pytest.raises(ValidationError, match="at least 8"):
        auth.register_user("Alice", "alice@astu.edu.et", "Short1")
    with pytest.raises(ValidationError, match="letter and one number"):
        auth.register_user("Alice", "alice@astu.edu.et", "OnlyLettersPass")

    user = auth.register_user("Alice Tesfaye", "Alice@ASTU.edu.et", "MySecretPass99", "Software Engineering")
    assert user.email == "alice@astu.edu.et"

    # Plaintext password must never be stored in DB
    with db.transaction() as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user.id,)).fetchone()
    assert row["password_hash"] != "MySecretPass99"
    assert row["password_hash"].startswith("$2")

    # Duplicate email rejected
    with pytest.raises(ValidationError, match="already exists"):
        auth.register_user("Alice Two", "alice@astu.edu.et", "OtherPass99")

    # Wrong password returns generic error
    with pytest.raises(AuthenticationError, match="Invalid email or password"):
        auth.login_user("alice@astu.edu.et", "WrongPass99")

    # Valid login creates active session
    logged_user, token = auth.login_user("alice@astu.edu.et", "MySecretPass99")
    assert logged_user.id == user.id
    assert auth.authenticate_session(token).id == user.id

    # Logout revokes session
    auth.logout_session(token)
    assert auth.authenticate_session(token) is None


def test_session_expiration_profile_update_and_password_change(env_services):
    _, db, auth, _, _ = env_services
    user = auth.register_user("Beka Alemu", "beka@astu.edu.et", "PassWord123", "CS")
    _, token1 = auth.login_user("beka@astu.edu.et", "PassWord123")
    _, token2 = auth.login_user("beka@astu.edu.et", "PassWord123")

    # Update profile
    updated = auth.update_profile(
        user.id,
        name="Beka T. Alemu",
        email="beka.new@astu.edu.et",
        department="Computer Science",
        preferred_answer_style="exam_focused",
    )
    assert updated.name == "Beka T. Alemu"
    assert updated.email == "beka.new@astu.edu.et"
    assert updated.preferred_answer_style == "exam_focused"

    # Wrong current password blocked
    with pytest.raises(AuthenticationError, match="Current password is incorrect"):
        auth.change_password(user.id, "WrongCurrent1", "NewStrongPass2")

    # Password change revokes old sessions and returns a fresh active token
    fresh_token = auth.change_password(user.id, "PassWord123", "NewStrongPass2")
    assert auth.authenticate_session(token1) is None
    assert auth.authenticate_session(token2) is None
    assert auth.authenticate_session(fresh_token).id == user.id

    # Expired session is rejected
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    with db.transaction() as conn:
        conn.execute("UPDATE sessions SET expires_at = ? WHERE user_id = ?", (past, user.id))
    assert auth.authenticate_session(fresh_token) is None


def test_secure_password_reset_flow_single_use_and_expiry(env_services):
    _, db, auth, _, _ = env_services
    user = auth.register_user("Chaltu", "chaltu@astu.edu.et", "InitPass123")
    _, old_session = auth.login_user("chaltu@astu.edu.et", "InitPass123")

    # Unknown email still returns generic non-enumerating message
    unknown_res = auth.request_password_reset("nobody@astu.edu.et")
    assert unknown_res.delivery_channel == "noop"
    assert "If an account with that email exists" in unknown_res.message

    # Valid email writes single-use token to restricted outbox
    res = auth.request_password_reset("chaltu@astu.edu.et")
    assert res.delivery_channel == "outbox"
    assert res.outbox_file is not None and res.outbox_file.exists()
    reset_token = json.loads(res.outbox_file.read_text(encoding="utf-8"))["reset_token"]

    # Complete reset
    auth.confirm_password_reset(reset_token, "ResetPass456")
    # Prior sessions revoked
    assert auth.authenticate_session(old_session) is None
    # Single-use token cannot be reused
    with pytest.raises(AuthenticationError, match="Invalid or already used"):
        auth.confirm_password_reset(reset_token, "AnotherPass789")

    # New password works
    _, new_session = auth.login_user("chaltu@astu.edu.et", "ResetPass456")
    assert auth.authenticate_session(new_session).id == user.id

    # Expired token rejected
    res2 = auth.request_password_reset("chaltu@astu.edu.et")
    token2 = json.loads(res2.outbox_file.read_text(encoding="utf-8"))["reset_token"]
    expired_time = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    with db.transaction() as conn:
        conn.execute("UPDATE password_reset_tokens SET expires_at = ? WHERE user_id = ?", (expired_time, user.id))
    with pytest.raises(AuthenticationError, match="expired"):
        auth.confirm_password_reset(token2, "ExpiredTry999")


def test_strict_cross_user_isolation_across_docs_courses_conversations_and_notes(env_services):
    _, _, auth, materials, qa = env_services
    alice = auth.register_user("Alice", "alice@astu.edu.et", "AlicePass123")
    bob = auth.register_user("Bob", "bob@astu.edu.et", "BobPass123")

    alice_course = materials.create_course(alice.id, "CSE2101", "Algorithms", "Sem 1")
    materials.upload_documents(
        alice.id,
        [("alice_secret.txt", b"Alice private secret code is ALPHA-9981.", "text/plain")],
        course_id=alice_course.id,
    )
    alice_doc = materials.list_documents(alice.id)[0]
    alice_conv, _, _ = qa.ask_question(alice.id, "What is Alice secret code?")
    alice_note = qa.save_study_note(alice.id, "Secret Note", "ALPHA-9981", document_id=alice_doc.id)

    # Bob has an empty workspace and cannot see or access Alice's data
    assert materials.list_documents(bob.id) == []
    assert materials.list_courses(bob.id) == []
    assert qa.list_conversations(bob.id) == []
    assert qa.list_saved_notes(bob.id) == []

    with pytest.raises(AuthorizationError):
        materials.get_document(bob.id, alice_doc.id)
    with pytest.raises(AuthorizationError):
        materials.download_document(bob.id, alice_doc.id)
    with pytest.raises(AuthorizationError):
        materials.preview_document(bob.id, alice_doc.id)
    with pytest.raises(AuthorizationError):
        materials.rename_document(bob.id, alice_doc.id, "stolen.txt")
    with pytest.raises(AuthorizationError):
        materials.delete_document(bob.id, alice_doc.id)
    with pytest.raises(AuthorizationError):
        materials.rename_course(bob.id, alice_course.id, "Hijacked")
    with pytest.raises(AuthorizationError):
        materials.delete_course(bob.id, alice_course.id)
    with pytest.raises(AuthorizationError):
        qa.get_conversation(bob.id, alice_conv.id)
    with pytest.raises(AuthorizationError):
        qa.get_messages(bob.id, alice_conv.id)
    with pytest.raises(AuthorizationError):
        qa.delete_conversation(bob.id, alice_conv.id)
    with pytest.raises(AuthorizationError):
        qa.delete_saved_note(bob.id, alice_note.id)

    # Bob uploading his own file cannot retrieve Alice's chunks
    materials.upload_documents(
        bob.id,
        [("bob_notes.txt", b"Bob studies Physics mechanics and Newton laws.", "text/plain")],
    )
    _, bob_res, _ = qa.ask_question(bob.id, "What is ALPHA-9981?")
    assert all(s.filename != "alice_secret.txt" for s in bob_res.sources)


def test_login_remember_me_extends_session_ttl(env_services):
    _, db, auth, _, _ = env_services
    user = auth.register_user("Dawit Mekonnen", "dawit@astu.edu.et", "DawitPass123")

    _, short_tok = auth.login_user("dawit@astu.edu.et", "DawitPass123", remember_me=False)
    _, long_tok = auth.login_user("dawit@astu.edu.et", "DawitPass123", remember_me=True)

    from auth.service import _hash_token

    with db.transaction() as conn:
        short_row = conn.execute(
            "SELECT created_at, expires_at FROM sessions WHERE token_hash = ?",
            (_hash_token(short_tok),),
        ).fetchone()
        long_row = conn.execute(
            "SELECT created_at, expires_at FROM sessions WHERE token_hash = ?",
            (_hash_token(long_tok),),
        ).fetchone()

    short_hours = (
        datetime.fromisoformat(short_row["expires_at"]) - datetime.fromisoformat(short_row["created_at"])
    ).total_seconds() / 3600.0
    long_hours = (
        datetime.fromisoformat(long_row["expires_at"]) - datetime.fromisoformat(long_row["created_at"])
    ).total_seconds() / 3600.0

    assert 23.9 <= short_hours <= 24.1
    assert long_hours >= 167.9
    assert auth.authenticate_session(long_tok).id == user.id
