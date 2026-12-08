"""Tests for Administration, Authorization, Usage Limits, Account Deletion, and Audit Logs (G1-G7)."""

from __future__ import annotations

import sys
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
from utils.error_utils import AuthenticationError, AuthorizationError, UsageLimitError, ValidationError


@pytest.fixture
def admin_ctx(tmp_path: Path):
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="super-secret-gemini-key-xyz",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_admin_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="INFO",
        db_path=tmp_path / "data" / "app.db",
        max_user_storage_bytes=150,
        max_user_documents=2,
        max_ai_calls_per_hour=2,
        admin_email="admin@astu.edu.et",
    )
    db = Database(cfg.resolved_db_path())
    auth = AuthService(db, cfg)
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    qa = QAService(db, cfg, materials, auth=auth)
    admin_user = auth.register_user("Admin User", "admin@astu.edu.et", "AdminPass123")
    student = auth.register_user("Student One", "student1@astu.edu.et", "StudentPass123")
    return cfg, db, auth, materials, qa, admin_user, student


def test_admin_role_enforcement_user_management_and_audit_logs(admin_ctx):
    cfg, _, auth, _, _, admin_user, student = admin_ctx

    assert admin_user.role == "admin"
    assert student.role == "student"

    # Student cannot access admin endpoints (and attempt is audit logged)
    with pytest.raises(AuthorizationError):
        auth.admin_list_users(student.id)
    with pytest.raises(AuthorizationError):
        auth.admin_set_user_status(student.id, admin_user.id, "suspended")
    with pytest.raises(AuthorizationError):
        auth.admin_get_system_health(student.id)

    # Admin cannot self-suspend or self-demote
    with pytest.raises(ValidationError):
        auth.admin_set_user_status(admin_user.id, admin_user.id, "suspended")
    with pytest.raises(ValidationError):
        auth.admin_set_user_role(admin_user.id, admin_user.id, "student")

    # Admin suspends student -> student sessions immediately invalidated and login blocked
    _, student_tok = auth.login_user("student1@astu.edu.et", "StudentPass123")
    assert auth.authenticate_session(student_tok) is not None

    auth.admin_set_user_status(admin_user.id, student.id, "suspended")
    assert auth.authenticate_session(student_tok) is None
    with pytest.raises(AuthenticationError, match="suspended"):
        auth.login_user("student1@astu.edu.et", "StudentPass123")

    # Reactivate and promote/demote
    auth.admin_set_user_status(admin_user.id, student.id, "active")
    promoted = auth.admin_set_user_role(admin_user.id, student.id, "admin")
    assert promoted.role == "admin"
    demoted = auth.admin_set_user_role(admin_user.id, student.id, "student")
    assert demoted.role == "student"

    # Admin user list and system health never expose password hashes, API keys, or private file contents
    users = auth.admin_list_users(admin_user.id)
    assert len(users) == 2
    assert all("password_hash" not in u for u in users)

    health = auth.admin_get_system_health(admin_user.id)
    assert health["users"]["total_users"] == 2
    assert cfg.api_key not in str(health)

    logs = auth.admin_list_audit_logs(admin_user.id)
    event_types = {l["event_type"] for l in logs}
    assert "unauthorized_admin_access_attempt" in event_types
    assert "admin_user_suspended" in event_types
    assert "admin_role_updated" in event_types


def test_usage_limits_storage_doc_count_and_ai_quota(admin_ctx):
    _, _, auth, materials, qa, _, student = admin_ctx

    # Upload 1 small file (ok)
    res1 = materials.upload_documents(student.id, [("a.txt", b"Short valid text.", "text/plain")])
    assert res1[0].status == "indexed"

    # Exceeding storage limit (150 bytes) returns UsageLimitError message
    res_big = materials.upload_documents(student.id, [("b.txt", b"x" * 200, "text/plain")])
    assert res_big[0].status == "error"
    assert "storage limit" in res_big[0].message.lower()

    # Upload 2nd small file (ok -> now 2 docs = max_user_documents)
    res2 = materials.upload_documents(student.id, [("c.txt", b"Second file text.", "text/plain")])
    assert res2[0].status == "indexed"

    # 3rd document blocked by max_user_documents=2
    res3 = materials.upload_documents(student.id, [("d.txt", b"Third.", "text/plain")])
    assert res3[0].status == "error"
    assert "Document limit reached" in res3[0].message

    # AI quota limit (2 calls/hour) enforced on Q&A
    qa.ask_question(student.id, "What is in a.txt?")
    qa.ask_question(student.id, "What is in c.txt?")
    with pytest.raises(UsageLimitError, match="Hourly AI usage limit"):
        qa.ask_question(student.id, "Third AI call should fail")


def test_permanent_account_deletion_purges_workspace_and_writes_anonymized_audit(admin_ctx):
    _, db, auth, materials, qa, admin_user, student = admin_ctx

    materials.upload_documents(student.id, [("private.txt", b"Secret study notes.", "text/plain")])
    qa.ask_question(student.id, "Summarize private.txt")
    user_data_dir = materials.user_data_dir(student.id)
    user_chroma_dir = materials.user_chroma_dir(student.id)
    assert user_data_dir.exists()
    assert user_chroma_dir.exists()

    # Wrong password cannot delete account
    with pytest.raises(AuthenticationError):
        auth.delete_own_account(student.id, "WrongPassword1")

    # Correct password deletes user, workspace dirs, DB rows, and retains anonymized audit log
    auth.delete_own_account(student.id, "StudentPass123")
    assert auth.get_user_by_id(student.id) is None
    assert not user_data_dir.exists()
    assert not user_chroma_dir.exists()

    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM documents WHERE user_id = ?", (student.id,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM conversations WHERE user_id = ?", (student.id,)).fetchone()[0] == 0

    logs = auth.admin_list_audit_logs(admin_user.id)
    del_logs = [l for l in logs if l["event_type"] == "account_permanently_deleted"]
    assert len(del_logs) == 1
    assert student.id not in del_logs[0]["details_json"]
    assert student.email not in del_logs[0]["details_json"]
