"""Streamlit AppTest tests for authenticated workspace, materials, chat, and error handling."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import streamlit as st
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import rag.models as rag_models
from auth import AuthService
from components.sidebar import _cached_sidebar_summary
from config.settings import AppConfig
from evaluate import LocalHashingEmbedding
from services import MaterialService
from storage import Database
from utils.cache_utils import get_user_data_version
from utils.error_utils import StudyCompanionError


def test_app_handles_missing_api_key_gracefully(monkeypatch):
    st.cache_resource.clear()

    def raise_missing_key():
        raise StudyCompanionError("Missing Gemini API key.")

    monkeypatch.setattr(config, "load_settings", raise_missing_key)
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Missing Gemini API key" in at.error[0].value


def test_app_requires_auth_and_runs_isolated_chat(monkeypatch, tmp_path: Path):
    st.cache_resource.clear()

    fake_cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_ui_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=(".pdf", ".txt", ".md", ".docx", ".pptx", ".csv", ".xlsx"),
        log_level="INFO",
        db_path=tmp_path / "data" / "test.db",
        reset_outbox_dir=tmp_path / "outbox",
    )

    def fake_configure_models(_cfg):
        Settings.llm = MockLLM()
        Settings.embed_model = LocalHashingEmbedding()

    monkeypatch.setattr(config, "load_settings", lambda: fake_cfg)
    monkeypatch.setattr(rag_models, "configure_models", fake_configure_models)

    # Pre-register one student and upload a study file into their private workspace
    db = Database(fake_cfg.resolved_db_path())
    auth_svc = AuthService(db, fake_cfg)
    user = auth_svc.register_user("Abebe Student", "abebe@astu.edu.et", "StudyPass123", "CSE")
    mat_svc = MaterialService(db, fake_cfg, configure_models_on_init=False)
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    mat_svc.upload_documents(
        user.id,
        [("syllabus.txt", b"Minimum lecture attendance is 80% and lab attendance is 100%.", "text/plain")],
    )

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    # Unauthenticated users cannot see chat input
    assert len(at.chat_input) == 0

    # Sign in via login form
    login_emails = [ti for ti in at.text_input if ti.label == "Email address"]
    login_pws = [ti for ti in at.text_input if ti.label == "Password"]
    assert login_emails and login_pws
    login_emails[0].set_value("abebe@astu.edu.et")
    login_pws[0].set_value("StudyPass123")
    sign_in_btns = [b for b in at.button if b.label == "Sign In"]
    sign_in_btns[0].click().run()

    assert not at.exception
    assert at.session_state["auth_session_token"]
    assert len(at.chat_input) == 1

    # Ask a question in Study Chat
    at.chat_input[0].set_value("What is the minimum lecture attendance?").run()
    assert not at.exception
    assert len(at.expander) >= 1

    # Sign out clears session and returns to login gate
    sign_out_btns = [b for b in at.sidebar.button if b.label == "Sign Out"]
    assert len(sign_out_btns) == 1
    sign_out_btns[0].click().run()
    assert not at.exception
    assert "auth_session_token" not in at.session_state
    assert len(at.chat_input) == 0


def test_app_navigation_chat_knowledge_settings_and_admin_hidden_for_students(monkeypatch, tmp_path: Path):
    st.cache_resource.clear()

    fake_cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_nav_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=(".pdf", ".txt", ".md", ".docx", ".pptx", ".csv", ".xlsx"),
        log_level="INFO",
        db_path=tmp_path / "data" / "test.db",
        reset_outbox_dir=tmp_path / "outbox",
    )

    def fake_configure_models(_cfg):
        Settings.llm = MockLLM()
        Settings.embed_model = LocalHashingEmbedding()

    monkeypatch.setattr(config, "load_settings", lambda: fake_cfg)
    monkeypatch.setattr(rag_models, "configure_models", fake_configure_models)

    db = Database(fake_cfg.resolved_db_path())
    auth_svc = AuthService(db, fake_cfg)
    auth_svc.register_user("Student Nav", "nav@astu.edu.et", "NavPass123")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    [ti for ti in at.text_input if ti.label == "Email address"][0].set_value("nav@astu.edu.et")
    [ti for ti in at.text_input if ti.label == "Password"][0].set_value("NavPass123")
    [b for b in at.button if b.label == "Sign In"][0].click().run()
    assert not at.exception

    # Opens directly into AI chat with welcome greeting and no Study Hub portal radio
    assert len(at.chat_input) == 1
    assert any("What can I help you understand today?" in m.value for m in at.markdown)
    assert not any(r.label == "Workspace" for r in at.sidebar.radio)
    assert not any(b.key == "nav_admin_btn" for b in at.sidebar.button)

    # Open Knowledge Base from sidebar and return to Chat
    at = [b for b in at.sidebar.button if b.key == "nav_kb_btn"][0].click().run()
    assert not at.exception
    assert any("Knowledge Base" in s.value for s in at.subheader)
    at = [b for b in at.button if b.key == "kb_back_to_chat"][0].click().run()
    assert not at.exception
    assert len(at.chat_input) == 1

    # Open Settings from sidebar, switch theme mode, and return to Chat
    at = [b for b in at.sidebar.button if b.key == "nav_settings_btn"][0].click().run()
    assert not at.exception
    assert any("Settings & Account" in s.value for s in at.subheader)
    theme_sb = [sb for sb in at.sidebar.selectbox if sb.key == "settings_theme_select"] or [
        sb for sb in at.selectbox if sb.key == "settings_theme_select"
    ]
    assert theme_sb
    at = theme_sb[0].set_value("dark").run()
    assert not at.exception
    at = [b for b in at.button if b.key == "settings_back_to_chat"][0].click().run()
    assert not at.exception
    assert len(at.chat_input) == 1
    db.close()


def test_app_general_ai_chat_works_without_uploaded_documents(monkeypatch, tmp_path: Path):
    st.cache_resource.clear()

    fake_cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_gen_ui",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=(".pdf", ".txt", ".md", ".docx", ".pptx", ".csv", ".xlsx"),
        log_level="INFO",
        db_path=tmp_path / "data" / "test.db",
        reset_outbox_dir=tmp_path / "outbox",
    )

    def fake_configure_models(_cfg):
        Settings.llm = MockLLM()
        Settings.embed_model = LocalHashingEmbedding()

    monkeypatch.setattr(config, "load_settings", lambda: fake_cfg)
    monkeypatch.setattr(rag_models, "configure_models", fake_configure_models)

    db = Database(fake_cfg.resolved_db_path())
    auth_svc = AuthService(db, fake_cfg)
    auth_svc.register_user("Gen User", "gen@astu.edu.et", "GenPass123")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    [ti for ti in at.text_input if ti.label == "Email address"][0].set_value("gen@astu.edu.et")
    [ti for ti in at.text_input if ti.label == "Password"][0].set_value("GenPass123")
    [b for b in at.button if b.label == "Sign In"][0].click().run()
    assert not at.exception

    # Initial screen shows prompt suggestions and chat input even with 0 uploaded documents
    assert len(at.chat_input) == 1
    assert any(b.label == "Explain a CS Concept" for b in at.button)

    # Asking a general question succeeds without requiring uploaded materials
    at.chat_input[0].set_value("What is binary search?").run()
    assert not at.exception
    assert len(at.chat_message) >= 2


def test_app_logs_and_displays_safe_startup_exception_details(monkeypatch, caplog):
    st.cache_resource.clear()

    def raise_unexpected():
        raise RuntimeError("Simulated DB migration failure")

    monkeypatch.setattr(config, "load_settings", raise_unexpected)
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "RuntimeError" in at.error[0].value
    assert "Simulated DB migration failure" in at.error[0].value


def test_app_sidebar_new_chat_switching_rename_archive_and_delete(monkeypatch, tmp_path: Path):
    st.cache_resource.clear()

    fake_cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_hist_ui",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=(".pdf", ".txt", ".md", ".docx", ".pptx", ".csv", ".xlsx"),
        log_level="INFO",
        db_path=tmp_path / "data" / "test.db",
        reset_outbox_dir=tmp_path / "outbox",
    )

    def fake_configure_models(_cfg):
        Settings.llm = MockLLM()
        Settings.embed_model = LocalHashingEmbedding()

    monkeypatch.setattr(config, "load_settings", lambda: fake_cfg)
    monkeypatch.setattr(rag_models, "configure_models", fake_configure_models)

    db = Database(fake_cfg.resolved_db_path())
    auth_svc = AuthService(db, fake_cfg)
    auth_svc.register_user("Sidebar User", "sb@astu.edu.et", "SidebarPass123")

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    [ti for ti in at.text_input if ti.label == "Email address"][0].set_value("sb@astu.edu.et")
    [ti for ti in at.text_input if ti.label == "Password"][0].set_value("SidebarPass123")
    at = [b for b in at.button if b.label == "Sign In"][0].click().run()
    assert not at.exception

    # Send first conversation message
    at = at.chat_input[0].set_value("First conversation about sorting").run()
    assert not at.exception
    conv1_id = at.session_state["active_conversation_id"]
    assert conv1_id

    # Click + New Chat -> enters clean draft mode without deleting conv1
    at = [b for b in at.sidebar.button if b.label == "+ New Chat"][0].click().run()
    assert not at.exception
    assert at.session_state["active_conversation_id"] is None
    assert at.session_state["new_chat_mode"] is True

    # Send second conversation message -> creates conv2
    at = at.chat_input[0].set_value("Second conversation about databases").run()
    assert not at.exception
    conv2_id = at.session_state["active_conversation_id"]
    assert conv2_id and conv2_id != conv1_id

    # Switch back to conv1 in sidebar -> verifies conv1 button exists and restores its message
    conv1_btns = [b for b in at.sidebar.button if b.key == f"conv_item_{conv1_id}"]
    assert len(conv1_btns) == 1
    at = conv1_btns[0].click().run()
    assert not at.exception
    assert at.session_state["active_conversation_id"] == conv1_id

    # Archive conv1 and confirm delete conv2
    at = [b for b in at.sidebar.button if b.key == "arch_conv_btn"][0].click().run()
    assert not at.exception
    conv2_btns = [b for b in at.sidebar.button if b.key == f"conv_item_{conv2_id}"]
    at = conv2_btns[0].click().run()
    at = [b for b in at.sidebar.button if b.key == "del_conv_btn"][0].click().run()
    at = [b for b in at.sidebar.button if b.key == "confirm_del_conv_yes"][0].click().run()
    assert not at.exception
    db.close()


def _assert_only_primitives(value) -> None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    if isinstance(value, list):
        for item in value:
            _assert_only_primitives(item)
        return
    if isinstance(value, dict):
        for k, v in value.items():
            assert type(k) is str
            _assert_only_primitives(v)
        return
    raise AssertionError(f"Non-primitive value returned from @st.cache_data: {type(value)!r}")


def test_cached_sidebar_summary_returns_pickle_safe_primitives_and_isolates_users(tmp_path: Path):
    st.cache_data.clear()
    st.cache_resource.clear()
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()

    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_cache_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=(".pdf", ".txt", ".md", ".docx", ".pptx", ".csv", ".xlsx"),
        log_level="INFO",
        db_path=tmp_path / "data" / "test.db",
        reset_outbox_dir=tmp_path / "outbox",
    )
    db = Database(cfg.resolved_db_path())
    auth_svc = AuthService(db, cfg)
    materials = MaterialService(db, cfg)

    u1 = auth_svc.register_user("User One", "u1@astu.edu.et", "StrongPass123")
    u2 = auth_svc.register_user("User Two", "u2@astu.edu.et", "StrongPass123")

    c1 = materials.create_course(u1.id, "CS101 Algorithms")
    materials.upload_documents(
        u1.id,
        [("notes_u1.txt", b"Merge sort has O(n log n) time complexity.", "text/plain")],
        course_id=c1.id,
    )
    c2 = materials.create_course(u2.id, "PHYS201 Mechanics")
    materials.upload_documents(
        u2.id,
        [("lab_u2.txt", b"Newton's second law states F = ma.", "text/plain")],
        course_id=c2.id,
    )

    s1 = _cached_sidebar_summary(materials, u1.id, get_user_data_version(u1.id))
    s2 = _cached_sidebar_summary(materials, u2.id, get_user_data_version(u2.id))

    _assert_only_primitives(s1)
    _assert_only_primitives(s2)
    assert pickle.loads(pickle.dumps(s1)) == s1
    assert pickle.loads(pickle.dumps(s2)) == s2

    assert s1["total_docs"] == 1
    assert [d["original_filename"] for d in s1["indexed_docs"]] == ["notes_u1.txt"]
    assert [c["name"] for c in s1["courses"]] == ["CS101 Algorithms"]
    assert s1["chunk_count"] >= 1

    assert s2["total_docs"] == 1
    assert [d["original_filename"] for d in s2["indexed_docs"]] == ["lab_u2.txt"]
    assert [c["name"] for c in s2["courses"]] == ["PHYS201 Mechanics"]
    assert s2["chunk_count"] >= 1

    # Uploading another document for u1 bumps u1's data version and updates cache without leaking to u2
    materials.upload_documents(
        u1.id,
        [("extra_u1.txt", b"Dijkstra computes shortest paths.", "text/plain")],
        course_id=c1.id,
    )
    s1_updated = _cached_sidebar_summary(materials, u1.id, get_user_data_version(u1.id))
    _assert_only_primitives(s1_updated)
    assert s1_updated["total_docs"] == 2
    assert {d["original_filename"] for d in s1_updated["indexed_docs"]} == {"notes_u1.txt", "extra_u1.txt"}
    assert [d["original_filename"] for d in s2["indexed_docs"]] == ["lab_u2.txt"]
    db.close()


def test_app_renders_sidebar_with_uploaded_materials_and_courses(monkeypatch, tmp_path: Path):
    st.cache_data.clear()
    st.cache_resource.clear()

    fake_cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_sidebar_ui",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=(".pdf", ".txt", ".md", ".docx", ".pptx", ".csv", ".xlsx"),
        log_level="INFO",
        db_path=tmp_path / "data" / "test.db",
        reset_outbox_dir=tmp_path / "outbox",
    )

    def fake_configure_models(_cfg):
        Settings.llm = MockLLM()
        Settings.embed_model = LocalHashingEmbedding()

    monkeypatch.setattr(config, "load_settings", lambda: fake_cfg)
    monkeypatch.setattr(rag_models, "configure_models", fake_configure_models)

    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    db = Database(fake_cfg.resolved_db_path())
    auth_svc = AuthService(db, fake_cfg)
    materials = MaterialService(db, fake_cfg)
    user = auth_svc.register_user("Cache Test", "cacheui@astu.edu.et", "CachePass123")
    course = materials.create_course(user.id, "Data Structures")
    materials.upload_documents(
        user.id,
        [("trees.txt", b"Binary search trees maintain ordered keys.", "text/plain")],
        course_id=course.id,
    )

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    [ti for ti in at.text_input if ti.label == "Email address"][0].set_value("cacheui@astu.edu.et")
    [ti for ti in at.text_input if ti.label == "Password"][0].set_value("CachePass123")
    at = [b for b in at.button if b.label == "Sign In"][0].click().run()
    assert not at.exception
    assert any("1/1 indexed" in s.value for s in at.sidebar.success)

    # Exercise both By course and Selected document(s) sidebar scopes
    scope_radio = [r for r in at.sidebar.radio if r.key == "qa_scope_mode"][0]
    at = scope_radio.set_value("By course").run()
    assert not at.exception
    assert any(sb.key == "qa_scope_course" for sb in at.sidebar.selectbox)

    scope_radio = [r for r in at.sidebar.radio if r.key == "qa_scope_mode"][0]
    at = scope_radio.set_value("Selected document(s)").run()
    assert not at.exception
    assert any(ms.key == "qa_scope_docs" for ms in at.sidebar.multiselect)

    # Knowledge popover in chat header lists indexed docs and feedback/copy buttons work on assistant reply
    assert any("Manage" in b.label or "Knowledge Base" in b.label for b in at.button)
    at = at.chat_input[0].set_value("What do binary search trees maintain?").run()
    assert not at.exception
    fb_up_btns = [b for b in at.button if b.key and b.key.startswith("fb_up_")]
    copy_btns = [b for b in at.button if b.key and b.key.startswith("copy_btn_")]
    assert fb_up_btns and copy_btns
    at = fb_up_btns[0].click().run()
    assert not at.exception
    at = [b for b in at.button if b.key and b.key.startswith("copy_btn_")][0].click().run()
    assert not at.exception
    assert len(at.code) >= 1
    db.close()


def test_app_auth_ui_storm_branding_errors_registration_and_password_reset_flows(monkeypatch, tmp_path: Path):
    st.cache_resource.clear()

    fake_cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_auth_ui_flows",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=(".pdf", ".txt", ".md", ".docx", ".pptx", ".csv", ".xlsx"),
        log_level="INFO",
        db_path=tmp_path / "data" / "test.db",
        reset_outbox_dir=tmp_path / "outbox",
    )

    def fake_configure_models(_cfg):
        Settings.llm = MockLLM()
        Settings.embed_model = LocalHashingEmbedding()

    monkeypatch.setattr(config, "load_settings", lambda: fake_cfg)
    monkeypatch.setattr(rag_models, "configure_models", fake_configure_models)

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not at.exception

    # Verify storm-inspired ASTU AI Assistant branding & copy
    rendered_html = "\n".join(m.value for m in at.markdown)
    assert "ASTU AI Assistant" in rendered_html
    assert "Your Intelligence." in rendered_html
    assert "Your Knowledge." in rendered_html
    assert "Your AI." in rendered_html
    assert "A smarter way to explore, understand, and learn." in rendered_html
    assert "Welcome Back" in rendered_html
    assert "Continue your conversation with ASTU AI Assistant." in rendered_html
    assert "ChatGPT" not in rendered_html
    assert "Gemini" not in rendered_html
    assert any(cb.label == "Remember me" for cb in at.checkbox)

    # Invalid login displays error alert and blocks access
    [ti for ti in at.text_input if ti.label == "Email address"][0].set_value("missing@astu.edu.et")
    [ti for ti in at.text_input if ti.label == "Password"][0].set_value("WrongPass123")
    at = [b for b in at.button if b.label == "Sign In"][0].click().run()
    assert not at.exception
    assert any("Invalid email or password" in e.value for e in at.error)
    assert len(at.chat_input) == 0

    # Switch to Registration view
    at = [b for b in at.button if b.key == "goto_register_btn"][0].click().run()
    assert not at.exception
    assert any("Create Account" in m.value for m in at.markdown)

    # Password mismatch shows validation error
    [ti for ti in at.text_input if ti.key == "reg_name"][0].set_value("Selamawit Kebede")
    [ti for ti in at.text_input if ti.key == "reg_email"][0].set_value("selam@astu.edu.et")
    [ti for ti in at.text_input if ti.key == "reg_dept"][0].set_value("Software Engineering")
    [ti for ti in at.text_input if ti.key == "reg_password"][0].set_value("StormPass123")
    [ti for ti in at.text_input if ti.key == "reg_confirm"][0].set_value("Mismatch123")
    at = [b for b in at.button if b.label == "Create Account"][0].click().run()
    assert any("Passwords do not match" in e.value for e in at.error)

    # Valid registration creates account, auto-signs in, and shows welcome toast
    [ti for ti in at.text_input if ti.key == "reg_password"][0].set_value("StormPass123")
    [ti for ti in at.text_input if ti.key == "reg_confirm"][0].set_value("StormPass123")
    at = [b for b in at.button if b.label == "Create Account"][0].click().run()
    assert not at.exception
    assert at.session_state["auth_session_token"]
    assert len(at.chat_input) == 1
    assert any("Selamawit Kebede" in t.value for t in at.toast)

    # Sign out back to login view
    at = [b for b in at.sidebar.button if b.label == "Sign Out"][0].click().run()
    assert not at.exception
    assert len(at.chat_input) == 0

    # Navigate to Forgot Password and request a reset token
    at = [b for b in at.button if b.key == "goto_forgot_btn"][0].click().run()
    assert not at.exception
    [ti for ti in at.text_input if ti.key == "reset_req_email"][0].set_value("selam@astu.edu.et")
    at = [b for b in at.button if b.label == "Request Reset Code"][0].click().run()
    assert not at.exception
    assert any("If an account with that email exists" in info.value for info in at.info)

    outbox_files = list((tmp_path / "outbox").glob("reset_*.json"))
    assert len(outbox_files) == 1
    import json

    reset_token = json.loads(outbox_files[0].read_text(encoding="utf-8"))["reset_token"]

    # Proceed to Reset Password view and confirm new password
    at = [b for b in at.button if b.key == "goto_reset_after_req_btn"][0].click().run()
    assert not at.exception
    [ti for ti in at.text_input if ti.key == "reset_token_input"][0].set_value(reset_token)
    [ti for ti in at.text_input if ti.key == "reset_new_pw"][0].set_value("StormNewPass456")
    [ti for ti in at.text_input if ti.key == "reset_confirm_pw"][0].set_value("StormNewPass456")
    at = [b for b in at.button if b.label == "Set New Password"][0].click().run()
    assert not at.exception
    assert any("Password updated!" in s.value for s in at.success)

    # Return to Sign In and authenticate with new password + Remember me
    at = [b for b in at.button if b.key == "goto_login_after_reset_btn"][0].click().run()
    assert not at.exception
    [ti for ti in at.text_input if ti.key == "login_email"][0].set_value("selam@astu.edu.et")
    [ti for ti in at.text_input if ti.key == "login_password"][0].set_value("StormNewPass456")
    [cb for cb in at.checkbox if cb.key == "login_remember_me"][0].set_value(True)
    at = [b for b in at.button if b.label == "Sign In"][0].click().run()
    assert not at.exception
    assert at.session_state["auth_session_token"]
    assert len(at.chat_input) == 1
