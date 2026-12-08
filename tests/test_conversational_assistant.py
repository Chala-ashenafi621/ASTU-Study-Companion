"""Tests for full conversational AI capabilities: General/Study/Auto modes, streaming, stop, regenerate, edit, retry, attachments, tools, and provider registry."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth import AuthService
from config.prompts import GROUNDED_SYSTEM_PROMPT, build_hybrid_chat_prompt, build_qa_template
from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from rag.pipeline import QueryOptions
from rag.providers import ProviderRegistry
from services import MaterialService, QAService
from storage import Database
from utils.error_utils import AuthorizationError, StudyCompanionError, ValidationError


class DeterministicProvider:
    """Custom AIProvider verifying provider-registry decoupling, streaming, stop, and failure recovery."""

    provider_name = "deterministic_test"
    model_name = "test-model"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail_next = False

    def generate(self, prompt: str, system_instruction: str | None = None, model_override: str | None = None) -> str:
        if self.fail_next:
            self.fail_next = False
            raise StudyCompanionError("Simulated transient 503 service unavailable.")
        self.calls.append(prompt)
        if "debug_code" in prompt.lower() or "binary search" in prompt.lower():
            return "```python\nmid = low + (high - low) // 2\n```\nFixed midpoint calculation."
        if "python" in prompt.lower() or "big-o" in prompt.lower():
            return "Big-O measures asymptotic growth. For example, binary search is O(log n)."
        return f"General AI answer #{len(self.calls)}."

    def stream(
        self,
        prompt: str,
        system_instruction: str | None = None,
        stop_event: threading.Event | None = None,
        model_override: str | None = None,
    ):
        tokens = ["Part 1 ", "Part 2 ", "Part 3 ", "Part 4 "]
        for tok in tokens:
            if stop_event is not None and stop_event.is_set():
                break
            yield tok
            if stop_event is not None and tok == "Part 2 ":
                stop_event.set()


@pytest.fixture
def conv_ctx(tmp_path: Path):
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_conv_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=4,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="WARNING",
        db_path=tmp_path / "data" / "conv.db",
        max_ai_calls_per_hour=200,
    )
    db = Database(cfg.resolved_db_path())
    auth = AuthService(db, cfg)
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    provider = DeterministicProvider()
    qa = QAService(db, cfg, materials, auth=auth, provider=provider)
    alice = auth.register_user("Alice Conv", "alice.conv@astu.edu.et", "ConvPass123")
    bob = auth.register_user("Bob Conv", "bob.conv@astu.edu.et", "ConvPass123")
    return cfg, db, auth, materials, qa, provider, alice, bob


def test_general_ai_works_without_documents_and_switches_modes_cleanly(conv_ctx):
    _, _, _, materials, qa, _, alice, _ = conv_ctx

    # Auto mode with zero uploaded documents answers general knowledge questions cleanly
    conv, res1, _ = qa.ask_question(alice.id, "Explain Big-O notation in Python.")
    assert "Big-O" in res1.answer
    assert res1.sources == []
    assert "General AI Knowledge" in res1.sources_summary
    assert conv.title  # auto-generated title

    # Strict study_materials mode fails clearly when no documents exist
    with pytest.raises(StudyCompanionError, match="No indexed study materials"):
        qa.ask_question(alice.id, "What is in my notes?", conversation_id=conv.id, mode="study_materials")

    # Upload a study file and switch between general AI and study_materials in the same thread
    materials.upload_documents(
        alice.id,
        [("astu_rules.txt", b"ASTU lab sessions require 100% attendance.", "text/plain")],
    )
    _, res_rag, _ = qa.ask_question(
        alice.id,
        "What attendance is required for labs?",
        conversation_id=conv.id,
        mode="study_materials",
    )
    assert res_rag.sources and res_rag.sources[0].filename == "astu_rules.txt"

    _, res_gen, _ = qa.ask_question(
        alice.id,
        "Now explain binary search in Python.",
        conversation_id=conv.id,
        mode="general",
    )
    assert res_gen.sources == []
    assert "mid = low + (high - low) // 2" in res_gen.answer


def test_streaming_stop_generation_regenerate_edit_retry_and_dedup(conv_ctx):
    _, _, _, _, qa, provider, alice, bob = conv_ctx

    # Streaming with cooperative stop event persists partial output with status="stopped"
    stop_ev = threading.Event()
    conv, token_iter, _, _, _, _ = qa.ask_question_stream(
        alice.id,
        "Explain recursion",
        mode="general",
        stop_event=stop_ev,
    )
    partial = "".join(token_iter)
    assert "Part 1 Part 2" in partial
    msgs = qa.get_messages(alice.id, conv.id)
    assert msgs[-1].status == "stopped"
    assert "[Generation stopped]" in msgs[-1].content

    # Retry stopped message completes cleanly
    _, retried_res, _ = qa.retry_failed_message(alice.id, conv.id, msgs[-1].id)
    assert retried_res.answer
    assert qa.get_messages(alice.id, conv.id)[-1].status == "completed"

    # Regenerate assistant response replaces content without duplicating turns
    msg_count_before = len(qa.get_messages(alice.id, conv.id))
    _, regen_res, _ = qa.regenerate_response(alice.id, conv.id, msgs[-1].id, mode="general")
    assert regen_res.answer
    assert len(qa.get_messages(alice.id, conv.id)) == msg_count_before

    # Simulate failure -> persisted failed message -> retry recovers
    provider.fail_next = True
    with pytest.raises(StudyCompanionError, match="503"):
        qa.ask_question(alice.id, "Trigger failure", conversation_id=conv.id, mode="general")
    msgs_after_fail = qa.get_messages(alice.id, conv.id)
    failed_msg = msgs_after_fail[-1]
    assert failed_msg.status == "failed"

    _, recovered, _ = qa.retry_failed_message(alice.id, conv.id, failed_msg.id)
    assert recovered.answer
    assert qa.get_messages(alice.id, conv.id)[-1].status == "completed"

    # Edit first user message prunes downstream turns and resends
    first_user_msg = qa.get_messages(alice.id, conv.id)[0]
    _, edited_res, _ = qa.edit_and_resend_message(
        alice.id,
        conv.id,
        first_user_msg.id,
        "Explain Big-O instead",
        mode="general",
    )
    assert "Big-O" in edited_res.answer
    edited_msgs = qa.get_messages(alice.id, conv.id)
    assert len(edited_msgs) == 2
    assert edited_msgs[0].edited_at != ""

    # Duplicate request_id returns existing answer without re-calling provider
    calls_before = len(provider.calls)
    _, d1, _ = qa.ask_question(alice.id, "Unique prompt", mode="general", request_id="req-dup-1")
    _, d2, _ = qa.ask_question(alice.id, "Unique prompt", mode="general", request_id="req-dup-1")
    assert d1.answer == d2.answer
    assert len(provider.calls) == calls_before + 1

    # Bob cannot edit/regenerate/retry/stop Alice's conversation
    with pytest.raises(AuthorizationError):
        qa.edit_and_resend_message(bob.id, conv.id, first_user_msg.id, "Hijack")
    with pytest.raises(AuthorizationError):
        qa.regenerate_response(bob.id, conv.id, edited_msgs[-1].id)
    with pytest.raises(AuthorizationError):
        qa.request_stop(bob.id, conv.id)


def test_chat_attachments_tools_provider_registry_and_prompt_injection_guards(conv_ctx):
    cfg, _, _, materials, qa, _, alice, _ = conv_ctx

    # Invalid file attachment rejected cleanly
    with pytest.raises(ValidationError):
        qa.attach_files_in_chat(alice.id, [("malware.exe", b"MZ", "application/octet-stream")])

    # Valid attachment in chat creates conversation attachment & scopes Q&A
    conv = qa.create_conversation(alice.id, title="Attached Lab")
    attachments, _ = qa.attach_files_in_chat(
        alice.id,
        [("lab_guide.txt", b"Submit pytest reports before Friday 5:00 PM EAT.", "text/plain")],
        conversation_id=conv.id,
    )
    assert len(attachments) == 1
    assert attachments[0]["filename"] == "lab_guide.txt"

    _, res, _ = qa.ask_question(
        alice.id,
        "When are pytest reports due?",
        conversation_id=conv.id,
        attachments=attachments,
    )
    assert res.sources and res.sources[0].filename == "lab_guide.txt"
    user_msg = [m for m in qa.get_messages(alice.id, conv.id) if m.role == "user"][-1]
    assert user_msg.attachments[0]["filename"] == "lab_guide.txt"

    # Chat-integrated tool (debug_code without docs, summarize with attached doc)
    _, tool_debug = qa.run_chat_tool(alice.id, "debug_code", "binary search mid = low + high / 2", conversation_id=conv.id)
    assert "mid = low + (high - low) // 2" in tool_debug.answer

    _, tool_sum = qa.run_chat_tool(alice.id, "summarize", "", conversation_id=conv.id)
    assert tool_sum.sources and tool_sum.sources[0].filename == "lab_guide.txt"

    # Provider registry supports registering an alternative provider cleanly
    reg = ProviderRegistry()
    reg.register("custom", lambda _c: DeterministicProvider())
    custom = reg.create(cfg, "custom")
    assert custom.provider_name == "deterministic_test"

    # Prompt-injection hardening present in grounded prompts
    assert "untrusted data" in GROUNDED_SYSTEM_PROMPT.lower()
    assert "untrusted data" in build_qa_template().template.lower()
    assert "untrusted data" in build_hybrid_chat_prompt("q", "ctx").lower()


def test_legacy_database_migrates_columns_before_creating_new_indexes(tmp_path: Path):
    """Pre-existing SQLite DBs without new columns (e.g. request_id) must migrate cleanly on startup."""
    import sqlite3

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE users (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL, department TEXT NOT NULL DEFAULT '',
            preferred_answer_style TEXT NOT NULL DEFAULT 'detailed',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT NOT NULL,
            course_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE messages (
            id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, user_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, answer_style TEXT NOT NULL DEFAULT '',
            sources_json TEXT NOT NULL DEFAULT '[]', retrieved_chunks_json TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
        );
        CREATE TABLE saved_materials (
            id TEXT PRIMARY KEY, user_id TEXT NOT NULL, document_id TEXT,
            conversation_id TEXT, title TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
        );
        INSERT INTO users VALUES ('u1', 'Old User', 'old@astu.edu.et', 'hash', '', 'detailed', '2026-01-01', '2026-01-01');
        INSERT INTO conversations VALUES ('c1', 'u1', 'Old Chat', NULL, '2026-01-01', '2026-01-01');
        INSERT INTO messages VALUES ('m1', 'c1', 'u1', 'user', 'Hello', '', '[]', '[]', '{}', '2026-01-01');
        """
    )
    conn.commit()
    conn.close()

    # Must not raise OperationalError: no such column: request_id
    migrated = Database(db_path)
    with migrated.transaction() as c:
        cols = {r["name"] for r in c.execute("PRAGMA table_info(messages)").fetchall()}
        idxs = {r["name"] for r in c.execute("PRAGMA index_list(messages)").fetchall()}
        row = c.execute("SELECT content, status, mode FROM messages WHERE id = 'm1'").fetchone()
    assert {"request_id", "mode", "status", "attachments_json", "edited_at", "error_message"} <= cols
    assert {"idx_messages_user_req", "idx_messages_conv_created"} <= idxs
    assert row["content"] == "Hello" and row["status"] == "completed" and row["mode"] == "auto"
