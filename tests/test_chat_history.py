"""Tests for ChatGPT-style persistent chat history: grouping, reopening, restarting, search, management, and isolation."""

from __future__ import annotations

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
from services import ConversationRecord, MaterialService, QAService, group_conversations_by_date
from storage import Database
from utils.error_utils import AuthorizationError


@pytest.fixture
def history_env(tmp_path: Path):
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_hist_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=4,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="WARNING",
        db_path=tmp_path / "data" / "history.db",
    )
    db = Database(cfg.resolved_db_path())
    auth = AuthService(db, cfg)
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    qa = QAService(db, cfg, materials, auth=auth)
    alice = auth.register_user("Alice History", "alice.h@astu.edu.et", "HistPass123")
    bob = auth.register_user("Bob History", "bob.h@astu.edu.et", "HistPass123")
    return cfg, db, auth, materials, qa, alice, bob


def test_date_grouping_today_yesterday_previous_7_days_and_older():
    now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    convs = [
        ConversationRecord("1", "u", "Today Chat", None, now.isoformat(), now.isoformat()),
        ConversationRecord("2", "u", "Yesterday Chat", None, now.isoformat(), (now - timedelta(days=1)).isoformat()),
        ConversationRecord("3", "u", "Week Chat", None, now.isoformat(), (now - timedelta(days=5)).isoformat()),
        ConversationRecord("4", "u", "Old Chat", None, now.isoformat(), (now - timedelta(days=20)).isoformat()),
    ]
    grouped = group_conversations_by_date(convs, now=now)
    assert [(label, [c.id for c in items]) for label, items in grouped] == [
        ("Today", ["1"]),
        ("Yesterday", ["2"]),
        ("Previous 7 Days", ["3"]),
        ("Older", ["4"]),
    ]


def test_persistence_across_restart_logout_login_reopen_and_continue(history_env):
    cfg, db, auth, materials, qa, alice, bob = history_env
    materials.upload_documents(
        alice.id,
        [("algo.txt", b"Merge Sort runs in O(n log n) time and O(n) space.", "text/plain")],
    )

    # Create two isolated conversations
    c1, r1, _ = qa.ask_question(alice.id, "What is Merge Sort time complexity?")
    c2, r2, _ = qa.ask_question(alice.id, "Explain Python list comprehensions.", mode="general")
    assert c1.id != c2.id
    assert r1.sources and r1.sources[0].filename == "algo.txt"
    assert r2.sources == []

    # Simulate logout + application restart with fresh DB & service instances
    _, tok = auth.login_user("alice.h@astu.edu.et", "HistPass123")
    auth.logout_session(tok)
    db.close()

    restarted_db = Database(cfg.resolved_db_path())
    restarted_auth = AuthService(restarted_db, cfg)
    restarted_mat = MaterialService(restarted_db, cfg, configure_models_on_init=False)
    restarted_qa = QAService(restarted_db, cfg, restarted_mat, auth=restarted_auth)
    logged_alice, new_tok = restarted_auth.login_user("alice.h@astu.edu.et", "HistPass123")
    assert restarted_auth.authenticate_session(new_tok).id == logged_alice.id

    listed = restarted_qa.list_conversations(logged_alice.id)
    assert {c.id for c in listed} == {c1.id, c2.id}

    # Reopen c1 and continue chatting without mixing c2's messages
    c1_msgs_before = restarted_qa.get_messages(logged_alice.id, c1.id)
    assert len(c1_msgs_before) == 2
    assert "list comprehensions" not in " ".join(m.content for m in c1_msgs_before)

    _, follow_res, _ = restarted_qa.ask_question(
        logged_alice.id,
        "What is its space complexity?",
        conversation_id=c1.id,
    )
    assert follow_res.condensed_query and "Merge Sort" in follow_res.condensed_query
    assert len(restarted_qa.get_messages(logged_alice.id, c1.id)) == 4
    assert len(restarted_qa.get_messages(logged_alice.id, c2.id)) == 2

    # Search across title, user message, and assistant content
    hits = restarted_qa.search_conversations(logged_alice.id, "comprehensions")
    assert [h.conversation.id for h in hits] == [c2.id]

    # Rename, archive, unarchive, and delete cascade
    renamed = restarted_qa.rename_conversation(logged_alice.id, c1.id, "Sorting Complexity Notes")
    assert renamed.title == "Sorting Complexity Notes"

    restarted_qa.archive_conversation(logged_alice.id, c2.id, archived=True)
    assert [c.id for c in restarted_qa.list_conversations(logged_alice.id, include_archived=False)] == [c1.id]
    assert len(restarted_qa.list_conversations(logged_alice.id, include_archived=True)) == 2

    restarted_qa.archive_conversation(logged_alice.id, c2.id, archived=False)
    assert len(restarted_qa.list_conversations(logged_alice.id, include_archived=False)) == 2

    restarted_qa.delete_conversation(logged_alice.id, c2.id)
    with restarted_db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (c2.id,)).fetchone()[0] == 0

    # Bob cannot access, rename, archive, or delete Alice's conversation c1
    with pytest.raises(AuthorizationError):
        restarted_qa.get_conversation(bob.id, c1.id)
    with pytest.raises(AuthorizationError):
        restarted_qa.get_messages(bob.id, c1.id)
    with pytest.raises(AuthorizationError):
        restarted_qa.rename_conversation(bob.id, c1.id, "Stolen")
    with pytest.raises(AuthorizationError):
        restarted_qa.archive_conversation(bob.id, c1.id, True)
    with pytest.raises(AuthorizationError):
        restarted_qa.delete_conversation(bob.id, c1.id)
    restarted_db.close()
