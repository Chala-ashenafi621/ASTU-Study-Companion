"""Tests for Conversation Management & Feedback (E) and Personalized Learning & Dashboard (F)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth import AuthService
from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from services import LearningService, MaterialService, QAService, StudyToolsService
from storage import Database
from utils.error_utils import AuthorizationError


class QuizTestLLM(MockLLM):
    def complete(self, prompt, formatted=False, **kwargs):
        if "Allowed question_type values" in str(prompt):
            return SimpleNamespace(
                text=json.dumps(
                    [
                        {
                            "question_type": "mcq",
                            "question": "Which data structure does BFS use?",
                            "options": ["Queue", "Stack", "Heap", "Tree"],
                            "correct_answer": "Queue",
                            "explanation": "BFS visits neighbors level by level using a queue.",
                            "source_ref": "graphs.txt",
                        },
                        {
                            "question_type": "true_false",
                            "question": "DFS uses a stack or recursion.",
                            "options": ["True", "False"],
                            "correct_answer": "True",
                            "explanation": "DFS explores depth-first via stack/recursion.",
                            "source_ref": "graphs.txt",
                        },
                    ]
                ),
                additional_kwargs={},
                raw=None,
            )
        return super().complete(prompt, formatted=formatted, **kwargs)


@pytest.fixture
def learning_ctx(tmp_path: Path):
    Settings.llm = QuizTestLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_learn_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=4,
        max_upload_size_bytes=2 * 1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="INFO",
        db_path=tmp_path / "data" / "app.db",
    )
    db = Database(cfg.resolved_db_path())
    auth = AuthService(db, cfg)
    alice = auth.register_user("Alice", "alice@astu.edu.et", "AlicePass123")
    bob = auth.register_user("Bob", "bob@astu.edu.et", "BobPass123")
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    qa = QAService(db, cfg, materials, auth=auth)
    tools = StudyToolsService(db, cfg, auth, materials)
    learning = LearningService(db, materials, qa)

    course = materials.create_course(alice.id, "CSE2101", "Algorithms")
    materials.upload_documents(
        alice.id,
        [("graphs.txt", b"BFS uses a queue for shortest paths. DFS uses a stack or recursion.", "text/plain")],
        course_id=course.id,
    )
    doc = materials.list_documents(alice.id)[0]
    return alice, bob, course, doc, materials, qa, tools, learning


def test_conversation_archive_search_persistence_and_private_feedback(learning_ctx):
    alice, bob, course, _, _, qa, _, _ = learning_ctx

    c1 = qa.create_conversation(alice.id, title="Graph Traversal Review", course_id=course.id)
    qa.ask_question(alice.id, "What does BFS use?", conversation_id=c1.id)
    c2 = qa.create_conversation(alice.id, title="Old Archived Notes")
    qa.archive_conversation(alice.id, c2.id, archived=True)

    # Default listing hides archived; include_archived shows both
    assert [c.id for c in qa.list_conversations(alice.id, include_archived=False)] == [c1.id]
    assert len(qa.list_conversations(alice.id, include_archived=True)) == 2

    # Search matches message body and conversation title
    hits = qa.search_conversations(alice.id, "queue")
    assert len(hits) == 1 and hits[0].conversation.id == c1.id
    assert "queue" in hits[0].matched_snippet.lower() or "bfs" in hits[0].matched_snippet.lower()

    # Feedback on assistant message is user-private
    msgs = qa.get_messages(alice.id, c1.id)
    assistant_msg = [m for m in msgs if m.role == "assistant"][0]
    fb = qa.rate_message(alice.id, assistant_msg.id, "helpful", "Clear citation!")
    assert fb.rating == "helpful"
    assert qa.get_message_feedback(alice.id, assistant_msg.id).comment == "Clear citation!"

    with pytest.raises(AuthorizationError):
        qa.rate_message(bob.id, assistant_msg.id, "unhelpful")
    with pytest.raises(AuthorizationError):
        qa.get_message_feedback(bob.id, assistant_msg.id)


def test_bookmarks_difficult_questions_progress_plans_recommendations_and_dashboard(learning_ctx):
    alice, bob, course, doc, _, qa, tools, learning = learning_ctx

    # F1. Bookmarks
    conv, res, _ = qa.ask_question(alice.id, "What does BFS use?")
    bm = learning.create_bookmark(
        alice.id,
        title="BFS Queue Fact",
        content=res.answer,
        description="Important for midterm",
        course_id=course.id,
        topic="Graphs",
        conversation_id=conv.id,
    )
    bm_upd = learning.update_bookmark(alice.id, bm.id, "BFS Queue Summary", "Midterm essential", course_id=course.id, topic="Graph Search")
    assert bm_upd.title == "BFS Queue Summary"
    with pytest.raises(AuthorizationError):
        learning.delete_bookmark(bob.id, bm.id)

    # F2. Difficult Questions
    dq = learning.save_difficult_question(
        alice.id,
        question="Compare BFS and DFS space complexity",
        reference_answer="BFS O(V), DFS O(h)",
        course_id=course.id,
        topic="Graph Search",
    )
    dq_prac = learning.record_difficult_question_practice(alice.id, dq.id, mastered=False)
    assert dq_prac.practice_count == 1 and not dq_prac.mastered

    # F3. Quiz attempts showing improvement across 2 attempts (0% -> 100%)
    quiz = tools.generate_quiz(alice.id, course_id=course.id, document_id=doc.id, topic="Graph Search", num_questions=2, question_types=["mcq", "true_false"])
    tools.submit_quiz_attempt(alice.id, quiz.id, answers={0: "Stack", 1: "False"})  # 0%
    tools.submit_quiz_attempt(alice.id, quiz.id, answers={0: "Queue", 1: "True"})   # 100%
    prog = learning.get_learning_progress(alice.id)
    assert prog["total_attempts"] == 2
    assert prog["average_percentage"] == 50.0
    assert prog["improvement_delta"] == 100.0

    # F4. Study Plan & activity completion
    plan = learning.create_study_plan(
        alice.id,
        title="Algorithms Midterm Plan",
        goal="Master Graph Search",
        course_id=course.id,
        topic="Graph Search",
        target_date="2026-12-20",
        activities=["Review BFS slides", "Complete Graph quiz"],
    )
    assert plan.progress_pct == 0.0
    plan_after = learning.toggle_activity_completed(alice.id, plan.activities[0].id, True)
    assert plan_after.progress_pct == 50.0

    # F5. Revision recommendations grounded in real low score + difficult question
    recs = learning.get_revision_recommendations(alice.id)
    assert len(recs) >= 1
    assert any("Graph Search" in r.topic and ("difficult question" in r.reason or "Average score" in r.reason) for r in recs)

    # F6. Dashboard uses real persisted data
    dash = learning.get_dashboard_summary(alice.id)
    assert dash["total_courses"] == 1
    assert dash["indexed_documents"] == 1
    assert dash["total_bookmarks"] == 1
    assert dash["active_difficult_questions"] == 1
    assert dash["study_plan_progress_pct"] == 50.0
    assert dash["progress"]["total_attempts"] == 2

    # Mark difficult question mastered and verify active count drops
    learning.record_difficult_question_practice(alice.id, dq.id, mastered=True)
    dash2 = learning.get_dashboard_summary(alice.id)
    assert dash2["active_difficult_questions"] == 0
