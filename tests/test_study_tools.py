"""Tests for Study Tools (D1-D6) and Markdown/PDF Export (E5)."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth import AuthService
from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from services import MaterialService, StudyToolsService
from storage import Database
from utils.error_utils import AuthorizationError, StudyCompanionError
from utils.export_utils import export_as_markdown, export_as_pdf


class JsonCapableLLM(MockLLM):
    """Deterministic test LLM returning valid structured JSON for quizzes/flashcards and text for summaries/notes."""

    def complete(self, prompt, formatted=False, **kwargs):
        text = str(prompt)
        if "Allowed question_type values" in text:
            payload = [
                {
                    "question_type": "mcq",
                    "question": "What is Merge Sort worst-case time complexity?",
                    "options": ["O(n)", "O(n log n)", "O(n^2)", "O(log n)"],
                    "correct_answer": "O(n log n)",
                    "explanation": "Divide and conquer merge steps yield O(n log n).",
                    "source_ref": "algo.md | Merge Sort",
                },
                {
                    "question_type": "true_false",
                    "question": "Merge Sort uses divide and conquer.",
                    "options": ["True", "False"],
                    "correct_answer": "True",
                    "explanation": "Explicitly stated in algo.md.",
                    "source_ref": "algo.md | Merge Sort",
                },
                {
                    "question_type": "short_answer",
                    "question": "What auxiliary space does Merge Sort require?",
                    "options": [],
                    "correct_answer": "O(n) auxiliary space",
                    "explanation": "Temporary arrays require O(n) extra space.",
                    "source_ref": "algo.md | Merge Sort",
                },
            ]
            return SimpleNamespace(text=json.dumps(payload), additional_kwargs={}, raw=None)

        if "concise study flashcards" in text:
            payload = [
                {
                    "question": "What paradigm does Merge Sort use?",
                    "answer": "Divide and Conquer",
                    "topic": "Sorting",
                    "source_ref": "algo.md | Merge Sort",
                },
                {
                    "question": "What is Quick Sort worst-case time complexity?",
                    "answer": "O(n^2)",
                    "topic": "Sorting",
                    "source_ref": "algo.md | Quick Sort",
                },
            ]
            return SimpleNamespace(text=json.dumps(payload), additional_kwargs={}, raw=None)

        if "Summarize the uploaded study material" in text:
            return SimpleNamespace(
                text="## Summary\n- Merge Sort runs in O(n log n) time [algo.md | Merge Sort].",
                additional_kwargs={},
                raw=None,
            )

        if "Generate well-structured academic Study Notes" in text:
            return SimpleNamespace(
                text="# Sorting Notes\n## Key Definitions\n- **Merge Sort**: O(n log n) worst-case [algo.md | Merge Sort].",
                additional_kwargs={},
                raw=None,
            )

        return SimpleNamespace(
            text="Step 1: Divide the array in half. Step 2: Merge sorted halves [algo.md | Merge Sort].",
            additional_kwargs={},
            raw=None,
        )


@pytest.fixture
def tools_ctx(tmp_path: Path):
    Settings.llm = JsonCapableLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_tools_test",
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
    tools = StudyToolsService(db, cfg, auth, materials)

    course = materials.create_course(alice.id, "CSE2101", "Algorithms")
    materials.upload_documents(
        alice.id,
        [
            (
                "algo.md",
                b"# Merge Sort\nMerge Sort uses divide and conquer and runs in O(n log n) worst-case time with O(n) auxiliary space.\n"
                b"# Quick Sort\nQuick Sort has O(n^2) worst-case time.",
                "text/markdown",
            )
        ],
        course_id=course.id,
    )
    doc = materials.list_documents(alice.id)[0]
    return alice, bob, course, doc, materials, tools


def test_summaries_scopes_styles_persistence_and_export(tools_ctx):
    alice, bob, course, doc, _, tools = tools_ctx

    whole_sum = tools.generate_summary(
        alice.id,
        document_id=doc.id,
        course_id=course.id,
        scope="whole",
        style="exam_focused",
    )
    assert "Merge Sort" in whole_sum.content
    assert whole_sum.sources

    sec_sum = tools.generate_summary(
        alice.id,
        document_id=doc.id,
        scope="section",
        style="concise",
        chapter_or_section="Merge Sort",
    )
    assert sec_sum.scope == "section"

    sel_sum = tools.generate_summary(
        alice.id,
        scope="selection",
        style="detailed",
        selected_text="Merge Sort divides input arrays recursively and merges them in O(n log n).",
    )
    assert sel_sum.scope == "selection"

    assert len(tools.list_summaries(alice.id)) == 3
    with pytest.raises(AuthorizationError):
        tools.get_summary(bob.id, whole_sum.id)

    # Export to Markdown and PDF (verify PDF parses cleanly with pypdf)
    md_bytes = export_as_markdown(whole_sum.title, whole_sum.content, whole_sum.sources)
    assert b"## Sources & Citations" in md_bytes
    assert b"algo.md" in md_bytes

    pdf_bytes = export_as_pdf(whole_sum.title, whole_sum.content, whole_sum.sources)
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    extracted = reader.pages[0].extract_text()
    assert "Merge Sort" in extracted


def test_quiz_and_practice_exam_generation_grading_and_attempts(tools_ctx):
    alice, bob, course, doc, _, tools = tools_ctx

    quiz = tools.generate_quiz(
        alice.id,
        course_id=course.id,
        document_id=doc.id,
        topic="Sorting",
        difficulty="medium",
        num_questions=3,
        question_types=["mcq", "true_false", "short_answer"],
    )
    assert quiz.question_count == 3

    attempt = tools.submit_quiz_attempt(
        alice.id,
        quiz.id,
        answers={0: "O(n log n)", 1: "True", 2: "O(n) auxiliary space"},
    )
    assert attempt.score == 3.0
    assert attempt.percentage == 100.0
    assert all(f["is_correct"] for f in attempt.feedback)

    with pytest.raises(AuthorizationError):
        tools.get_quiz(bob.id, quiz.id)

    exam = tools.generate_practice_exam(
        alice.id,
        course_id=course.id,
        document_ids=[doc.id],
        topic="Sorting Midterm",
        difficulty="hard",
        num_questions=3,
        question_types=["mcq", "true_false", "short_answer"],
        time_limit_minutes=10,
    )
    assert exam.time_limit_minutes == 10
    exam_attempt = tools.submit_practice_exam(
        alice.id,
        exam.id,
        answers={0: "O(n^2)", 1: "True", 2: "O(n)"},
        duration_seconds=120,
        timed_out=False,
    )
    assert exam_attempt.mode == "exam"
    assert exam_attempt.score == 2.0
    assert len(tools.list_attempts(alice.id, assessment_id=exam.id)) == 1


def test_flashcards_explanations_and_structured_study_notes(tools_ctx):
    alice, bob, course, doc, _, tools = tools_ctx

    cards = tools.generate_flashcards(alice.id, course_id=course.id, document_id=doc.id, topic="Sorting", num_cards=2)
    assert len(cards) == 2

    manual = tools.create_flashcard(alice.id, "What is stability?", "Preserving order of equal keys.", course_id=course.id, topic="Sorting")
    updated = tools.update_flashcard(alice.id, manual.id, "What is stable sorting?", "Preserves relative order of equal keys.", course_id=course.id, topic="Sorting")
    assert updated.question == "What is stable sorting?"

    reviewed = tools.set_flashcard_mastery(alice.id, manual.id, "difficult")
    assert reviewed.mastery_status == "difficult"
    assert reviewed.review_count == 1
    assert len(tools.list_flashcards(alice.id, mastery_status="difficult")) == 1

    with pytest.raises(AuthorizationError):
        tools.set_flashcard_mastery(bob.id, manual.id, "known")

    # Explanations (beginner + follow-up)
    exp = tools.generate_learning_explanation(
        alice.id,
        concept="Merge Sort",
        level="beginner",
        step_by_step=True,
        include_examples=True,
        course_id=course.id,
        document_ids=[doc.id],
    )
    assert "Step 1" in exp.explanation
    assert exp.sources

    exp_follow = tools.generate_learning_explanation(
        alice.id,
        concept="Merge Sort",
        level="intermediate",
        followup_question="Why is space O(n)?",
        prior_explanation=exp.explanation,
        course_id=course.id,
        document_ids=[doc.id],
    )
    assert exp_follow.explanation

    # Structured study notes + editing + PDF export
    note = tools.generate_study_notes(alice.id, document_id=doc.id, course_id=course.id, topic="Sorting")
    assert "Key Definitions" in note.content
    edited = tools.update_study_note(alice.id, note.id, "Edited Sorting Notes", note.content + "\n- Extra bullet")
    assert "Extra bullet" in edited.content
    pdf = export_as_pdf(edited.title, edited.content, edited.sources)
    assert len(PdfReader(io.BytesIO(pdf)).pages) >= 1
