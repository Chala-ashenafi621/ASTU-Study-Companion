"""Grounded AI study tools: Summaries (D1), Quizzes (D2), Flashcards (D3), Practice Exams (D4), Learning Explanations (D5), and Study Notes (D6)."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llama_index.core import QueryBundle, Settings

from auth.service import AuthService
from config.prompts import (
    EXPLANATION_LEVELS,
    NOT_FOUND_MESSAGE,
    SUMMARY_STYLES,
    build_flashcards_prompt,
    build_learning_explanation_prompt,
    build_quiz_prompt,
    build_study_notes_prompt,
    build_summary_prompt,
)
from config.settings import AppConfig
from rag.models import get_fast_llm, record_token_usage
from rag.pipeline import (
    build_metadata_filters,
    build_sources_summary,
    extract_retrieved_chunks,
    extract_sources,
    filter_nodes_by_metadata,
    rerank_retrieved_nodes,
)
from rag.store import load_existing_vector_index
from services.materials import STATUS_INDEXED, DocumentRecord, MaterialService
from storage.database import Database, utc_now_iso
from utils.cache_utils import BoundedTTLCache, build_cache_key, get_user_data_version
from utils.error_utils import (
    AuthorizationError,
    StudyCompanionError,
    ValidationError,
    format_friendly_api_error,
    retry_with_backoff,
)
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.study_tools")

VALID_QUESTION_TYPES = {"mcq", "true_false", "short_answer"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_MASTERY = {"learning", "known", "difficult"}


@dataclass(frozen=True)
class SummaryRecord:
    id: str
    user_id: str
    course_id: str | None
    document_id: str | None
    title: str
    scope: str
    style: str
    topic: str
    content: str
    sources: list[dict[str, Any]]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class QuizRecord:
    id: str
    user_id: str
    course_id: str | None
    document_id: str | None
    title: str
    topic: str
    difficulty: str
    question_count: int
    questions: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    created_at: str


@dataclass(frozen=True)
class PracticeExamRecord:
    id: str
    user_id: str
    course_id: str | None
    document_ids: list[str]
    title: str
    topic: str
    difficulty: str
    question_types: list[str]
    time_limit_minutes: int
    questions: list[dict[str, Any]]
    sources: list[dict[str, Any]]
    created_at: str


@dataclass(frozen=True)
class AttemptResult:
    id: str
    assessment_id: str
    user_id: str
    course_id: str | None
    topic: str
    mode: str
    answers: dict[str, str]
    feedback: list[dict[str, Any]]
    score: float
    max_score: float
    percentage: float
    duration_seconds: int
    timed_out: bool
    created_at: str


@dataclass(frozen=True)
class FlashcardRecord:
    id: str
    user_id: str
    course_id: str | None
    document_id: str | None
    topic: str
    question: str
    answer: str
    mastery_status: str
    source_ref: str
    review_count: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ExplanationResult:
    concept: str
    level: str
    step_by_step: bool
    include_examples: bool
    explanation: str
    sources: list[dict[str, Any]]
    sources_summary: str


@dataclass(frozen=True)
class StudyNoteRecord:
    id: str
    user_id: str
    course_id: str | None
    document_id: str | None
    topic: str
    chapter: str
    note_type: str
    title: str
    content: str
    sources: list[dict[str, Any]]
    created_at: str
    updated_at: str


def _extract_json_array(raw_text: str) -> list[dict[str, Any]]:
    cleaned = (raw_text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("Expected JSON array.")
    return [item for item in parsed if isinstance(item, dict)]


def _normalize_question_item(item: dict[str, Any], allowed_types: set[str], fallback_source: str) -> dict[str, Any] | None:
    q_text = str(item.get("question") or "").strip()
    correct = str(item.get("correct_answer") or "").strip()
    if not q_text or not correct:
        return None
    q_type = str(item.get("question_type") or "mcq").strip().lower()
    if q_type not in VALID_QUESTION_TYPES:
        q_type = "mcq"
    if allowed_types and q_type not in allowed_types:
        q_type = next(iter(allowed_types))

    raw_opts = item.get("options") or []
    if q_type == "true_false":
        options = ["True", "False"]
        if correct.lower() in {"true", "t", "yes"}:
            correct = "True"
        elif correct.lower() in {"false", "f", "no"}:
            correct = "False"
    elif q_type == "mcq":
        options = [str(o).strip() for o in raw_opts if str(o).strip()]
        if correct not in options:
            options = [correct] + [o for o in options if o != correct]
        while len(options) < 4:
            options.append(f"Option {len(options) + 1}")
        options = options[:4]
    else:
        options = []

    return {
        "question_type": q_type,
        "question": q_text,
        "options": options,
        "correct_answer": correct,
        "explanation": str(item.get("explanation") or "Supported by the uploaded study material.").strip(),
        "source_ref": str(item.get("source_ref") or fallback_source).strip(),
    }


def _grade_single_answer(q: dict[str, Any], user_answer: str) -> tuple[bool, float, str]:
    q_type = q.get("question_type", "mcq")
    expected = str(q.get("correct_answer") or "").strip()
    actual = (user_answer or "").strip()
    if not actual:
        return False, 0.0, "No answer provided."

    if q_type in {"mcq", "true_false"}:
        is_correct = actual.lower() == expected.lower()
        return is_correct, (1.0 if is_correct else 0.0), q.get("explanation", "")

    # Short-answer grading: exact containment or token overlap threshold against reference answer.
    exp_norm = re.sub(r"[^a-z0-9\s]", " ", expected.lower())
    act_norm = re.sub(r"[^a-z0-9\s]", " ", actual.lower())
    exp_tokens = {t for t in exp_norm.split() if len(t) > 2}
    act_tokens = {t for t in act_norm.split() if len(t) > 2}
    if exp_norm.strip() and (exp_norm.strip() in act_norm or act_norm.strip() in exp_norm):
        return True, 1.0, q.get("explanation", "")
    if exp_tokens and act_tokens:
        overlap = len(exp_tokens & act_tokens) / len(exp_tokens)
        if overlap >= 0.55:
            return True, 1.0, q.get("explanation", "")
        if overlap >= 0.30:
            return False, 0.5, f"Partially matched key concepts. {q.get('explanation', '')}"
    return False, 0.0, q.get("explanation", "")


class StudyToolsService:
    """Provides grounded AI Summaries, Quizzes, Flashcards, Practice Exams, Explanations, and Study Notes."""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        auth: AuthService,
        materials: MaterialService,
    ) -> None:
        self.db = db
        self.config = config
        self.auth = auth
        self.materials = materials
        self._tool_cache = BoundedTTLCache(max_items=128, ttl_seconds=900.0)

    def _call_llm(self, user_id: str, prompt: str, event_type: str, use_fast_model: bool = False) -> str:
        cache_key = None
        if self.config.enable_response_cache and event_type in {"generate_summary", "generate_explanation"}:
            cache_key = build_cache_key(user_id, get_user_data_version(user_id), event_type, prompt)
            cached = self._tool_cache.get(cache_key)
            if cached is not None:
                record_token_usage(cache_hit=True)
                return cached

        self.auth.consume_ai_quota(user_id)
        llm = get_fast_llm(self.config) if use_fast_model else getattr(Settings, "llm", None)
        if llm is None:
            raise StudyCompanionError("Gemini LLM is not configured.")
        try:
            response = retry_with_backoff(lambda: llm.complete(prompt))
            text = str(getattr(response, "text", response)).strip()
            record_token_usage(prompt_text=prompt, completion_text=text)
            self.auth.record_system_event(user_id, event_type, "ok", f"{event_type} completed")
            if cache_key is not None and text:
                self._tool_cache.set(cache_key, text)
            return text
        except StudyCompanionError:
            raise
        except Exception as exc:
            friendly = format_friendly_api_error(exc, self.config.api_key)
            self.auth.record_system_event(user_id, event_type, "error", friendly)
            raise StudyCompanionError(friendly) from exc

    def _gather_grounded_context(
        self,
        user_id: str,
        course_id: str | None = None,
        document_ids: list[str] | None = None,
        chapter_or_section: str = "",
        selected_text: str = "",
        topic: str = "",
        max_chars: int = 9000,
    ) -> tuple[str, list[dict[str, Any]], list[DocumentRecord]]:
        if course_id:
            self.materials.get_course(user_id, course_id)

        target_docs: list[DocumentRecord] = []
        if document_ids:
            for did in document_ids:
                doc = self.materials.get_document(user_id, did)
                if doc.status != STATUS_INDEXED:
                    raise StudyCompanionError(f"Document '{doc.original_filename}' is not indexed yet (status: {doc.status}).")
                target_docs.append(doc)
        else:
            target_docs = self.materials.list_documents(user_id, course_id=course_id, status=STATUS_INDEXED)

        if selected_text.strip():
            src_list = [
                {
                    "filename": d.original_filename,
                    "page": chapter_or_section or "Selected excerpt",
                    "file_type": d.file_type,
                    "document_id": d.id,
                    "course_name": d.course_name,
                }
                for d in target_docs[:3]
            ] or [{"filename": "Selected study text", "page": "Selection", "file_type": None}]
            header = target_docs[0].original_filename if target_docs else "Selected study text"
            return f"[{header} | Selection]\n{selected_text.strip()[:max_chars]}", src_list, target_docs

        if not target_docs:
            raise StudyCompanionError(
                "No indexed study materials match your selection. Upload and index a document first."
            )

        # If a specific topic query is provided across docs without chapter selection, try vector retrieval first.
        if topic.strip() and not chapter_or_section.strip():
            index = load_existing_vector_index(
                self.materials.user_chroma_dir(user_id),
                self.materials.user_collection_name(user_id),
            )
            if index is not None:
                doc_id_list = [d.id for d in target_docs]
                filters = build_metadata_filters(user_id=user_id, course_id=course_id, document_ids=doc_id_list)
                try:
                    retriever = index.as_retriever(similarity_top_k=10, filters=filters)
                    nodes = retriever.retrieve(QueryBundle(topic.strip())) or []
                except Exception:
                    retriever = index.as_retriever(similarity_top_k=10)
                    nodes = retriever.retrieve(QueryBundle(topic.strip())) or []
                nodes = filter_nodes_by_metadata(nodes, user_id=user_id, course_id=course_id, document_ids=doc_id_list)
                reranked = rerank_retrieved_nodes(topic.strip(), nodes, top_k=6, compare_documents=len(doc_id_list) > 1)
                if reranked:
                    chunks = extract_retrieved_chunks(reranked)
                    sources = [
                        {
                            "filename": s.filename,
                            "page": s.page,
                            "file_type": s.file_type,
                            "document_id": s.document_id,
                            "course_name": s.course_name,
                        }
                        for s in extract_sources(reranked)
                    ]
                    ctx_parts = [f"[{c.filename} | {c.page or 'Section'}]\n{c.text}" for c in chunks]
                    return "\n\n".join(ctx_parts)[:max_chars], sources, target_docs

        # Load parsed document segments directly (supporting whole-document, chapter, or section scoping).
        target_filter = chapter_or_section.strip().lower()
        excerpts: list[str] = []
        sources_by_key: dict[tuple[str, str | None], dict[str, Any]] = {}
        total_len = 0

        for doc in target_docs:
            try:
                sections = self.materials.get_parsed_sections(user_id, doc)
            except StudyCompanionError:
                continue
            matched_sections = []
            for sec in sections:
                label = str((sec.metadata or {}).get("page_label") or "Section")
                sec_text = sec.get_content().strip()
                if target_filter:
                    if target_filter in label.lower() or target_filter in sec_text.lower():
                        matched_sections.append((label, sec_text))
                else:
                    matched_sections.append((label, sec_text))

            if target_filter and not matched_sections:
                continue

            for label, sec_text in matched_sections:
                if total_len >= max_chars:
                    break
                take = sec_text[: max_chars - total_len]
                excerpts.append(f"[{doc.original_filename} | {label}]\n{take}")
                total_len += len(take)
                key = (doc.original_filename, label)
                sources_by_key.setdefault(
                    key,
                    {
                        "filename": doc.original_filename,
                        "page": label,
                        "file_type": doc.file_type,
                        "document_id": doc.id,
                        "course_name": doc.course_name,
                    },
                )

        if not excerpts:
            raise StudyCompanionError(
                f"No matching content found for chapter/section '{chapter_or_section}' in the selected document(s)."
            )

        return "\n\n".join(excerpts), list(sources_by_key.values()), target_docs

    # --- D1. AI Summaries ---

    def generate_summary(
        self,
        user_id: str,
        document_id: str | None = None,
        course_id: str | None = None,
        scope: str = "whole",
        style: str = "detailed",
        chapter_or_section: str = "",
        selected_text: str = "",
        topic: str = "",
        title: str = "",
    ) -> SummaryRecord:
        if style not in SUMMARY_STYLES:
            raise ValidationError("Invalid summary style.")
        if scope not in {"whole", "chapter", "section", "selection"}:
            raise ValidationError("Invalid summary scope.")
        if scope == "selection" and not selected_text.strip():
            raise ValidationError("Please paste or select content to summarize.")
        if scope in {"chapter", "section"} and not chapter_or_section.strip():
            raise ValidationError(f"Please specify the {scope} name, number, or keyword to summarize.")

        doc_ids = [document_id] if document_id else None
        context, sources, docs = self._gather_grounded_context(
            user_id=user_id,
            course_id=course_id,
            document_ids=doc_ids,
            chapter_or_section=chapter_or_section if scope in {"chapter", "section"} else "",
            selected_text=selected_text if scope == "selection" else "",
            topic=topic,
        )
        scope_label = {
            "whole": "Whole document(s)",
            "chapter": f"Chapter: {chapter_or_section}",
            "section": f"Section: {chapter_or_section}",
            "selection": "Selected excerpt",
        }[scope]
        prompt = build_summary_prompt(style=style, scope_label=scope_label, topic=topic, context=context)
        summary_text = self._call_llm(user_id, prompt, "generate_summary", use_fast_model=True)
        if not summary_text:
            summary_text = NOT_FOUND_MESSAGE

        resolved_course_id = course_id or (docs[0].course_id if docs else None)
        doc_label = docs[0].original_filename if docs else "Selected Content"
        auto_title = title.strip() or f"{SUMMARY_STYLES[style][0]}: {doc_label}"
        sid = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO study_summaries (
                    id, user_id, course_id, document_id, title, scope, style, topic,
                    content, sources_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    user_id,
                    resolved_course_id,
                    document_id,
                    auto_title[:120],
                    scope,
                    style,
                    topic.strip()[:80],
                    summary_text,
                    json.dumps(sources),
                    now,
                    now,
                ),
            )
        return self.get_summary(user_id, sid)

    def get_summary(self, user_id: str, summary_id: str) -> SummaryRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM study_summaries WHERE id = ? AND user_id = ?",
                (summary_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Summary not found or access denied.")
        return SummaryRecord(
            id=row["id"],
            user_id=row["user_id"],
            course_id=row["course_id"],
            document_id=row["document_id"],
            title=row["title"],
            scope=row["scope"],
            style=row["style"],
            topic=row["topic"] or "",
            content=row["content"],
            sources=json.loads(row["sources_json"] or "[]"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_summaries(self, user_id: str, course_id: str | None = None) -> list[SummaryRecord]:
        sql = "SELECT * FROM study_summaries WHERE user_id = ?"
        params: list[Any] = [user_id]
        if course_id:
            sql += " AND course_id = ?"
            params.append(course_id)
        sql += " ORDER BY updated_at DESC"
        with self.db.transaction() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [
            SummaryRecord(
                id=r["id"],
                user_id=r["user_id"],
                course_id=r["course_id"],
                document_id=r["document_id"],
                title=r["title"],
                scope=r["scope"],
                style=r["style"],
                topic=r["topic"] or "",
                content=r["content"],
                sources=json.loads(r["sources_json"] or "[]"),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def delete_summary(self, user_id: str, summary_id: str) -> None:
        self.get_summary(user_id, summary_id)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM study_summaries WHERE id = ? AND user_id = ?", (summary_id, user_id))

    # --- D2. AI Quiz Generation ---

    def _generate_questions_from_context(
        self,
        user_id: str,
        num_questions: int,
        question_types: list[str],
        difficulty: str,
        topic: str,
        context: str,
        sources: list[dict[str, Any]],
        event_type: str,
    ) -> list[dict[str, Any]]:
        if difficulty not in VALID_DIFFICULTIES:
            raise ValidationError("Difficulty must be easy, medium, or hard.")
        clean_types = [t for t in question_types if t in VALID_QUESTION_TYPES]
        if not clean_types:
            raise ValidationError("Select at least one valid question type (mcq, true_false, short_answer).")
        if num_questions < 1 or num_questions > 20:
            raise ValidationError("Number of questions must be between 1 and 20.")

        prompt = build_quiz_prompt(
            num_questions=num_questions,
            question_types=clean_types,
            difficulty=difficulty,
            topic=topic,
            context=context,
        )
        raw = self._call_llm(user_id, prompt, event_type)
        fallback_ref = sources[0]["filename"] if sources else "Uploaded material"
        try:
            items = _extract_json_array(raw)
        except Exception as exc:
            raise StudyCompanionError(
                f"Could not parse structured questions from the AI response ({exc}). Please try again."
            ) from exc

        normalized: list[dict[str, Any]] = []
        allowed_set = set(clean_types)
        for item in items:
            norm = _normalize_question_item(item, allowed_set, fallback_ref)
            if norm is not None:
                normalized.append(norm)
            if len(normalized) >= num_questions:
                break

        if not normalized:
            raise StudyCompanionError(
                "No grounded questions could be generated from the selected study material."
            )
        return normalized

    def generate_quiz(
        self,
        user_id: str,
        course_id: str | None = None,
        document_id: str | None = None,
        topic: str = "",
        difficulty: str = "medium",
        num_questions: int = 5,
        question_types: list[str] | None = None,
        title: str = "",
    ) -> QuizRecord:
        q_types = question_types or ["mcq", "true_false", "short_answer"]
        doc_ids = [document_id] if document_id else None
        context, sources, docs = self._gather_grounded_context(
            user_id=user_id,
            course_id=course_id,
            document_ids=doc_ids,
            topic=topic,
        )
        questions = self._generate_questions_from_context(
            user_id=user_id,
            num_questions=num_questions,
            question_types=q_types,
            difficulty=difficulty,
            topic=topic,
            context=context,
            sources=sources,
            event_type="generate_quiz",
        )
        resolved_course_id = course_id or (docs[0].course_id if docs else None)
        quiz_id = uuid.uuid4().hex
        now = utc_now_iso()
        quiz_title = title.strip() or f"Quiz: {topic.strip() or docs[0].original_filename}"
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO quizzes (
                    id, user_id, course_id, document_id, title, topic, difficulty,
                    question_count, questions_json, sources_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    quiz_id,
                    user_id,
                    resolved_course_id,
                    document_id,
                    quiz_title[:120],
                    topic.strip()[:80],
                    difficulty,
                    len(questions),
                    json.dumps(questions),
                    json.dumps(sources),
                    now,
                ),
            )
        return self.get_quiz(user_id, quiz_id)

    def get_quiz(self, user_id: str, quiz_id: str) -> QuizRecord:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM quizzes WHERE id = ? AND user_id = ?", (quiz_id, user_id)).fetchone()
        if row is None:
            raise AuthorizationError("Quiz not found or access denied.")
        return QuizRecord(
            id=row["id"],
            user_id=row["user_id"],
            course_id=row["course_id"],
            document_id=row["document_id"],
            title=row["title"],
            topic=row["topic"] or "",
            difficulty=row["difficulty"],
            question_count=int(row["question_count"]),
            questions=json.loads(row["questions_json"]),
            sources=json.loads(row["sources_json"] or "[]"),
            created_at=row["created_at"],
        )

    def list_quizzes(self, user_id: str) -> list[QuizRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute("SELECT * FROM quizzes WHERE user_id = ? ORDER BY created_at DESC", (user_id,)).fetchall()
        return [
            QuizRecord(
                id=r["id"],
                user_id=r["user_id"],
                course_id=r["course_id"],
                document_id=r["document_id"],
                title=r["title"],
                topic=r["topic"] or "",
                difficulty=r["difficulty"],
                question_count=int(r["question_count"]),
                questions=json.loads(r["questions_json"]),
                sources=json.loads(r["sources_json"] or "[]"),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def delete_quiz(self, user_id: str, quiz_id: str) -> None:
        self.get_quiz(user_id, quiz_id)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM quizzes WHERE id = ? AND user_id = ?", (quiz_id, user_id))

    def _grade_and_record_attempt(
        self,
        user_id: str,
        assessment_id: str,
        course_id: str | None,
        topic: str,
        mode: str,
        questions: list[dict[str, Any]],
        answers: dict[int, str] | dict[str, str],
        duration_seconds: int = 0,
        timed_out: bool = False,
    ) -> AttemptResult:
        str_answers = {str(k): str(v) for k, v in answers.items()}
        feedback_list: list[dict[str, Any]] = []
        total_score = 0.0
        max_score = float(len(questions))

        for idx, q in enumerate(questions):
            ans = str_answers.get(str(idx), "")
            is_correct, pts, detail = _grade_single_answer(q, ans)
            total_score += pts
            feedback_list.append(
                {
                    "index": idx,
                    "question": q["question"],
                    "question_type": q["question_type"],
                    "user_answer": ans,
                    "correct_answer": q["correct_answer"],
                    "is_correct": is_correct,
                    "points": pts,
                    "explanation": detail,
                    "source_ref": q.get("source_ref", ""),
                }
            )

        pct = round((total_score / max_score) * 100.0, 1) if max_score > 0 else 0.0
        attempt_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO quiz_attempts (
                    id, assessment_id, user_id, course_id, topic, mode,
                    answers_json, feedback_json, score, max_score, percentage,
                    duration_seconds, timed_out, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    assessment_id,
                    user_id,
                    course_id,
                    topic,
                    mode,
                    json.dumps(str_answers),
                    json.dumps(feedback_list),
                    total_score,
                    max_score,
                    pct,
                    max(0, int(duration_seconds)),
                    1 if timed_out else 0,
                    now,
                ),
            )

        return AttemptResult(
            id=attempt_id,
            assessment_id=assessment_id,
            user_id=user_id,
            course_id=course_id,
            topic=topic,
            mode=mode,
            answers=str_answers,
            feedback=feedback_list,
            score=total_score,
            max_score=max_score,
            percentage=pct,
            duration_seconds=max(0, int(duration_seconds)),
            timed_out=timed_out,
            created_at=now,
        )

    def submit_quiz_attempt(
        self,
        user_id: str,
        quiz_id: str,
        answers: dict[int, str] | dict[str, str],
        duration_seconds: int = 0,
    ) -> AttemptResult:
        quiz = self.get_quiz(user_id, quiz_id)
        return self._grade_and_record_attempt(
            user_id=user_id,
            assessment_id=quiz.id,
            course_id=quiz.course_id,
            topic=quiz.topic or quiz.title,
            mode="quiz",
            questions=quiz.questions,
            answers=answers,
            duration_seconds=duration_seconds,
            timed_out=False,
        )

    # --- D3. Flashcards ---

    def generate_flashcards(
        self,
        user_id: str,
        course_id: str | None = None,
        document_id: str | None = None,
        topic: str = "",
        num_cards: int = 6,
    ) -> list[FlashcardRecord]:
        if num_cards < 1 or num_cards > 25:
            raise ValidationError("Number of flashcards must be between 1 and 25.")
        doc_ids = [document_id] if document_id else None
        context, sources, docs = self._gather_grounded_context(
            user_id=user_id,
            course_id=course_id,
            document_ids=doc_ids,
            topic=topic,
        )
        prompt = build_flashcards_prompt(num_cards=num_cards, topic=topic, context=context)
        raw = self._call_llm(user_id, prompt, "generate_flashcards", use_fast_model=True)
        try:
            items = _extract_json_array(raw)
        except Exception as exc:
            raise StudyCompanionError(
                f"Could not parse flashcards from AI response ({exc}). Please try again."
            ) from exc

        resolved_course_id = course_id or (docs[0].course_id if docs else None)
        fallback_ref = sources[0]["filename"] if sources else "Uploaded material"
        created: list[FlashcardRecord] = []
        now = utc_now_iso()

        with self.db.transaction() as conn:
            for item in items[:num_cards]:
                q = str(item.get("question") or "").strip()
                a = str(item.get("answer") or "").strip()
                if not q or not a:
                    continue
                card_topic = str(item.get("topic") or topic or "").strip()[:80]
                src_ref = str(item.get("source_ref") or fallback_ref).strip()[:160]
                cid = uuid.uuid4().hex
                conn.execute(
                    """
                    INSERT INTO flashcards (
                        id, user_id, course_id, document_id, topic, question, answer,
                        mastery_status, source_ref, review_count, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'learning', ?, 0, ?, ?)
                    """,
                    (cid, user_id, resolved_course_id, document_id, card_topic, q, a, src_ref, now, now),
                )
                row = conn.execute("SELECT * FROM flashcards WHERE id = ?", (cid,)).fetchone()
                created.append(self._row_to_flashcard(row))

        if not created:
            raise StudyCompanionError("No flashcards could be generated from the selected content.")
        return created

    @staticmethod
    def _row_to_flashcard(row) -> FlashcardRecord:
        return FlashcardRecord(
            id=row["id"],
            user_id=row["user_id"],
            course_id=row["course_id"],
            document_id=row["document_id"],
            topic=row["topic"] or "",
            question=row["question"],
            answer=row["answer"],
            mastery_status=row["mastery_status"],
            source_ref=row["source_ref"] or "",
            review_count=int(row["review_count"] or 0),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_flashcard(
        self,
        user_id: str,
        question: str,
        answer: str,
        course_id: str | None = None,
        topic: str = "",
        source_ref: str = "",
    ) -> FlashcardRecord:
        q = (question or "").strip()
        a = (answer or "").strip()
        if not q or not a:
            raise ValidationError("Flashcard question and answer cannot be empty.")
        if course_id:
            self.materials.get_course(user_id, course_id)

        cid = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO flashcards (
                    id, user_id, course_id, document_id, topic, question, answer,
                    mastery_status, source_ref, review_count, created_at, updated_at
                )
                VALUES (?, ?, ?, NULL, ?, ?, ?, 'learning', ?, 0, ?, ?)
                """,
                (cid, user_id, course_id, topic.strip()[:80], q, a, source_ref.strip()[:160], now, now),
            )
            row = conn.execute("SELECT * FROM flashcards WHERE id = ?", (cid,)).fetchone()
        return self._row_to_flashcard(row)

    def get_flashcard(self, user_id: str, card_id: str) -> FlashcardRecord:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM flashcards WHERE id = ? AND user_id = ?", (card_id, user_id)).fetchone()
        if row is None:
            raise AuthorizationError("Flashcard not found or access denied.")
        return self._row_to_flashcard(row)

    def update_flashcard(
        self,
        user_id: str,
        card_id: str,
        question: str,
        answer: str,
        course_id: str | None = None,
        topic: str = "",
    ) -> FlashcardRecord:
        self.get_flashcard(user_id, card_id)
        if course_id:
            self.materials.get_course(user_id, course_id)
        q = (question or "").strip()
        a = (answer or "").strip()
        if not q or not a:
            raise ValidationError("Flashcard question and answer cannot be empty.")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE flashcards
                SET question = ?, answer = ?, course_id = ?, topic = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (q, a, course_id, topic.strip()[:80], now, card_id, user_id),
            )
        return self.get_flashcard(user_id, card_id)

    def set_flashcard_mastery(self, user_id: str, card_id: str, mastery_status: str) -> FlashcardRecord:
        if mastery_status not in VALID_MASTERY:
            raise ValidationError("Mastery status must be 'learning', 'known', or 'difficult'.")
        self.get_flashcard(user_id, card_id)
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE flashcards
                SET mastery_status = ?, review_count = review_count + 1, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (mastery_status, now, card_id, user_id),
            )
        return self.get_flashcard(user_id, card_id)

    def list_flashcards(
        self,
        user_id: str,
        course_id: str | None = None,
        topic: str | None = None,
        mastery_status: str | None = None,
    ) -> list[FlashcardRecord]:
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        if course_id:
            clauses.append("course_id = ?")
            params.append(course_id)
        if topic:
            clauses.append("lower(topic) = lower(?)")
            params.append(topic.strip())
        if mastery_status in VALID_MASTERY:
            clauses.append("mastery_status = ?")
            params.append(mastery_status)
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"SELECT * FROM flashcards WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC",
                tuple(params),
            ).fetchall()
        return [self._row_to_flashcard(r) for r in rows]

    def delete_flashcard(self, user_id: str, card_id: str) -> None:
        self.get_flashcard(user_id, card_id)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM flashcards WHERE id = ? AND user_id = ?", (card_id, user_id))

    # --- D4. Practice Exams ---

    def generate_practice_exam(
        self,
        user_id: str,
        course_id: str | None = None,
        document_ids: list[str] | None = None,
        title: str = "",
        topic: str = "",
        difficulty: str = "medium",
        num_questions: int = 8,
        question_types: list[str] | None = None,
        time_limit_minutes: int = 15,
    ) -> PracticeExamRecord:
        if time_limit_minutes < 0 or time_limit_minutes > 180:
            raise ValidationError("Exam time limit must be between 0 (untimed) and 180 minutes.")
        q_types = question_types or ["mcq", "true_false", "short_answer"]
        context, sources, docs = self._gather_grounded_context(
            user_id=user_id,
            course_id=course_id,
            document_ids=document_ids,
            topic=topic,
        )
        questions = self._generate_questions_from_context(
            user_id=user_id,
            num_questions=num_questions,
            question_types=q_types,
            difficulty=difficulty,
            topic=topic,
            context=context,
            sources=sources,
            event_type="generate_practice_exam",
        )
        resolved_course_id = course_id or (docs[0].course_id if docs else None)
        exam_id = uuid.uuid4().hex
        now = utc_now_iso()
        used_doc_ids = [d.id for d in docs]
        exam_title = title.strip() or f"Practice Exam: {topic.strip() or docs[0].original_filename}"
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO practice_exams (
                    id, user_id, course_id, document_ids_json, title, topic, difficulty,
                    question_types_json, time_limit_minutes, questions_json, sources_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exam_id,
                    user_id,
                    resolved_course_id,
                    json.dumps(used_doc_ids),
                    exam_title[:120],
                    topic.strip()[:80],
                    difficulty,
                    json.dumps(q_types),
                    time_limit_minutes,
                    json.dumps(questions),
                    json.dumps(sources),
                    now,
                ),
            )
        return self.get_practice_exam(user_id, exam_id)

    def get_practice_exam(self, user_id: str, exam_id: str) -> PracticeExamRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM practice_exams WHERE id = ? AND user_id = ?",
                (exam_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Practice exam not found or access denied.")
        return PracticeExamRecord(
            id=row["id"],
            user_id=row["user_id"],
            course_id=row["course_id"],
            document_ids=json.loads(row["document_ids_json"] or "[]"),
            title=row["title"],
            topic=row["topic"] or "",
            difficulty=row["difficulty"],
            question_types=json.loads(row["question_types_json"] or "[]"),
            time_limit_minutes=int(row["time_limit_minutes"] or 0),
            questions=json.loads(row["questions_json"]),
            sources=json.loads(row["sources_json"] or "[]"),
            created_at=row["created_at"],
        )

    def list_practice_exams(self, user_id: str) -> list[PracticeExamRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM practice_exams WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [
            PracticeExamRecord(
                id=r["id"],
                user_id=r["user_id"],
                course_id=r["course_id"],
                document_ids=json.loads(r["document_ids_json"] or "[]"),
                title=r["title"],
                topic=r["topic"] or "",
                difficulty=r["difficulty"],
                question_types=json.loads(r["question_types_json"] or "[]"),
                time_limit_minutes=int(r["time_limit_minutes"] or 0),
                questions=json.loads(r["questions_json"]),
                sources=json.loads(r["sources_json"] or "[]"),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def submit_practice_exam(
        self,
        user_id: str,
        exam_id: str,
        answers: dict[int, str] | dict[str, str],
        duration_seconds: int = 0,
        timed_out: bool = False,
    ) -> AttemptResult:
        exam = self.get_practice_exam(user_id, exam_id)
        return self._grade_and_record_attempt(
            user_id=user_id,
            assessment_id=exam.id,
            course_id=exam.course_id,
            topic=exam.topic or exam.title,
            mode="exam",
            questions=exam.questions,
            answers=answers,
            duration_seconds=duration_seconds,
            timed_out=timed_out,
        )

    def list_attempts(self, user_id: str, assessment_id: str | None = None) -> list[AttemptResult]:
        sql = "SELECT * FROM quiz_attempts WHERE user_id = ?"
        params: list[Any] = [user_id]
        if assessment_id:
            sql += " AND assessment_id = ?"
            params.append(assessment_id)
        sql += " ORDER BY created_at DESC"
        with self.db.transaction() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [
            AttemptResult(
                id=r["id"],
                assessment_id=r["assessment_id"],
                user_id=r["user_id"],
                course_id=r["course_id"],
                topic=r["topic"] or "",
                mode=r["mode"],
                answers=json.loads(r["answers_json"]),
                feedback=json.loads(r["feedback_json"]),
                score=float(r["score"]),
                max_score=float(r["max_score"]),
                percentage=float(r["percentage"]),
                duration_seconds=int(r["duration_seconds"] or 0),
                timed_out=bool(r["timed_out"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    # --- D5. Learning Explanations ---

    def generate_learning_explanation(
        self,
        user_id: str,
        concept: str,
        level: str = "intermediate",
        step_by_step: bool = True,
        include_examples: bool = True,
        course_id: str | None = None,
        document_ids: list[str] | None = None,
        followup_question: str = "",
        prior_explanation: str = "",
    ) -> ExplanationResult:
        cleaned_concept = (concept or "").strip()
        if not cleaned_concept:
            raise ValidationError("Please enter a concept or topic to explain.")
        if level not in EXPLANATION_LEVELS:
            raise ValidationError("Explanation level must be beginner, intermediate, or advanced.")

        query_for_ctx = f"{cleaned_concept} {followup_question}".strip()
        context, sources, _ = self._gather_grounded_context(
            user_id=user_id,
            course_id=course_id,
            document_ids=document_ids,
            topic=query_for_ctx,
        )
        prompt = build_learning_explanation_prompt(
            concept=cleaned_concept,
            level=level,
            step_by_step=step_by_step,
            include_examples=include_examples,
            context=context,
            followup_question=followup_question,
            prior_explanation=prior_explanation,
        )
        explanation_text = self._call_llm(user_id, prompt, "generate_explanation") or NOT_FOUND_MESSAGE
        from rag.pipeline import SourceCitation

        citations = [
            SourceCitation(
                filename=s["filename"],
                page=s.get("page"),
                file_type=s.get("file_type"),
                document_id=s.get("document_id"),
                course_name=s.get("course_name"),
            )
            for s in sources
        ]
        return ExplanationResult(
            concept=cleaned_concept,
            level=level,
            step_by_step=step_by_step,
            include_examples=include_examples,
            explanation=explanation_text,
            sources=sources,
            sources_summary=build_sources_summary(citations),
        )

    # --- D6. Study Notes ---

    def generate_study_notes(
        self,
        user_id: str,
        document_id: str | None = None,
        course_id: str | None = None,
        topic: str = "",
        chapter: str = "",
        title: str = "",
    ) -> StudyNoteRecord:
        doc_ids = [document_id] if document_id else None
        context, sources, docs = self._gather_grounded_context(
            user_id=user_id,
            course_id=course_id,
            document_ids=doc_ids,
            chapter_or_section=chapter,
            topic=topic,
        )
        prompt = build_study_notes_prompt(topic=topic or chapter, context=context)
        notes_text = self._call_llm(user_id, prompt, "generate_study_notes") or NOT_FOUND_MESSAGE

        resolved_course_id = course_id or (docs[0].course_id if docs else None)
        note_title = title.strip() or f"Study Notes: {topic.strip() or chapter.strip() or docs[0].original_filename}"
        return self.save_study_note(
            user_id=user_id,
            title=note_title,
            content=notes_text,
            course_id=resolved_course_id,
            document_id=document_id,
            topic=topic,
            chapter=chapter,
            note_type="study_note",
            sources=sources,
        )

    def save_study_note(
        self,
        user_id: str,
        title: str,
        content: str,
        course_id: str | None = None,
        document_id: str | None = None,
        topic: str = "",
        chapter: str = "",
        note_type: str = "study_note",
        sources: list[dict[str, Any]] | None = None,
    ) -> StudyNoteRecord:
        clean_title = " ".join((title or "").split())[:120]
        clean_content = (content or "").strip()
        if not clean_title:
            raise ValidationError("Study note title cannot be empty.")
        if not clean_content:
            raise ValidationError("Study note content cannot be empty.")
        if course_id:
            self.materials.get_course(user_id, course_id)
        if document_id:
            self.materials.get_document(user_id, document_id)

        nid = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO saved_materials (
                    id, user_id, document_id, conversation_id, course_id, topic, chapter,
                    note_type, title, content, sources_json, created_at, updated_at
                )
                VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    nid,
                    user_id,
                    document_id,
                    course_id,
                    topic.strip()[:80],
                    chapter.strip()[:80],
                    note_type,
                    clean_title,
                    clean_content,
                    json.dumps(sources or []),
                    now,
                    now,
                ),
            )
        return self.get_study_note(user_id, nid)

    def get_study_note(self, user_id: str, note_id: str) -> StudyNoteRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM saved_materials WHERE id = ? AND user_id = ?",
                (note_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Study note not found or access denied.")
        return StudyNoteRecord(
            id=row["id"],
            user_id=row["user_id"],
            course_id=row["course_id"],
            document_id=row["document_id"],
            topic=row["topic"] or "",
            chapter=row["chapter"] or "",
            note_type=row["note_type"] or "note",
            title=row["title"],
            content=row["content"],
            sources=json.loads(row["sources_json"] or "[]"),
            created_at=row["created_at"],
            updated_at=row["updated_at"] or row["created_at"],
        )

    def update_study_note(
        self,
        user_id: str,
        note_id: str,
        title: str,
        content: str,
        course_id: str | None = None,
        topic: str = "",
        chapter: str = "",
    ) -> StudyNoteRecord:
        self.get_study_note(user_id, note_id)
        if course_id:
            self.materials.get_course(user_id, course_id)
        clean_title = " ".join((title or "").split())[:120]
        clean_content = (content or "").strip()
        if not clean_title or not clean_content:
            raise ValidationError("Title and content cannot be empty.")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE saved_materials
                SET title = ?, content = ?, course_id = ?, topic = ?, chapter = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (clean_title, clean_content, course_id, topic.strip()[:80], chapter.strip()[:80], now, note_id, user_id),
            )
        return self.get_study_note(user_id, note_id)

    def list_study_notes(self, user_id: str, course_id: str | None = None) -> list[StudyNoteRecord]:
        sql = "SELECT * FROM saved_materials WHERE user_id = ?"
        params: list[Any] = [user_id]
        if course_id:
            sql += " AND course_id = ?"
            params.append(course_id)
        sql += " ORDER BY COALESCE(NULLIF(updated_at, ''), created_at) DESC"
        with self.db.transaction() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [
            StudyNoteRecord(
                id=r["id"],
                user_id=r["user_id"],
                course_id=r["course_id"],
                document_id=r["document_id"],
                topic=r["topic"] or "",
                chapter=r["chapter"] or "",
                note_type=r["note_type"] or "note",
                title=r["title"],
                content=r["content"],
                sources=json.loads(r["sources_json"] or "[]"),
                created_at=r["created_at"],
                updated_at=r["updated_at"] or r["created_at"],
            )
            for r in rows
        ]

    def delete_study_note(self, user_id: str, note_id: str) -> None:
        self.get_study_note(user_id, note_id)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM saved_materials WHERE id = ? AND user_id = ?", (note_id, user_id))
