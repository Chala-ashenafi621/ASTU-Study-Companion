"""User-scoped conversational AI engine, RAG integration, attachments, message controls, and chat tools."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Iterator

from llama_index.core import Settings

from auth.service import AuthService

if TYPE_CHECKING:
    from agent.study_agent import StudyAgentService
from config.prompts import (
    AUTO_TITLE_PROMPT,
    CHAT_TOOL_INSTRUCTIONS,
    DEFAULT_ANSWER_STYLE,
    GENERAL_ASSISTANT_SYSTEM_PROMPT,
    NOT_FOUND_MESSAGE,
    build_chat_tool_prompt,
    build_general_chat_prompt,
    build_hybrid_chat_prompt,
)
from config.settings import AppConfig
from rag.models import get_fast_llm, record_token_usage
from rag.pipeline import (
    QueryOptions,
    QueryResult,
    RetrievedChunk,
    SourceCitation,
    build_sources_summary,
    format_history_text,
    is_insufficient_answer,
    query_index_with_options,
    stream_question_answer,
)
from rag.providers import AIProvider, DEFAULT_PROVIDER_REGISTRY
from rag.store import load_existing_vector_index
from services.materials import STATUS_INDEXED, DocumentRecord, MaterialService
from storage.database import Database, utc_now_iso
from utils.cache_utils import BoundedTTLCache, build_cache_key, get_user_data_version
from utils.error_utils import (
    AuthorizationError,
    StudyCompanionError,
    ValidationError,
    format_friendly_api_error,
    redact_api_key,
)
from utils.file_utils import sha256_bytes
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.qa")

VALID_ASSISTANT_MODES = {"auto", "agent", "general", "study_materials"}
VALID_MESSAGE_STATUSES = {"completed", "generating", "stopped", "failed"}
DEFAULT_AUTO_TITLES = {"New Study Session", "New Chat", ""}


@dataclass(frozen=True)
class ConversationRecord:
    """User-owned conversation thread."""

    id: str
    user_id: str
    title: str
    course_id: str | None
    created_at: str
    updated_at: str
    is_archived: bool = False
    default_mode: str = "auto"
    attached_document_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ConversationSearchHit:
    """Matching conversation and preview snippet from conversation search."""

    conversation: ConversationRecord
    matched_snippet: str


@dataclass(frozen=True)
class MessageFeedbackRecord:
    """User-private helpful/unhelpful rating and optional comment on an assistant answer."""

    id: str
    message_id: str
    conversation_id: str
    user_id: str
    rating: str
    comment: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class MessageRecord:
    """Persisted user or assistant chat message with status, attachments, citations, and metadata."""

    id: str
    conversation_id: str
    user_id: str
    role: str
    content: str
    answer_style: str
    sources: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    metadata: dict[str, Any]
    created_at: str
    mode: str = "auto"
    status: str = "completed"
    attachments: list[dict[str, Any]] = field(default_factory=list)
    request_id: str = ""
    edited_at: str = ""
    error_message: str = ""


@dataclass(frozen=True)
class SavedNoteRecord:
    """User-saved study note or bookmarked Q&A answer."""

    id: str
    user_id: str
    document_id: str | None
    conversation_id: str | None
    title: str
    content: str
    created_at: str


@dataclass(frozen=True)
class AgentExecutionRecord:
    """Persisted per-tool execution log entry for an AI Agent turn."""

    id: str
    conversation_id: str
    user_id: str
    user_message_id: str
    assistant_message_id: str
    user_message: str
    agent_response: str
    tool_name: str
    tool_arguments: dict[str, Any]
    tool_status: str
    output_preview: str
    duration_ms: float
    created_at: str


def _row_to_conversation(row) -> ConversationRecord:
    keys = row.keys()
    return ConversationRecord(
        id=row["id"],
        user_id=row["user_id"],
        title=row["title"],
        course_id=row["course_id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        is_archived=bool(row["is_archived"]) if "is_archived" in keys and row["is_archived"] is not None else False,
        default_mode=(row["default_mode"] if "default_mode" in keys and row["default_mode"] else "auto"),
        attached_document_ids=json.loads(row["attached_document_ids_json"] or "[]")
        if "attached_document_ids_json" in keys
        else [],
    )


def _row_to_message(row) -> MessageRecord:
    keys = row.keys()
    return MessageRecord(
        id=row["id"],
        conversation_id=row["conversation_id"],
        user_id=row["user_id"],
        role=row["role"],
        content=row["content"],
        answer_style=row["answer_style"] or "",
        sources=json.loads(row["sources_json"] or "[]"),
        retrieved_chunks=json.loads(row["retrieved_chunks_json"] or "[]"),
        metadata=json.loads(row["metadata_json"] or "{}"),
        created_at=row["created_at"],
        mode=(row["mode"] if "mode" in keys and row["mode"] else "auto"),
        status=(row["status"] if "status" in keys and row["status"] else "completed"),
        attachments=json.loads(row["attachments_json"] or "[]") if "attachments_json" in keys else [],
        request_id=(row["request_id"] if "request_id" in keys and row["request_id"] else ""),
        edited_at=(row["edited_at"] if "edited_at" in keys and row["edited_at"] else ""),
        error_message=(row["error_message"] if "error_message" in keys and row["error_message"] else ""),
    )


def _row_to_saved_note(row) -> SavedNoteRecord:
    return SavedNoteRecord(
        id=row["id"],
        user_id=row["user_id"],
        document_id=row["document_id"],
        conversation_id=row["conversation_id"],
        title=row["title"],
        content=row["content"],
        created_at=row["created_at"],
    )


def _derive_deterministic_title(question: str) -> str:
    cleaned = re.sub(r"\s+", " ", (question or "").strip()).strip("?!.")
    if not cleaned:
        return "New Chat"
    words = cleaned.split()
    title = " ".join(words[:7])
    return title[:56] + ("..." if len(title) > 56 or len(words) > 7 else "")


def group_conversations_by_date(
    conversations: list[ConversationRecord],
    now: datetime | None = None,
) -> list[tuple[str, list[ConversationRecord]]]:
    """Group conversations by Today, Yesterday, Previous 7 Days, and Older based on updated_at."""
    ref_dt = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today_date = ref_dt.date()

    buckets: dict[str, list[ConversationRecord]] = {
        "Today": [],
        "Yesterday": [],
        "Previous 7 Days": [],
        "Older": [],
    }
    for conv in conversations:
        ts_raw = conv.updated_at or conv.created_at
        try:
            dt = datetime.fromisoformat(ts_raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            conv_date = dt.astimezone(timezone.utc).date()
            delta_days = (today_date - conv_date).days
        except ValueError:
            delta_days = 999

        if delta_days <= 0:
            buckets["Today"].append(conv)
        elif delta_days == 1:
            buckets["Yesterday"].append(conv)
        elif delta_days <= 7:
            buckets["Previous 7 Days"].append(conv)
        else:
            buckets["Older"].append(conv)

    return [(label, items) for label, items in buckets.items() if items]


def _build_bounded_history(
    messages: list[MessageRecord],
    max_turns: int = 10,
    max_chars: int = 6500,
) -> list[dict[str, str]]:
    """Select recent completed turns within character budget so long chats and quizzes stay fast and accurate."""
    eligible = [
        m
        for m in messages
        if m.status in {"completed", "stopped"} and not m.content.startswith("⚠️") and m.content.strip()
    ]
    recent = eligible[-max_turns:]
    selected: list[dict[str, str]] = []
    used = 0
    for idx, m in enumerate(reversed(recent)):
        per_msg_cap = 2800 if idx == 0 else 1000
        snippet = m.content.strip()[:per_msg_cap]
        if used > 0 and used + len(snippet) > max_chars:
            break
        selected.append({"role": m.role, "content": snippet})
        used += len(snippet)
    selected.reverse()
    return selected


class QAService:
    """Conversational AI & RAG coordinator supporting tool-using AI Agent, general chat, grounded study mode, streaming, edits, attachments, and tools."""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        materials: MaterialService,
        auth: AuthService | None = None,
        provider: AIProvider | None = None,
        agent_service: StudyAgentService | None = None,
        agent_llm: Any = None,
        use_agent: bool | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.materials = materials
        self.auth = auth
        self._has_custom_provider = provider is not None
        self.provider: AIProvider = provider or DEFAULT_PROVIDER_REGISTRY.create(config, "gemini")
        if agent_service is not None:
            self.agent: StudyAgentService = agent_service
        else:
            from agent.study_agent import StudyAgentService as _StudyAgentService

            self.agent = _StudyAgentService(
                config=config,
                materials=materials,
                llm=agent_llm,
                qa_service=self,
            )
        if getattr(self.agent, "qa_service", None) is None:
            self.agent.qa_service = self
        self._use_agent = use_agent
        self._response_cache = BoundedTTLCache(max_items=256, ttl_seconds=900.0)
        self._stop_lock = threading.RLock()
        self._stop_events: dict[str, threading.Event] = {}

    def _should_use_agent(self, requested_mode: str, strategy: str) -> bool:
        """Determine whether to route this turn through the LlamaIndex tool-using AI Agent."""
        mode = (requested_mode or "auto").strip().lower()
        if mode == "general":
            return False
        if mode == "agent":
            return True
        if self._use_agent is not None:
            return self._use_agent
        if self.agent._explicit_llm is not None:
            return True
        if self._has_custom_provider:
            return False
        llm = self.agent._resolve_llm()
        return bool(getattr(getattr(llm, "metadata", None), "is_function_calling_model", False))

    # --- Cooperative Stop Controls ---

    def _register_stop_event(self, conversation_id: str) -> threading.Event:
        ev = threading.Event()
        with self._stop_lock:
            self._stop_events[conversation_id] = ev
        return ev

    def request_stop(self, user_id: str, conversation_id: str) -> bool:
        """Signal cooperative cancellation for an active streaming generation on this conversation."""
        self.get_conversation(user_id, conversation_id)
        with self._stop_lock:
            ev = self._stop_events.get(conversation_id)
            if ev is not None:
                ev.set()
                return True
        return False

    def _clear_stop_event(self, conversation_id: str, ev: threading.Event) -> None:
        with self._stop_lock:
            if self._stop_events.get(conversation_id) is ev:
                self._stop_events.pop(conversation_id, None)

    # --- Conversations ---

    def create_conversation(
        self,
        user_id: str,
        title: str = "New Chat",
        course_id: str | None = None,
        default_mode: str = "auto",
    ) -> ConversationRecord:
        if course_id:
            self.materials.get_course(user_id, course_id)
        mode = default_mode if default_mode in VALID_ASSISTANT_MODES else "auto"
        clean_title = " ".join((title or "").split())[:100] or "New Chat"
        conv_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO conversations (
                    id, user_id, title, course_id, is_archived, default_mode, attached_document_ids_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 0, ?, '[]', ?, ?)
                """,
                (conv_id, user_id, clean_title, course_id, mode, now, now),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        return _row_to_conversation(row)

    def list_conversations(self, user_id: str, include_archived: bool = False) -> list[ConversationRecord]:
        with self.db.transaction() as conn:
            if include_archived:
                rows = conn.execute(
                    "SELECT * FROM conversations WHERE user_id = ? ORDER BY is_archived ASC, updated_at DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM conversations WHERE user_id = ? AND is_archived = 0 ORDER BY updated_at DESC",
                    (user_id,),
                ).fetchall()
        return [_row_to_conversation(r) for r in rows]

    def get_conversation(self, user_id: str, conversation_id: str) -> ConversationRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Conversation not found or access denied.")
        return _row_to_conversation(row)

    def update_conversation_settings(
        self,
        user_id: str,
        conversation_id: str,
        default_mode: str | None = None,
        attached_document_ids: list[str] | None = None,
    ) -> ConversationRecord:
        conv = self.get_conversation(user_id, conversation_id)
        new_mode = default_mode if (default_mode in VALID_ASSISTANT_MODES) else conv.default_mode
        new_docs = conv.attached_document_ids
        if attached_document_ids is not None:
            for did in attached_document_ids:
                self.materials.get_document(user_id, did)
            new_docs = list(dict.fromkeys(attached_document_ids))
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET default_mode = ?, attached_document_ids_json = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (new_mode, json.dumps(new_docs), now, conversation_id, user_id),
            )
        return self.get_conversation(user_id, conversation_id)

    def rename_conversation(self, user_id: str, conversation_id: str, new_title: str) -> ConversationRecord:
        self.get_conversation(user_id, conversation_id)
        clean_title = " ".join((new_title or "").split())[:100]
        if not clean_title:
            raise ValidationError("Conversation title cannot be empty.")
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (clean_title, now, conversation_id, user_id),
            )
        return self.get_conversation(user_id, conversation_id)

    def archive_conversation(self, user_id: str, conversation_id: str, archived: bool = True) -> ConversationRecord:
        self.get_conversation(user_id, conversation_id)
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE conversations SET is_archived = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (1 if archived else 0, now, conversation_id, user_id),
            )
        return self.get_conversation(user_id, conversation_id)

    def search_conversations(
        self,
        user_id: str,
        query: str,
        include_archived: bool = True,
    ) -> list[ConversationSearchHit]:
        cleaned = (query or "").strip().lower()
        if not cleaned:
            return [
                ConversationSearchHit(conversation=c, matched_snippet="")
                for c in self.list_conversations(user_id, include_archived=include_archived)
            ]

        pattern = f"%{cleaned}%"
        arch_clause = "" if include_archived else " AND c.is_archived = 0"
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT c.*,
                       (SELECT m.content FROM messages m
                        WHERE m.conversation_id = c.id AND m.user_id = c.user_id AND lower(m.content) LIKE ?
                        ORDER BY m.created_at DESC LIMIT 1) AS snippet
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id AND m.user_id = c.user_id
                WHERE c.user_id = ?{arch_clause}
                  AND (lower(c.title) LIKE ? OR lower(COALESCE(m.content, '')) LIKE ?)
                ORDER BY c.updated_at DESC
                """,
                (pattern, user_id, pattern, pattern),
            ).fetchall()

        hits: list[ConversationSearchHit] = []
        for r in rows:
            raw_snippet = (r["snippet"] or "").strip()
            if len(raw_snippet) > 160:
                pos = raw_snippet.lower().find(cleaned)
                if pos != -1:
                    start = max(0, pos - 50)
                    end = min(len(raw_snippet), pos + len(cleaned) + 90)
                    prefix = "..." if start > 0 else ""
                    suffix = "..." if end < len(raw_snippet) else ""
                    snippet = f"{prefix}{raw_snippet[start:end]}{suffix}"
                else:
                    snippet = raw_snippet[:157] + "..."
            else:
                snippet = raw_snippet
            hits.append(ConversationSearchHit(conversation=_row_to_conversation(r), matched_snippet=snippet))
        return hits

    def delete_conversation(self, user_id: str, conversation_id: str) -> None:
        self.get_conversation(user_id, conversation_id)
        self.agent.clear_session_memory(user_id, conversation_id)
        with self._stop_lock:
            self._stop_events.pop(conversation_id, None)
        with self.db.transaction() as conn:
            conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            )

    def get_messages(self, user_id: str, conversation_id: str) -> list[MessageRecord]:
        self.get_conversation(user_id, conversation_id)
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ? AND user_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id, user_id),
            ).fetchall()
        return [_row_to_message(r) for r in rows]

    def get_message(self, user_id: str, message_id: str) -> MessageRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM messages WHERE id = ? AND user_id = ?",
                (message_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Message not found or access denied.")
        return _row_to_message(row)

    def append_message(
        self,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        answer_style: str = "",
        sources: list[dict[str, Any]] | None = None,
        retrieved_chunks: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
        mode: str = "auto",
        status: str = "completed",
        attachments: list[dict[str, Any]] | None = None,
        request_id: str = "",
        error_message: str = "",
    ) -> MessageRecord:
        self.get_conversation(user_id, conversation_id)
        msg_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, user_id, role, content, answer_style, mode, status,
                    attachments_json, request_id, edited_at, error_message,
                    sources_json, retrieved_chunks_json, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    user_id,
                    role,
                    content,
                    answer_style,
                    mode if mode in VALID_ASSISTANT_MODES else "auto",
                    status if status in VALID_MESSAGE_STATUSES else "completed",
                    json.dumps(attachments or []),
                    request_id[:64],
                    error_message[:400],
                    json.dumps(sources or []),
                    json.dumps(retrieved_chunks or []),
                    json.dumps(metadata or {}),
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ? AND user_id = ?",
                (now, conversation_id, user_id),
            )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        return _row_to_message(row)

    def _update_message_record(
        self,
        user_id: str,
        message_id: str,
        content: str,
        status: str,
        answer_style: str = "",
        mode: str = "auto",
        sources: list[dict[str, Any]] | None = None,
        retrieved_chunks: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
        error_message: str = "",
    ) -> MessageRecord:
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE messages
                SET content = ?, status = ?, answer_style = ?, mode = ?,
                    sources_json = ?, retrieved_chunks_json = ?, metadata_json = ?, error_message = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    content,
                    status if status in VALID_MESSAGE_STATUSES else "completed",
                    answer_style,
                    mode if mode in VALID_ASSISTANT_MODES else "auto",
                    json.dumps(sources or []),
                    json.dumps(retrieved_chunks or []),
                    json.dumps(metadata or {}),
                    error_message[:400],
                    message_id,
                    user_id,
                ),
            )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
        return _row_to_message(row)

    # --- Saved Study Notes ---

    def save_study_note(
        self,
        user_id: str,
        title: str,
        content: str,
        document_id: str | None = None,
        conversation_id: str | None = None,
    ) -> SavedNoteRecord:
        clean_title = " ".join((title or "").split())[:120]
        clean_content = (content or "").strip()
        if not clean_title:
            raise ValidationError("Study note title cannot be empty.")
        if not clean_content:
            raise ValidationError("Study note content cannot be empty.")
        if document_id:
            self.materials.get_document(user_id, document_id)
        if conversation_id:
            self.get_conversation(user_id, conversation_id)

        note_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO saved_materials (id, user_id, document_id, conversation_id, title, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (note_id, user_id, document_id, conversation_id, clean_title, clean_content, now),
            )
            row = conn.execute("SELECT * FROM saved_materials WHERE id = ?", (note_id,)).fetchone()
        return _row_to_saved_note(row)

    def list_saved_notes(self, user_id: str) -> list[SavedNoteRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM saved_materials WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [_row_to_saved_note(r) for r in rows]

    def delete_saved_note(self, user_id: str, note_id: str) -> None:
        with self.db.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM saved_materials WHERE id = ? AND user_id = ?",
                (note_id, user_id),
            )
            if cur.rowcount == 0:
                raise AuthorizationError("Saved study note not found or access denied.")

    # --- Answer Feedback (E6) ---

    def rate_message(
        self,
        user_id: str,
        message_id: str,
        rating: str,
        comment: str = "",
    ) -> MessageFeedbackRecord:
        clean_rating = (rating or "").strip().lower()
        if clean_rating not in {"helpful", "unhelpful"}:
            raise ValidationError("Rating must be 'helpful' or 'unhelpful'.")
        clean_comment = (comment or "").strip()[:500]
        now = utc_now_iso()

        with self.db.transaction() as conn:
            msg_row = conn.execute(
                "SELECT id, conversation_id, role FROM messages WHERE id = ? AND user_id = ?",
                (message_id, user_id),
            ).fetchone()
            if msg_row is None:
                raise AuthorizationError("Message not found or access denied.")
            if msg_row["role"] != "assistant":
                raise ValidationError("Only assistant answers can be rated.")

            existing = conn.execute(
                "SELECT id FROM message_feedback WHERE message_id = ? AND user_id = ?",
                (message_id, user_id),
            ).fetchone()
            if existing is not None:
                conn.execute(
                    """
                    UPDATE message_feedback
                    SET rating = ?, comment = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (clean_rating, clean_comment, now, existing["id"], user_id),
                )
                fid = existing["id"]
            else:
                fid = uuid.uuid4().hex
                conn.execute(
                    """
                    INSERT INTO message_feedback (
                        id, message_id, conversation_id, user_id, rating, comment, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (fid, message_id, msg_row["conversation_id"], user_id, clean_rating, clean_comment, now, now),
                )
            row = conn.execute("SELECT * FROM message_feedback WHERE id = ?", (fid,)).fetchone()
        return MessageFeedbackRecord(
            id=row["id"],
            message_id=row["message_id"],
            conversation_id=row["conversation_id"],
            user_id=row["user_id"],
            rating=row["rating"],
            comment=row["comment"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_message_feedback(self, user_id: str, message_id: str) -> MessageFeedbackRecord | None:
        with self.db.transaction() as conn:
            msg_exists = conn.execute(
                "SELECT id FROM messages WHERE id = ? AND user_id = ?",
                (message_id, user_id),
            ).fetchone()
            if msg_exists is None:
                raise AuthorizationError("Message not found or access denied.")
            row = conn.execute(
                "SELECT * FROM message_feedback WHERE message_id = ? AND user_id = ?",
                (message_id, user_id),
            ).fetchone()
        if row is None:
            return None
        return MessageFeedbackRecord(
            id=row["id"],
            message_id=row["message_id"],
            conversation_id=row["conversation_id"],
            user_id=row["user_id"],
            rating=row["rating"],
            comment=row["comment"] or "",
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_conversation_feedback(self, user_id: str, conversation_id: str) -> dict[str, MessageFeedbackRecord]:
        self.get_conversation(user_id, conversation_id)
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM message_feedback WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchall()
        return {
            r["message_id"]: MessageFeedbackRecord(
                id=r["id"],
                message_id=r["message_id"],
                conversation_id=r["conversation_id"],
                user_id=r["user_id"],
                rating=r["rating"],
                comment=r["comment"] or "",
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        }

    # --- Chat File Attachments (Section 6) ---

    def attach_files_in_chat(
        self,
        user_id: str,
        files: list[tuple[str | None, bytes, str | None]],
        conversation_id: str | None = None,
        course_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[Any]]:
        """
        Validate, ingest/index (or resolve existing duplicate) files attached inside chat.

        Returns (attachment_metadata_list, UploadItemResult_list).
        """
        if not files:
            return [], []
        if conversation_id:
            self.get_conversation(user_id, conversation_id)
        if course_id:
            self.materials.get_course(user_id, course_id)

        upload_results = self.materials.upload_documents(
            user_id=user_id,
            files=files,
            course_id=course_id,
        )
        attachments: list[dict[str, Any]] = []
        for (raw_name, payload, _), res in zip(files, upload_results):
            if res.status == "error":
                raise ValidationError(f"{res.filename}: {res.message}")
            digest = sha256_bytes(payload)
            doc: DocumentRecord | None = self.materials.find_document_by_hash(user_id, digest)
            if doc is not None:
                attachments.append(
                    {
                        "document_id": doc.id,
                        "filename": doc.original_filename,
                        "file_type": doc.file_type,
                        "size_bytes": doc.size_bytes,
                        "page_info": doc.page_info,
                        "status": doc.status,
                    }
                )

        if conversation_id and attachments:
            conv = self.get_conversation(user_id, conversation_id)
            merged_ids = list(
                dict.fromkeys([*conv.attached_document_ids, *(a["document_id"] for a in attachments)])
            )
            self.update_conversation_settings(
                user_id,
                conversation_id,
                attached_document_ids=merged_ids,
            )

        return attachments, upload_results

    # --- Auto Title Generation ---

    def _maybe_auto_title(self, user_id: str, conversation: ConversationRecord, first_question: str) -> str:
        if conversation.title not in DEFAULT_AUTO_TITLES:
            return conversation.title
        title = _derive_deterministic_title(first_question)
        fast_llm = get_fast_llm(self.config)
        if fast_llm is not None and "Mock" not in type(fast_llm).__name__:
            try:
                generated = self.provider.generate(
                    AUTO_TITLE_PROMPT.format(message=first_question[:300]),
                    model_override=self.config.fast_llm_model or self.config.llm_model,
                )
                cleaned = " ".join(generated.strip().strip('"').strip("'").split())
                if 2 <= len(cleaned) <= 60:
                    title = cleaned
            except Exception:
                pass
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE conversations SET title = ? WHERE id = ? AND user_id = ?",
                (title, conversation.id, user_id),
            )
        return title

    # --- Core Conversational Execution Helpers ---

    def _resolve_execution_strategy(
        self,
        user_id: str,
        requested_mode: str,
        course_id: str | None,
        document_ids: list[str] | None,
    ) -> tuple[str, list[DocumentRecord]]:
        """Determine whether to run 'general' AI or 'study_materials' RAG and return matching indexed docs."""
        mode = requested_mode if requested_mode in VALID_ASSISTANT_MODES else "auto"

        if course_id:
            self.materials.get_course(user_id, course_id)
        if document_ids:
            for doc_id in document_ids:
                self.materials.get_document(user_id, doc_id)

        if mode == "general":
            return "general", []

        indexed_docs = self.materials.list_documents(
            user_id=user_id,
            course_id=course_id,
            status=STATUS_INDEXED,
        )
        if document_ids:
            allowed_ids = set(document_ids)
            indexed_docs = [d for d in indexed_docs if d.id in allowed_ids]

        if mode == "study_materials":
            if not indexed_docs:
                raise StudyCompanionError(
                    "No indexed study materials match the selected knowledge source. "
                    "Upload and index a document (or switch to General AI mode)."
                )
            return "study_materials", indexed_docs

        # Auto/Agent mode: use study materials whenever scoped or indexed materials exist; otherwise General AI.
        if course_id or document_ids:
            if not indexed_docs:
                raise StudyCompanionError(
                    "No indexed study materials match the selected course or attached files."
                )
            return "study_materials", indexed_docs

        if indexed_docs:
            return "study_materials", indexed_docs

        if mode == "agent":
            return "agent", []

        return "general", []

    def _sources_to_dicts(self, sources: list[SourceCitation]) -> list[dict[str, Any]]:
        return [
            {
                "filename": s.filename,
                "page": s.page,
                "score": s.score,
                "file_type": s.file_type,
                "document_id": s.document_id,
                "course_name": s.course_name,
                "section": s.section,
            }
            for s in sources
        ]

    def _chunks_to_dicts(self, chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "rank": c.rank,
                "filename": c.filename,
                "page": c.page,
                "score": c.score,
                "text": c.text,
                "file_type": c.file_type,
                "document_id": c.document_id,
                "course_name": c.course_name,
                "section": c.section,
            }
            for c in chunks
        ]

    def _run_general_ai(
        self,
        question: str,
        history_turns: list[dict[str, str]],
        answer_style: str,
        follow_up_action: str | None = None,
    ) -> QueryResult:
        t0 = time.perf_counter()
        history_text = format_history_text(history_turns, max_turns=8)
        prompt = build_general_chat_prompt(
            question=question,
            conversation_history_text=history_text,
            answer_style=answer_style,
            follow_up_action=follow_up_action,
        )
        answer_text = self.provider.generate(
            prompt,
            system_instruction=GENERAL_ASSISTANT_SYSTEM_PROMPT,
        )
        if not answer_text:
            answer_text = "I'm ready to help—could you clarify or rephrase your question?"
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return QueryResult(
            answer=answer_text,
            sources=[],
            retrieved_chunks=[],
            sources_summary="General AI Knowledge (no uploaded documents used)",
            answer_style=answer_style,
            condensed_query=None,
            insufficient_context=False,
            latency_ms=elapsed_ms,
        )

    def _check_duplicate_request(
        self,
        user_id: str,
        conversation_id: str | None,
        request_id: str,
    ) -> tuple[ConversationRecord, QueryResult, int] | None:
        if not request_id:
            return None
        with self.db.transaction() as conn:
            u_row = conn.execute(
                "SELECT * FROM messages WHERE user_id = ? AND request_id = ? AND role = 'user' LIMIT 1",
                (user_id, request_id[:64]),
            ).fetchone()
            if u_row is None:
                return None
            conv = self.get_conversation(user_id, u_row["conversation_id"])
            a_row = conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ? AND user_id = ? AND role = 'assistant' AND created_at >= ?
                ORDER BY created_at ASC, rowid ASC LIMIT 1
                """,
                (conv.id, user_id, u_row["created_at"]),
            ).fetchone()
        if a_row is None:
            return None
        amsg = _row_to_message(a_row)
        sources = [
            SourceCitation(
                filename=s.get("filename", "Unknown"),
                page=s.get("page"),
                score=s.get("score"),
                file_type=s.get("file_type"),
                document_id=s.get("document_id"),
                course_name=s.get("course_name"),
                section=s.get("section"),
            )
            for s in amsg.sources
        ]
        chunks = [
            RetrievedChunk(
                rank=c.get("rank", 1),
                filename=c.get("filename", "Unknown"),
                page=c.get("page"),
                score=c.get("score"),
                text=c.get("text", ""),
                file_type=c.get("file_type"),
                document_id=c.get("document_id"),
                course_name=c.get("course_name"),
                section=c.get("section"),
            )
            for c in amsg.retrieved_chunks
        ]
        res = QueryResult(
            answer=amsg.content,
            sources=sources,
            retrieved_chunks=chunks,
            sources_summary=amsg.metadata.get("sources_summary", ""),
            answer_style=amsg.answer_style or DEFAULT_ANSWER_STYLE,
            condensed_query=amsg.metadata.get("condensed_query"),
            insufficient_context=bool(amsg.metadata.get("insufficient_context")),
            cache_hit=True,
        )
        return conv, res, int(amsg.metadata.get("top_k") or self.config.similarity_top_k)

    def _record_agent_executions(
        self,
        user_id: str,
        conversation_id: str,
        user_message_id: str,
        assistant_message_id: str,
        user_message: str,
        agent_response: str,
        tool_calls: list[dict[str, Any]],
        cancelled: bool = False,
    ) -> None:
        """Persist sanitized per-tool agent execution records scoped to user_id and conversation_id."""
        safe_user_msg = redact_api_key(user_message or "", self.config.api_key)[:1000]
        safe_agent_resp = redact_api_key(agent_response or "", self.config.api_key)[:2000]
        now = utc_now_iso()

        entries = list(tool_calls or [])
        if not entries:
            entries = [
                {
                    "tool_name": "direct_response",
                    "arguments": {},
                    "status": "cancelled" if cancelled else "ok",
                    "output_preview": safe_agent_resp[:260],
                    "duration_ms": 0.0,
                }
            ]

        with self.db.transaction() as conn:
            for tc in entries:
                safe_args = redact_api_key(json.dumps(tc.get("arguments") or {}), self.config.api_key)[:1000]
                safe_prev = redact_api_key(str(tc.get("output_preview") or ""), self.config.api_key)[:400]
                conn.execute(
                    """
                    INSERT INTO agent_executions (
                        id, conversation_id, user_id, user_message_id, assistant_message_id,
                        user_message, agent_response, tool_name, tool_arguments_json,
                        tool_status, output_preview, duration_ms, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        conversation_id,
                        user_id,
                        user_message_id,
                        assistant_message_id,
                        safe_user_msg,
                        safe_agent_resp,
                        str(tc.get("tool_name") or "unknown")[:80],
                        safe_args,
                        str(tc.get("status") or ("cancelled" if cancelled else "ok"))[:40],
                        safe_prev,
                        float(tc.get("duration_ms") or 0.0),
                        now,
                    ),
                )

    def list_agent_executions(
        self,
        user_id: str,
        conversation_id: str | None = None,
        limit: int = 100,
    ) -> list[AgentExecutionRecord]:
        """Return persisted agent execution records strictly scoped to the authenticated user."""
        if conversation_id is not None:
            self.get_conversation(user_id, conversation_id)
        safe_limit = max(1, min(int(limit), 500))
        with self.db.transaction() as conn:
            if conversation_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM agent_executions
                    WHERE user_id = ? AND conversation_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    LIMIT ?
                    """,
                    (user_id, conversation_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM agent_executions
                    WHERE user_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (user_id, safe_limit),
                ).fetchall()
        return [
            AgentExecutionRecord(
                id=r["id"],
                conversation_id=r["conversation_id"],
                user_id=r["user_id"],
                user_message_id=r["user_message_id"] or "",
                assistant_message_id=r["assistant_message_id"] or "",
                user_message=r["user_message"],
                agent_response=r["agent_response"] or "",
                tool_name=r["tool_name"],
                tool_arguments=json.loads(r["tool_arguments_json"] or "{}"),
                tool_status=r["tool_status"],
                output_preview=r["output_preview"] or "",
                duration_ms=float(r["duration_ms"] or 0.0),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def execute_pending_agent_action(
        self,
        user_id: str,
        conversation_id: str,
        message_id: str,
        action_id: str,
        confirm: bool,
    ) -> MessageRecord:
        """Confirm or cancel a sensitive agent action (e.g. study plan deletion) with user ownership enforcement."""
        self.get_conversation(user_id, conversation_id)
        msg = self.get_message(user_id, message_id)
        if msg.conversation_id != conversation_id or msg.role != "assistant":
            raise AuthorizationError("Message not found in this conversation.")

        meta = dict(msg.metadata or {})
        pending_list = [dict(p) for p in (meta.get("pending_confirmations") or [])]
        target = next((p for p in pending_list if p.get("action_id") == action_id), None)
        if target is None:
            raise ValidationError("Confirmation request not found.")
        if target.get("status") != "pending":
            raise ValidationError("This action has already been resolved.")

        tool_name = str(target.get("tool_name") or "")
        args = dict(target.get("arguments") or {})
        t0 = time.perf_counter()

        if not confirm:
            target["status"] = "cancelled"
            outcome_text = f"Action cancelled by user: {target.get('summary', tool_name)}."
            exec_status = "cancelled"
        else:
            from agent.tools import AgentToolContext, StudyToolkit

            ctx = AgentToolContext(
                user_id=user_id,
                materials=self.materials,
                config=self.config,
                qa_service=self,
                allow_sensitive_execution=True,
            )
            toolkit = StudyToolkit(ctx)
            if tool_name == "delete_study_plan":
                outcome_text = toolkit.delete_study_plan(plan_id=str(args.get("plan_id") or ""), confirmed=True)
            else:
                raise ValidationError(f"Unsupported sensitive action '{tool_name}'.")
            target["status"] = "confirmed"
            exec_status = "ok"

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        for idx, item in enumerate(pending_list):
            if item.get("action_id") == action_id:
                pending_list[idx] = target
        meta["pending_confirmations"] = pending_list

        updated_content = f"{msg.content}\n\n---\n{outcome_text}"
        updated_msg = self._update_message_record(
            user_id=user_id,
            message_id=msg.id,
            content=updated_content,
            status=msg.status,
            answer_style=msg.answer_style,
            mode=msg.mode,
            sources=msg.sources,
            retrieved_chunks=msg.retrieved_chunks,
            metadata=meta,
        )
        self._record_agent_executions(
            user_id=user_id,
            conversation_id=conversation_id,
            user_message_id="",
            assistant_message_id=msg.id,
            user_message=f"[Confirmation: {tool_name}]",
            agent_response=outcome_text,
            tool_calls=[
                {
                    "tool_name": tool_name,
                    "arguments": args,
                    "status": exec_status,
                    "output_preview": outcome_text[:260],
                    "duration_ms": duration_ms,
                }
            ],
            cancelled=(not confirm),
        )
        return updated_msg

    def ask_question(
        self,
        user_id: str,
        question: str,
        conversation_id: str | None = None,
        options: QueryOptions | None = None,
        on_retrieved: Callable[[list[RetrievedChunk]], None] | None = None,
        mode: str = "auto",
        attachments: list[dict[str, Any]] | None = None,
        request_id: str = "",
        on_tool_status: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[ConversationRecord, QueryResult, int]:
        """Run AI Agent, conversational AI, or document-grounded RAG, persist messages, and handle duplicate requests."""
        cleaned = (question or "").strip()
        if not cleaned:
            raise ValidationError("Please enter a non-empty question.")

        dup = self._check_duplicate_request(user_id, conversation_id, request_id)
        if dup is not None:
            return dup

        opts = options or QueryOptions()
        effective_doc_ids = list(opts.document_ids or [])
        if attachments:
            for att in attachments:
                did = att.get("document_id")
                if did and did not in effective_doc_ids:
                    effective_doc_ids.append(did)

        if conversation_id is None:
            conversation = self.create_conversation(
                user_id,
                title=_derive_deterministic_title(cleaned),
                course_id=opts.course_id,
                default_mode=mode if mode in VALID_ASSISTANT_MODES else "auto",
            )
            history_turns: list[dict[str, str]] = []
        else:
            conversation = self.get_conversation(user_id, conversation_id)
            prior_msgs = self.get_messages(user_id, conversation.id)
            if not prior_msgs:
                self._maybe_auto_title(user_id, conversation, cleaned)
            history_turns = _build_bounded_history(prior_msgs)
            if not effective_doc_ids and not opts.course_id and conversation.attached_document_ids and mode != "general":
                effective_doc_ids = list(conversation.attached_document_ids)

        strategy, indexed_docs = self._resolve_execution_strategy(
            user_id=user_id,
            requested_mode=mode,
            course_id=opts.course_id,
            document_ids=effective_doc_ids or None,
        )

        effective_opts = QueryOptions(
            top_k=opts.top_k,
            answer_style=opts.answer_style or DEFAULT_ANSWER_STYLE,
            user_id=user_id,
            course_id=opts.course_id,
            document_ids=effective_doc_ids or None,
            compare_documents=opts.compare_documents,
            conversation_history=opts.conversation_history if opts.conversation_history is not None else history_turns,
            follow_up_action=opts.follow_up_action,
            max_context_chars=self.config.max_context_chars,
        )

        user_msg = self.append_message(
            user_id=user_id,
            conversation_id=conversation.id,
            role="user",
            content=cleaned,
            answer_style=effective_opts.answer_style,
            mode=strategy,
            attachments=attachments,
            request_id=request_id,
        )

        return self._synthesize_for_existing_turn(
            user_id=user_id,
            conversation=conversation,
            question=cleaned,
            strategy=strategy,
            indexed_docs=indexed_docs,
            effective_opts=effective_opts,
            on_retrieved=on_retrieved,
            requested_mode=mode,
            on_tool_status=on_tool_status,
            stop_event=stop_event,
            user_message_id=user_msg.id,
        )

    def _run_agent_turn(
        self,
        user_id: str,
        conversation: ConversationRecord,
        question: str,
        strategy: str,
        indexed_docs: list[DocumentRecord],
        effective_opts: QueryOptions,
        on_retrieved: Callable[[list[RetrievedChunk]], None] | None = None,
        on_tool_status: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[QueryResult, dict[str, Any], int]:
        """Execute one turn through the LlamaIndex StudyAgentService and build QueryResult + metadata."""
        used_top_k = effective_opts.top_k or self.config.similarity_top_k
        strict_mode = strategy == "study_materials"
        agent_res = self.agent.run(
            user_id=user_id,
            message=question,
            conversation_id=conversation.id,
            conversation_history=effective_opts.conversation_history,
            course_id=effective_opts.course_id,
            document_ids=effective_opts.document_ids,
            top_k=used_top_k,
            answer_style=effective_opts.answer_style,
            follow_up_action=effective_opts.follow_up_action,
            strict_study_mode=strict_mode,
            has_indexed_docs=bool(indexed_docs),
            on_status=on_tool_status,
            stop_event=stop_event,
        )
        if on_retrieved is not None and agent_res.retrieved_chunks:
            on_retrieved(agent_res.retrieved_chunks)

        result = QueryResult(
            answer=agent_res.answer,
            sources=agent_res.sources,
            retrieved_chunks=agent_res.retrieved_chunks,
            sources_summary=agent_res.sources_summary,
            answer_style=effective_opts.answer_style,
            insufficient_context=agent_res.insufficient_context,
            latency_ms=agent_res.latency_ms,
            tokens_estimated=agent_res.tokens_estimated,
            tool_calls=agent_res.tool_calls,
            reasoning_summary=agent_res.reasoning_summary,
        )
        effective_mode = "study_materials" if (agent_res.used_documents or strict_mode) else "agent"
        meta_dict = {
            "model": self.config.llm_model,
            "provider": self.provider.provider_name,
            "agent_used": True,
            "agent_type": agent_res.agent_type,
            "tool_calls": agent_res.tool_calls,
            "reasoning_summary": agent_res.reasoning_summary,
            "used_documents": agent_res.used_documents,
            "mode": effective_mode,
            "top_k": used_top_k,
            "document_count": len(indexed_docs),
            "sources_summary": agent_res.sources_summary,
            "answer_style": effective_opts.answer_style,
            "insufficient_context": agent_res.insufficient_context,
            "cancelled": agent_res.cancelled,
            "pending_confirmations": agent_res.pending_confirmations,
        }
        return result, meta_dict, used_top_k

    def _synthesize_for_existing_turn(
        self,
        user_id: str,
        conversation: ConversationRecord,
        question: str,
        strategy: str,
        indexed_docs: list[DocumentRecord],
        effective_opts: QueryOptions,
        on_retrieved: Callable[[list[RetrievedChunk]], None] | None = None,
        replace_assistant_msg_id: str | None = None,
        requested_mode: str = "auto",
        on_tool_status: Callable[[str], None] | None = None,
        stop_event: threading.Event | None = None,
        user_message_id: str = "",
    ) -> tuple[ConversationRecord, QueryResult, int]:
        used_top_k = effective_opts.top_k or self.config.similarity_top_k

        if self._should_use_agent(requested_mode, strategy):
            try:
                if self.auth is not None:
                    self.auth.consume_ai_quota(user_id)
                result, meta_dict, used_top_k = self._run_agent_turn(
                    user_id=user_id,
                    conversation=conversation,
                    question=question,
                    strategy=strategy,
                    indexed_docs=indexed_docs,
                    effective_opts=effective_opts,
                    on_retrieved=on_retrieved,
                    on_tool_status=on_tool_status,
                    stop_event=stop_event,
                )
                if self.auth is not None:
                    self.auth.record_system_event(
                        user_id,
                        "agent_query",
                        "stopped" if meta_dict.get("cancelled") else "ok",
                        f"AI Agent {'stopped' if meta_dict.get('cancelled') else 'completed'} ({len(result.tool_calls)} tool call(s))",
                    )
            except StudyCompanionError as exc:
                if self.auth is not None:
                    self.auth.record_system_event(user_id, "agent_query", "error", str(exc))
                self._record_failed_assistant_turn(user_id, conversation.id, str(exc), strategy, replace_assistant_msg_id)
                raise
            except Exception as exc:
                friendly = format_friendly_api_error(exc, self.config.api_key)
                if self.auth is not None:
                    self.auth.record_system_event(user_id, "agent_query", "error", friendly)
                self._record_failed_assistant_turn(user_id, conversation.id, friendly, strategy, replace_assistant_msg_id)
                raise StudyCompanionError(friendly) from exc

            eff_mode = meta_dict["mode"]
            msg_status = "stopped" if meta_dict.get("cancelled") else "completed"
            if replace_assistant_msg_id:
                assistant_msg = self._update_message_record(
                    user_id=user_id,
                    message_id=replace_assistant_msg_id,
                    content=result.answer,
                    status=msg_status,
                    answer_style=result.answer_style,
                    mode=eff_mode,
                    sources=self._sources_to_dicts(result.sources),
                    retrieved_chunks=self._chunks_to_dicts(result.retrieved_chunks),
                    metadata=meta_dict,
                )
            else:
                assistant_msg = self.append_message(
                    user_id=user_id,
                    conversation_id=conversation.id,
                    role="assistant",
                    content=result.answer,
                    answer_style=result.answer_style,
                    mode=eff_mode,
                    status=msg_status,
                    sources=self._sources_to_dicts(result.sources),
                    retrieved_chunks=self._chunks_to_dicts(result.retrieved_chunks),
                    metadata=meta_dict,
                )
            self._record_agent_executions(
                user_id=user_id,
                conversation_id=conversation.id,
                user_message_id=user_message_id,
                assistant_message_id=assistant_msg.id,
                user_message=question,
                agent_response=result.answer,
                tool_calls=result.tool_calls,
                cancelled=bool(meta_dict.get("cancelled")),
            )
            return self.get_conversation(user_id, conversation.id), result, used_top_k

        if strategy == "general":
            try:
                if self.auth is not None:
                    self.auth.consume_ai_quota(user_id)
                result = self._run_general_ai(
                    question=question,
                    history_turns=effective_opts.conversation_history or [],
                    answer_style=effective_opts.answer_style,
                    follow_up_action=effective_opts.follow_up_action,
                )
                if self.auth is not None:
                    self.auth.record_system_event(user_id, "general_chat", "ok", "General AI response generated")
            except StudyCompanionError as exc:
                self._record_failed_assistant_turn(user_id, conversation.id, str(exc), strategy, replace_assistant_msg_id)
                raise
            except Exception as exc:
                friendly = format_friendly_api_error(exc, self.config.api_key)
                self._record_failed_assistant_turn(user_id, conversation.id, friendly, strategy, replace_assistant_msg_id)
                raise StudyCompanionError(friendly) from exc

            meta_dict = {
                "model": self.config.llm_model,
                "provider": self.provider.provider_name,
                "used_documents": False,
                "mode": "general",
                "sources_summary": result.sources_summary,
                "answer_style": result.answer_style,
            }
            if replace_assistant_msg_id:
                self._update_message_record(
                    user_id=user_id,
                    message_id=replace_assistant_msg_id,
                    content=result.answer,
                    status="completed",
                    answer_style=result.answer_style,
                    mode="general",
                    metadata=meta_dict,
                )
            else:
                self.append_message(
                    user_id=user_id,
                    conversation_id=conversation.id,
                    role="assistant",
                    content=result.answer,
                    answer_style=result.answer_style,
                    mode="general",
                    metadata=meta_dict,
                )
            return self.get_conversation(user_id, conversation.id), result, used_top_k

        # Document-grounded RAG path
        index = load_existing_vector_index(
            self.materials.user_chroma_dir(user_id),
            self.materials.user_collection_name(user_id),
        )
        if index is None:
            raise StudyCompanionError(
                "Your vector index is currently empty. Upload or reprocess a document first."
            )

        cache_key = None
        can_cache = (
            self.config.enable_response_cache
            and on_retrieved is None
            and not effective_opts.conversation_history
            and not replace_assistant_msg_id
        )
        if can_cache:
            cache_key = build_cache_key(
                user_id,
                get_user_data_version(user_id),
                question.lower(),
                used_top_k,
                effective_opts.answer_style,
                effective_opts.course_id,
                sorted(effective_opts.document_ids or []),
                effective_opts.compare_documents,
                effective_opts.follow_up_action,
            )
            cached_entry = self._response_cache.get(cache_key)
            if cached_entry is not None:
                cached_res, used_top_k = cached_entry
                record_token_usage(cache_hit=True)
                result = QueryResult(
                    answer=cached_res.answer,
                    sources=cached_res.sources,
                    retrieved_chunks=cached_res.retrieved_chunks,
                    sources_summary=cached_res.sources_summary,
                    answer_style=cached_res.answer_style,
                    condensed_query=cached_res.condensed_query,
                    insufficient_context=cached_res.insufficient_context,
                    latency_ms=0.2,
                    tokens_estimated=0,
                    cache_hit=True,
                )
                meta_dict = {
                    "model": self.config.llm_model,
                    "provider": self.provider.provider_name,
                    "used_documents": bool(result.sources),
                    "mode": "study_materials",
                    "top_k": used_top_k,
                    "document_count": len(indexed_docs),
                    "sources_summary": result.sources_summary,
                    "answer_style": result.answer_style,
                    "condensed_query": result.condensed_query,
                    "insufficient_context": result.insufficient_context,
                    "cache_hit": True,
                }
                self.append_message(
                    user_id=user_id,
                    conversation_id=conversation.id,
                    role="assistant",
                    content=result.answer,
                    answer_style=result.answer_style,
                    mode="study_materials",
                    sources=self._sources_to_dicts(result.sources),
                    retrieved_chunks=self._chunks_to_dicts(result.retrieved_chunks),
                    metadata=meta_dict,
                )
                return self.get_conversation(user_id, conversation.id), result, used_top_k

        try:
            if self.auth is not None:
                self.auth.consume_ai_quota(user_id)
            result, used_top_k = query_index_with_options(
                index=index,
                question=question,
                options=effective_opts,
                default_top_k=self.config.similarity_top_k,
                on_retrieved=on_retrieved,
                rewrite_llm=get_fast_llm(self.config),
            )
            if can_cache and cache_key is not None:
                self._response_cache.set(cache_key, (result, used_top_k))
            if self.auth is not None:
                self.auth.record_system_event(user_id, "rag_query", "ok", "Grounded query completed")
        except StudyCompanionError as exc:
            if self.auth is not None:
                self.auth.record_system_event(user_id, "rag_query", "error", str(exc))
            self._record_failed_assistant_turn(user_id, conversation.id, str(exc), strategy, replace_assistant_msg_id)
            raise
        except Exception as exc:
            friendly = format_friendly_api_error(exc, self.config.api_key)
            if self.auth is not None:
                self.auth.record_system_event(user_id, "rag_query", "error", friendly)
            self._record_failed_assistant_turn(user_id, conversation.id, friendly, strategy, replace_assistant_msg_id)
            raise StudyCompanionError(friendly) from exc

        meta_dict = {
            "model": self.config.llm_model,
            "provider": self.provider.provider_name,
            "used_documents": bool(result.sources),
            "mode": "study_materials",
            "top_k": used_top_k,
            "document_count": len(indexed_docs),
            "sources_summary": result.sources_summary,
            "answer_style": result.answer_style,
            "condensed_query": result.condensed_query,
            "insufficient_context": result.insufficient_context,
        }
        if replace_assistant_msg_id:
            self._update_message_record(
                user_id=user_id,
                message_id=replace_assistant_msg_id,
                content=result.answer,
                status="completed",
                answer_style=result.answer_style,
                mode="study_materials",
                sources=self._sources_to_dicts(result.sources),
                retrieved_chunks=self._chunks_to_dicts(result.retrieved_chunks),
                metadata=meta_dict,
            )
        else:
            self.append_message(
                user_id=user_id,
                conversation_id=conversation.id,
                role="assistant",
                content=result.answer,
                answer_style=result.answer_style,
                mode="study_materials",
                sources=self._sources_to_dicts(result.sources),
                retrieved_chunks=self._chunks_to_dicts(result.retrieved_chunks),
                metadata=meta_dict,
            )
        return self.get_conversation(user_id, conversation.id), result, used_top_k

    def _record_failed_assistant_turn(
        self,
        user_id: str,
        conversation_id: str,
        error_msg: str,
        mode: str,
        replace_assistant_msg_id: str | None = None,
    ) -> None:
        text = f"⚠️ Unable to answer right now: {error_msg}"
        if replace_assistant_msg_id:
            self._update_message_record(
                user_id=user_id,
                message_id=replace_assistant_msg_id,
                content=text,
                status="failed",
                mode=mode,
                error_message=error_msg,
            )
        else:
            self.append_message(
                user_id=user_id,
                conversation_id=conversation_id,
                role="assistant",
                content=text,
                mode=mode,
                status="failed",
                error_message=error_msg,
            )

    def ask_question_stream(
        self,
        user_id: str,
        question: str,
        conversation_id: str | None = None,
        options: QueryOptions | None = None,
        mode: str = "auto",
        attachments: list[dict[str, Any]] | None = None,
        request_id: str = "",
        stop_event: threading.Event | None = None,
        on_tool_status: Callable[[str], None] | None = None,
    ):
        """Stream real provider tokens or AI Agent results with cooperative stop-generation and status persistence."""
        cleaned = (question or "").strip()
        if not cleaned:
            raise ValidationError("Please enter a non-empty question.")

        opts = options or QueryOptions()
        effective_doc_ids = list(opts.document_ids or [])
        if attachments:
            for att in attachments:
                did = att.get("document_id")
                if did and did not in effective_doc_ids:
                    effective_doc_ids.append(did)

        if conversation_id is None:
            conversation = self.create_conversation(
                user_id,
                title=_derive_deterministic_title(cleaned),
                course_id=opts.course_id,
                default_mode=mode if mode in VALID_ASSISTANT_MODES else "auto",
            )
            history_turns: list[dict[str, str]] = []
        else:
            conversation = self.get_conversation(user_id, conversation_id)
            prior_msgs = self.get_messages(user_id, conversation.id)
            if not prior_msgs:
                self._maybe_auto_title(user_id, conversation, cleaned)
            history_turns = _build_bounded_history(prior_msgs)
            if not effective_doc_ids and not opts.course_id and conversation.attached_document_ids and mode != "general":
                effective_doc_ids = list(conversation.attached_document_ids)

        strategy, indexed_docs = self._resolve_execution_strategy(
            user_id=user_id,
            requested_mode=mode,
            course_id=opts.course_id,
            document_ids=effective_doc_ids or None,
        )
        effective_opts = QueryOptions(
            top_k=opts.top_k,
            answer_style=opts.answer_style or DEFAULT_ANSWER_STYLE,
            user_id=user_id,
            course_id=opts.course_id,
            document_ids=effective_doc_ids or None,
            compare_documents=opts.compare_documents,
            conversation_history=opts.conversation_history if opts.conversation_history is not None else history_turns,
            follow_up_action=opts.follow_up_action,
            max_context_chars=self.config.max_context_chars,
        )
        if self.auth is not None:
            self.auth.consume_ai_quota(user_id)

        user_msg = self.append_message(
            user_id=user_id,
            conversation_id=conversation.id,
            role="user",
            content=cleaned,
            answer_style=effective_opts.answer_style,
            mode=strategy,
            attachments=attachments,
            request_id=request_id,
        )
        placeholder = self.append_message(
            user_id=user_id,
            conversation_id=conversation.id,
            role="assistant",
            content="",
            answer_style=effective_opts.answer_style,
            mode=strategy,
            status="generating",
        )

        cancel_ev = stop_event or self._register_stop_event(conversation.id)
        used_k = effective_opts.top_k or self.config.similarity_top_k
        agent_meta_extra: dict[str, Any] = {}
        eff_mode = strategy
        agent_used_turn = False
        agent_tool_calls_turn: list[dict[str, Any]] = []
        agent_cancelled_turn = False

        if self._should_use_agent(mode, strategy):
            agent_used_turn = True
            try:
                agent_result, agent_meta, used_k = self._run_agent_turn(
                    user_id=user_id,
                    conversation=conversation,
                    question=cleaned,
                    strategy=strategy,
                    indexed_docs=indexed_docs,
                    effective_opts=effective_opts,
                    on_tool_status=on_tool_status,
                    stop_event=cancel_ev,
                )
                agent_cancelled_turn = bool(agent_meta.get("cancelled"))
                agent_tool_calls_turn = list(agent_result.tool_calls or [])
                if agent_cancelled_turn:
                    cancel_ev.set()
                if self.auth is not None:
                    self.auth.record_system_event(
                        user_id,
                        "agent_query",
                        "stopped" if agent_cancelled_turn else "ok",
                        f"AI Agent {'stopped' if agent_cancelled_turn else 'completed'} ({len(agent_result.tool_calls)} tool call(s))",
                    )
            except Exception as exc:
                friendly = (
                    str(exc)
                    if isinstance(exc, StudyCompanionError)
                    else format_friendly_api_error(exc, self.config.api_key)
                )
                if self.auth is not None:
                    self.auth.record_system_event(user_id, "agent_query", "error", friendly)
                self._clear_stop_event(conversation.id, cancel_ev)
                self._update_message_record(
                    user_id,
                    placeholder.id,
                    f"⚠️ Unable to answer right now: {friendly}",
                    status="failed",
                    mode=strategy,
                    error_message=friendly,
                )
                raise StudyCompanionError(friendly) from exc

            sources = agent_result.sources
            chunks = agent_result.retrieved_chunks
            summary = agent_result.sources_summary
            condensed = None
            eff_mode = agent_meta["mode"]
            agent_meta_extra = {
                "agent_used": True,
                "agent_type": agent_meta.get("agent_type", "FunctionAgent"),
                "tool_calls": agent_result.tool_calls,
                "reasoning_summary": agent_result.reasoning_summary,
                "cancelled": agent_cancelled_turn,
                "pending_confirmations": agent_meta.get("pending_confirmations") or [],
            }

            def _agent_stream_iter() -> Iterator[str]:
                if agent_cancelled_turn:
                    yield agent_result.answer
                    return
                for chunk in agent_result.answer.splitlines(keepends=True) or [agent_result.answer]:
                    if cancel_ev.is_set():
                        break
                    yield chunk

            token_iter = _agent_stream_iter()
        elif strategy == "general":
            history_text = format_history_text(effective_opts.conversation_history, max_turns=8)
            prompt = build_general_chat_prompt(
                question=cleaned,
                conversation_history_text=history_text,
                answer_style=effective_opts.answer_style,
                follow_up_action=effective_opts.follow_up_action,
            )
            token_iter = self.provider.stream(
                prompt,
                system_instruction=GENERAL_ASSISTANT_SYSTEM_PROMPT,
                stop_event=cancel_ev,
            )
            sources: list[SourceCitation] = []
            chunks: list[RetrievedChunk] = []
            summary = "General AI Knowledge (no uploaded documents used)"
            condensed = None
        else:
            index = load_existing_vector_index(
                self.materials.user_chroma_dir(user_id),
                self.materials.user_collection_name(user_id),
            )
            if index is None:
                self._update_message_record(
                    user_id,
                    placeholder.id,
                    "⚠️ Your vector index is currently empty.",
                    status="failed",
                    mode=strategy,
                    error_message="Empty vector index",
                )
                raise StudyCompanionError("Your vector index is currently empty.")

            raw_iter, sources, chunks, summary, condensed, used_k = stream_question_answer(
                index=index,
                question=cleaned,
                options=effective_opts,
                default_top_k=self.config.similarity_top_k,
                rewrite_llm=get_fast_llm(self.config),
            )

            def _cancellable_rag_iter() -> Iterator[str]:
                for tok in raw_iter:
                    if cancel_ev.is_set():
                        break
                    yield tok

            token_iter = _cancellable_rag_iter()

        def _wrapped_stream() -> Iterator[str]:
            collected: list[str] = []
            failed_msg = ""
            try:
                for tok in token_iter:
                    if cancel_ev.is_set():
                        break
                    collected.append(tok)
                    yield tok
            except Exception as exc:
                failed_msg = (
                    str(exc)
                    if isinstance(exc, StudyCompanionError)
                    else format_friendly_api_error(exc, self.config.api_key)
                )
                raise StudyCompanionError(failed_msg) from exc
            finally:
                self._clear_stop_event(conversation.id, cancel_ev)
                was_stopped = cancel_ev.is_set()
                raw_text = "".join(collected).strip()
                if failed_msg:
                    status = "failed"
                    final_text = raw_text or f"⚠️ Unable to answer right now: {failed_msg}"
                elif was_stopped:
                    status = "stopped"
                    final_text = raw_text + ("\n\n_[Generation stopped]_" if raw_text else "_[Generation stopped before output]_")
                else:
                    status = "completed"
                    final_text = raw_text or (
                        NOT_FOUND_MESSAGE if strategy == "study_materials" else "No response generated."
                    )

                meta_dict = {
                    "model": self.config.llm_model,
                    "provider": self.provider.provider_name,
                    "used_documents": bool(sources),
                    "mode": eff_mode,
                    "top_k": used_k,
                    "document_count": len(indexed_docs),
                    "sources_summary": summary,
                    "answer_style": effective_opts.answer_style,
                    "condensed_query": condensed,
                    "insufficient_context": (eff_mode == "study_materials" and is_insufficient_answer(final_text)),
                    **agent_meta_extra,
                }
                self._update_message_record(
                    user_id=user_id,
                    message_id=placeholder.id,
                    content=final_text,
                    status=status,
                    answer_style=effective_opts.answer_style,
                    mode=eff_mode,
                    sources=self._sources_to_dicts(sources),
                    retrieved_chunks=self._chunks_to_dicts(chunks),
                    metadata=meta_dict,
                    error_message=failed_msg,
                )
                if agent_used_turn:
                    self._record_agent_executions(
                        user_id=user_id,
                        conversation_id=conversation.id,
                        user_message_id=user_msg.id,
                        assistant_message_id=placeholder.id,
                        user_message=cleaned,
                        agent_response=final_text,
                        tool_calls=agent_tool_calls_turn,
                        cancelled=(was_stopped or agent_cancelled_turn),
                    )

        return conversation, _wrapped_stream(), sources, chunks, summary, used_k

    # --- Message Controls: Regenerate, Edit & Resend, Retry Failed (Section 3 & 8) ---

    def regenerate_response(
        self,
        user_id: str,
        conversation_id: str,
        assistant_message_id: str,
        options: QueryOptions | None = None,
        mode: str | None = None,
    ) -> tuple[ConversationRecord, QueryResult, int]:
        """Regenerate an existing assistant response using its preceding user prompt and prior context."""
        conv = self.get_conversation(user_id, conversation_id)
        msgs = self.get_messages(user_id, conv.id)
        target_idx = next((i for i, m in enumerate(msgs) if m.id == assistant_message_id), None)
        if target_idx is None or msgs[target_idx].role != "assistant":
            raise ValidationError("Target assistant message not found.")

        preceding_user = next(
            (msgs[j] for j in range(target_idx - 1, -1, -1) if msgs[j].role == "user"),
            None,
        )
        if preceding_user is None:
            raise ValidationError("No preceding user prompt found to regenerate.")

        prior_history = _build_bounded_history(msgs[: target_idx - 1])
        opts = options or QueryOptions()
        eff_mode = mode or preceding_user.mode or conv.default_mode or "auto"
        eff_doc_ids = list(opts.document_ids or [])
        for att in preceding_user.attachments:
            did = att.get("document_id")
            if did and did not in eff_doc_ids:
                eff_doc_ids.append(did)
        if not eff_doc_ids and not opts.course_id and conv.attached_document_ids and eff_mode != "general":
            eff_doc_ids = list(conv.attached_document_ids)

        strategy, indexed_docs = self._resolve_execution_strategy(
            user_id=user_id,
            requested_mode=eff_mode,
            course_id=opts.course_id,
            document_ids=eff_doc_ids or None,
        )
        effective_opts = QueryOptions(
            top_k=opts.top_k,
            answer_style=opts.answer_style or preceding_user.answer_style or DEFAULT_ANSWER_STYLE,
            user_id=user_id,
            course_id=opts.course_id,
            document_ids=eff_doc_ids or None,
            compare_documents=opts.compare_documents,
            conversation_history=prior_history,
            follow_up_action=opts.follow_up_action,
            max_context_chars=self.config.max_context_chars,
        )
        return self._synthesize_for_existing_turn(
            user_id=user_id,
            conversation=conv,
            question=preceding_user.content,
            strategy=strategy,
            indexed_docs=indexed_docs,
            effective_opts=effective_opts,
            replace_assistant_msg_id=assistant_message_id,
            requested_mode=eff_mode,
        )

    def retry_failed_message(
        self,
        user_id: str,
        conversation_id: str,
        assistant_message_id: str,
        options: QueryOptions | None = None,
    ) -> tuple[ConversationRecord, QueryResult, int]:
        """Retry a failed or stopped assistant response."""
        msg = self.get_message(user_id, assistant_message_id)
        if msg.conversation_id != conversation_id or msg.role != "assistant":
            raise AuthorizationError("Message does not belong to this conversation.")
        return self.regenerate_response(
            user_id=user_id,
            conversation_id=conversation_id,
            assistant_message_id=assistant_message_id,
            options=options,
            mode=msg.mode,
        )

    def edit_and_resend_message(
        self,
        user_id: str,
        conversation_id: str,
        user_message_id: str,
        new_content: str,
        options: QueryOptions | None = None,
        mode: str | None = None,
    ) -> tuple[ConversationRecord, QueryResult, int]:
        """Edit an earlier user prompt, prune downstream turns, and generate a fresh assistant response."""
        cleaned = (new_content or "").strip()
        if not cleaned:
            raise ValidationError("Edited message cannot be empty.")

        conv = self.get_conversation(user_id, conversation_id)
        msgs = self.get_messages(user_id, conv.id)
        target_idx = next((i for i, m in enumerate(msgs) if m.id == user_message_id), None)
        if target_idx is None or msgs[target_idx].role != "user":
            raise ValidationError("Target user message not found.")

        target_msg = msgs[target_idx]
        downstream_ids = [m.id for m in msgs[target_idx + 1 :]]
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE messages SET content = ?, edited_at = ? WHERE id = ? AND user_id = ?",
                (cleaned, now, user_message_id, user_id),
            )
            for did in downstream_ids:
                conn.execute("DELETE FROM messages WHERE id = ? AND user_id = ?", (did, user_id))
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ? AND user_id = ?",
                (now, conv.id, user_id),
            )

        self.agent.clear_session_memory(user_id, conv.id)
        prior_history = _build_bounded_history(msgs[:target_idx])
        opts = options or QueryOptions()
        eff_mode = mode or target_msg.mode or conv.default_mode or "auto"
        eff_doc_ids = list(opts.document_ids or [])
        for att in target_msg.attachments:
            did = att.get("document_id")
            if did and did not in eff_doc_ids:
                eff_doc_ids.append(did)
        if not eff_doc_ids and not opts.course_id and conv.attached_document_ids and eff_mode != "general":
            eff_doc_ids = list(conv.attached_document_ids)

        strategy, indexed_docs = self._resolve_execution_strategy(
            user_id=user_id,
            requested_mode=eff_mode,
            course_id=opts.course_id,
            document_ids=eff_doc_ids or None,
        )
        effective_opts = QueryOptions(
            top_k=opts.top_k,
            answer_style=opts.answer_style or target_msg.answer_style or DEFAULT_ANSWER_STYLE,
            user_id=user_id,
            course_id=opts.course_id,
            document_ids=eff_doc_ids or None,
            compare_documents=opts.compare_documents,
            conversation_history=prior_history,
            follow_up_action=opts.follow_up_action,
            max_context_chars=self.config.max_context_chars,
        )
        return self._synthesize_for_existing_turn(
            user_id=user_id,
            conversation=conv,
            question=cleaned,
            strategy=strategy,
            indexed_docs=indexed_docs,
            effective_opts=effective_opts,
            requested_mode=eff_mode,
        )

    # --- Chat-Integrated Assistant Tools (Section 7) ---

    def run_chat_tool(
        self,
        user_id: str,
        tool_name: str,
        user_input: str = "",
        conversation_id: str | None = None,
        course_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> tuple[ConversationRecord, QueryResult]:
        """Run an integrated assistant tool directly inside the conversation thread."""
        clean_tool = (tool_name or "").strip().lower()
        if clean_tool not in CHAT_TOOL_INSTRUCTIONS:
            raise ValidationError(f"Unsupported assistant tool '{tool_name}'.")

        prompt_label = user_input.strip() or f"Run '{clean_tool}' on the selected materials"
        if conversation_id is None:
            conversation = self.create_conversation(
                user_id,
                title=_derive_deterministic_title(f"{clean_tool}: {prompt_label}"),
                course_id=course_id,
            )
            history_turns: list[dict[str, str]] = []
        else:
            conversation = self.get_conversation(user_id, conversation_id)
            prior_msgs = self.get_messages(user_id, conversation.id)
            history_turns = _build_bounded_history(prior_msgs)

        eff_doc_ids = list(document_ids or [])
        if not eff_doc_ids and not course_id and conversation.attached_document_ids:
            eff_doc_ids = list(conversation.attached_document_ids)

        context_str = ""
        sources: list[SourceCitation] = []
        chunks: list[RetrievedChunk] = []

        target_docs = []
        if eff_doc_ids:
            target_docs = [self.materials.get_document(user_id, did) for did in eff_doc_ids]
        elif course_id:
            target_docs = self.materials.list_documents(user_id, course_id=course_id, status=STATUS_INDEXED)

        if target_docs:
            parts: list[str] = []
            used_chars = 0
            for d in target_docs[:4]:
                try:
                    sections = self.materials.get_parsed_sections(user_id, d)
                except StudyCompanionError:
                    continue
                for sec in sections:
                    if used_chars >= self.config.max_context_chars:
                        break
                    label = str((sec.metadata or {}).get("page_label") or "Section")
                    txt = sec.get_content().strip()
                    take = txt[: self.config.max_context_chars - used_chars]
                    parts.append(f"[{d.original_filename} | {label}]\n{take}")
                    used_chars += len(take)
                    sources.append(
                        SourceCitation(
                            filename=d.original_filename,
                            page=label,
                            file_type=d.file_type,
                            document_id=d.id,
                            course_name=d.course_name,
                        )
                    )
            context_str = "\n\n".join(parts)

        history_text = format_history_text(history_turns, max_turns=6)
        prompt = build_chat_tool_prompt(
            tool_name=clean_tool,
            user_input=prompt_label,
            context_str=context_str,
            conversation_history_text=history_text,
        )

        self.append_message(
            user_id=user_id,
            conversation_id=conversation.id,
            role="user",
            content=f"[{clean_tool.replace('_', ' ').title()}] {prompt_label}",
            mode="study_materials" if context_str else "general",
        )

        if self.auth is not None:
            self.auth.consume_ai_quota(user_id)
        output_text = self.provider.generate(prompt)
        summary = (
            build_sources_summary(sources)
            if sources
            else "General AI Tool Output (no uploaded documents attached)"
        )
        res = QueryResult(
            answer=output_text,
            sources=sources,
            retrieved_chunks=chunks,
            sources_summary=summary,
            answer_style=DEFAULT_ANSWER_STYLE,
        )
        self.append_message(
            user_id=user_id,
            conversation_id=conversation.id,
            role="assistant",
            content=output_text,
            mode="study_materials" if context_str else "general",
            sources=self._sources_to_dicts(sources),
            metadata={
                "model": self.config.llm_model,
                "provider": self.provider.provider_name,
                "used_documents": bool(sources),
                "tool": clean_tool,
                "sources_summary": summary,
            },
        )
        return self.get_conversation(user_id, conversation.id), res
