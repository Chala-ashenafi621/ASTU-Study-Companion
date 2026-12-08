"""User-isolated course and study material management service."""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from llama_index.core.node_parser import SentenceSplitter

from config.settings import AppConfig
from rag.loaders import extract_document_structure_summary, load_documents_for_file
from rag.models import configure_models, create_splitter
from rag.store import (
    delete_document_vectors,
    get_chroma_chunk_count,
    update_document_vector_metadata,
    upsert_document_nodes,
)
from rag.pipeline import UploadItemResult
from storage.database import Database, utc_now_iso
from utils.cache_utils import ExtractedDocumentCache, bump_user_data_version
from utils.error_utils import (
    AuthorizationError,
    StudyCompanionError,
    UsageLimitError,
    ValidationError,
    format_friendly_api_error,
    redact_api_key,
    retry_with_backoff,
)
from utils.file_utils import (
    guess_mime_type,
    sanitize_filename,
    sha256_bytes,
    validate_file_payload,
    validate_raw_filename,
)
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.materials")

STATUS_UPLOADED = "uploaded"
STATUS_PROCESSING = "processing"
STATUS_INDEXED = "indexed"
STATUS_FAILED = "failed"
VALID_STATUSES = {STATUS_UPLOADED, STATUS_PROCESSING, STATUS_INDEXED, STATUS_FAILED}


@dataclass(frozen=True)
class CourseRecord:
    """User-owned course/subject organizer record."""

    id: str
    user_id: str
    name: str
    subject: str
    semester: str
    topic: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class DocumentRecord:
    """User-owned study document record with processing state and academic metadata."""

    id: str
    user_id: str
    course_id: str | None
    course_name: str
    original_filename: str
    stored_filename: str
    storage_path: str
    file_type: str
    mime_type: str
    size_bytes: int
    sha256_hash: str
    status: str
    error_message: str
    page_info: str
    page_count: int | None
    slide_count: int | None
    sheet_count: int | None
    chunk_count: int
    subject: str
    semester: str
    topic: str
    uploaded_at: str
    updated_at: str
    indexed_at: str | None


@dataclass(frozen=True)
class DocumentPreview:
    """Preview payload for inspecting a stored study document."""

    document: DocumentRecord
    sections: list[dict[str, str]]
    preview_text: str
    truncated: bool


def _row_to_course(row) -> CourseRecord:
    return CourseRecord(
        id=row["id"],
        user_id=row["user_id"],
        name=row["name"],
        subject=row["subject"] or "",
        semester=row["semester"] or "",
        topic=row["topic"] or "",
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_document(row) -> DocumentRecord:
    return DocumentRecord(
        id=row["id"],
        user_id=row["user_id"],
        course_id=row["course_id"],
        course_name=row["course_name"] if "course_name" in row.keys() and row["course_name"] else "",
        original_filename=row["original_filename"],
        stored_filename=row["stored_filename"],
        storage_path=row["storage_path"],
        file_type=row["file_type"],
        mime_type=row["mime_type"] or "",
        size_bytes=int(row["size_bytes"]),
        sha256_hash=row["sha256_hash"],
        status=row["status"],
        error_message=row["error_message"] or "",
        page_info=row["page_info"] or "",
        page_count=row["page_count"],
        slide_count=row["slide_count"],
        sheet_count=row["sheet_count"],
        chunk_count=int(row["chunk_count"] or 0),
        subject=row["subject"] or "",
        semester=row["semester"] or "",
        topic=row["topic"] or "",
        uploaded_at=row["uploaded_at"],
        updated_at=row["updated_at"],
        indexed_at=row["indexed_at"],
    )


class MaterialService:
    """Manages user-isolated courses, study documents, processing states, and ChromaDB sync."""

    def __init__(
        self,
        db: Database,
        config: AppConfig,
        configure_models_on_init: bool = False,
    ) -> None:
        self.db = db
        self.config = config
        self._lock = threading.RLock()
        self._extract_cache = ExtractedDocumentCache(cache_dir=config.data_dir / ".extract_cache")
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="astu_ingest")
        self._jobs: dict[str, dict[str, Any]] = {}
        self._splitter: SentenceSplitter = (
            configure_models(config) if configure_models_on_init else create_splitter(config)
        )

    def user_data_dir(self, user_id: str) -> Path:
        path = (self.config.data_dir / "users" / user_id).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def user_chroma_dir(self, user_id: str) -> Path:
        path = (self.config.chroma_dir / "users" / user_id).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    def user_collection_name(self, user_id: str) -> str:
        safe_id = "".join(ch for ch in user_id if ch.isalnum())[:16]
        return f"{self.config.collection_name}_u_{safe_id}"

    def _safe_user_file_path(self, user_id: str, storage_path: str) -> Path:
        root = self.user_data_dir(user_id)
        resolved = Path(storage_path).resolve()
        if not resolved.is_relative_to(root):
            raise AuthorizationError("Access denied: invalid workspace path.")
        return resolved

    def get_user_chunk_count(self, user_id: str) -> int:
        return get_chroma_chunk_count(self.user_chroma_dir(user_id), self.user_collection_name(user_id))

    # --- Course CRUD ---

    def create_course(
        self,
        user_id: str,
        name: str,
        subject: str = "",
        semester: str = "",
        topic: str = "",
    ) -> CourseRecord:
        clean_name = " ".join((name or "").split())
        if len(clean_name) < 2 or len(clean_name) > 80:
            raise ValidationError("Course name must be between 2 and 80 characters.")

        now = utc_now_iso()
        course_id = uuid.uuid4().hex
        with self.db.transaction() as conn:
            dup = conn.execute(
                "SELECT id FROM courses WHERE user_id = ? AND lower(name) = lower(?)",
                (user_id, clean_name),
            ).fetchone()
            if dup is not None:
                raise ValidationError(f"You already have a course named '{clean_name}'.")

            conn.execute(
                """
                INSERT INTO courses (id, user_id, name, subject, semester, topic, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    course_id,
                    user_id,
                    clean_name,
                    subject.strip()[:80],
                    semester.strip()[:40],
                    topic.strip()[:80],
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()
        return _row_to_course(row)

    def list_courses(self, user_id: str) -> list[CourseRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM courses WHERE user_id = ? ORDER BY lower(name) ASC",
                (user_id,),
            ).fetchall()
        return [_row_to_course(r) for r in rows]

    def get_course(self, user_id: str, course_id: str) -> CourseRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM courses WHERE id = ? AND user_id = ?",
                (course_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Course not found or access denied.")
        return _row_to_course(row)

    def rename_course(
        self,
        user_id: str,
        course_id: str,
        new_name: str,
        subject: str | None = None,
        semester: str | None = None,
        topic: str | None = None,
    ) -> CourseRecord:
        clean_name = " ".join((new_name or "").split())
        if len(clean_name) < 2 or len(clean_name) > 80:
            raise ValidationError("Course name must be between 2 and 80 characters.")

        now = utc_now_iso()
        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM courses WHERE id = ? AND user_id = ?",
                (course_id, user_id),
            ).fetchone()
            if existing is None:
                raise AuthorizationError("Course not found or access denied.")

            dup = conn.execute(
                "SELECT id FROM courses WHERE user_id = ? AND lower(name) = lower(?) AND id != ?",
                (user_id, clean_name, course_id),
            ).fetchone()
            if dup is not None:
                raise ValidationError(f"You already have a course named '{clean_name}'.")

            updated_subject = existing["subject"] if subject is None else subject.strip()[:80]
            updated_semester = existing["semester"] if semester is None else semester.strip()[:40]
            updated_topic = existing["topic"] if topic is None else topic.strip()[:80]

            conn.execute(
                """
                UPDATE courses
                SET name = ?, subject = ?, semester = ?, topic = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (clean_name, updated_subject, updated_semester, updated_topic, now, course_id, user_id),
            )
            doc_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM documents WHERE user_id = ? AND course_id = ?",
                    (user_id, course_id),
                ).fetchall()
            ]
            row = conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()

        chroma_dir = self.user_chroma_dir(user_id)
        collection_name = self.user_collection_name(user_id)
        for doc_id in doc_ids:
            update_document_vector_metadata(
                chroma_dir,
                collection_name,
                doc_id,
                {"course_name": clean_name},
            )
        bump_user_data_version(user_id)
        return _row_to_course(row)

    def delete_course(self, user_id: str, course_id: str) -> None:
        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT id FROM courses WHERE id = ? AND user_id = ?",
                (course_id, user_id),
            ).fetchone()
            if existing is None:
                raise AuthorizationError("Course not found or access denied.")

            doc_ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM documents WHERE user_id = ? AND course_id = ?",
                    (user_id, course_id),
                ).fetchall()
            ]
            conn.execute(
                "UPDATE documents SET course_id = NULL, updated_at = ? WHERE user_id = ? AND course_id = ?",
                (utc_now_iso(), user_id, course_id),
            )
            conn.execute(
                "DELETE FROM courses WHERE id = ? AND user_id = ?",
                (course_id, user_id),
            )

        chroma_dir = self.user_chroma_dir(user_id)
        collection_name = self.user_collection_name(user_id)
        for doc_id in doc_ids:
            update_document_vector_metadata(
                chroma_dir,
                collection_name,
                doc_id,
                {"course_id": None, "course_name": None},
            )
        bump_user_data_version(user_id)

    # --- Document Lifecycle & Management ---

    def _build_chunk_metadata(
        self,
        user_id: str,
        doc_id: str,
        course_id: str | None,
        course_name: str,
        subject: str,
        semester: str,
        topic: str,
        uploaded_at: str,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "user_id": user_id,
            "study_doc_id": doc_id,
            "uploaded_at": uploaded_at,
        }
        if course_id:
            meta["course_id"] = course_id
        if course_name:
            meta["course_name"] = course_name
        if subject:
            meta["subject"] = subject
        if semester:
            meta["semester"] = semester
        if topic:
            meta["topic"] = topic
        return meta

    def get_parsed_sections(
        self,
        user_id: str,
        doc: DocumentRecord,
        extra_metadata: dict[str, Any] | None = None,
    ):
        """Return cached or freshly parsed LlamaIndex Document sections for a user-owned document."""
        file_path = self._safe_user_file_path(user_id, doc.storage_path)
        if not file_path.exists():
            raise StudyCompanionError(f"Stored file for '{doc.original_filename}' is missing.")

        cached = self._extract_cache.get(doc.sha256_hash, doc.original_filename)
        if cached is not None:
            if extra_metadata:
                for d in cached:
                    for k, v in extra_metadata.items():
                        if v is not None and v != "":
                            d.metadata[k] = v
            return cached

        parsed = load_documents_for_file(
            file_path,
            original_filename=doc.original_filename,
            extra_metadata=extra_metadata,
        )
        self._extract_cache.put(doc.sha256_hash, parsed)
        return parsed

    def _index_document_record(self, user_id: str, doc: DocumentRecord) -> DocumentRecord:
        """Transition a document through Processing -> Indexed (or Failed) and update ChromaDB."""
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE documents SET status = ?, error_message = '', updated_at = ? WHERE id = ? AND user_id = ?",
                (STATUS_PROCESSING, now, doc.id, user_id),
            )

        extra_meta = self._build_chunk_metadata(
            user_id=user_id,
            doc_id=doc.id,
            course_id=doc.course_id,
            course_name=doc.course_name,
            subject=doc.subject,
            semester=doc.semester,
            topic=doc.topic,
            uploaded_at=doc.uploaded_at,
        )

        try:
            parsed_docs = self.get_parsed_sections(user_id, doc, extra_metadata=extra_meta)
            structure = extract_document_structure_summary(parsed_docs, doc.file_type)
            nodes = self._splitter.get_nodes_from_documents(parsed_docs)
            if not nodes:
                raise StudyCompanionError(f"No text chunks could be created from '{doc.original_filename}'.")

            _, chunk_count = retry_with_backoff(
                lambda: upsert_document_nodes(
                    chroma_dir=self.user_chroma_dir(user_id),
                    collection_name=self.user_collection_name(user_id),
                    document_id=doc.id,
                    nodes=nodes,
                    api_key=self.config.api_key,
                )
            )
            done_at = utc_now_iso()
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE documents
                    SET status = ?, error_message = '', page_info = ?, page_count = ?,
                        slide_count = ?, sheet_count = ?, chunk_count = ?, updated_at = ?, indexed_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (
                        STATUS_INDEXED,
                        structure["page_info"],
                        structure["page_count"],
                        structure["slide_count"],
                        structure["sheet_count"],
                        chunk_count,
                        done_at,
                        done_at,
                        doc.id,
                        user_id,
                    ),
                )
        except Exception as exc:
            friendly = (
                str(exc)
                if isinstance(exc, StudyCompanionError)
                else format_friendly_api_error(exc, self.config.api_key)
            )
            fail_at = utc_now_iso()
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE documents
                    SET status = ?, error_message = ?, chunk_count = 0, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (STATUS_FAILED, friendly, fail_at, doc.id, user_id),
                )
                conn.execute(
                    """
                    INSERT INTO system_events (id, user_id, event_type, status, message, created_at)
                    VALUES (?, ?, 'document_indexing', 'error', ?, ?)
                    """,
                    (uuid.uuid4().hex, user_id, redact_api_key(friendly[:350], self.config.api_key), fail_at),
                )
            logger.warning("Failed to process document id=%s: %s", doc.id, friendly)

        bump_user_data_version(user_id)
        return self.get_document(user_id, doc.id)

    def upload_documents_async(
        self,
        user_id: str,
        files: list[tuple[str | None, bytes, str | None]],
        course_id: str | None = None,
        subject: str = "",
        semester: str = "",
        topic: str = "",
        allow_reprocess: bool = False,
    ) -> str:
        """Schedule a batch upload in a background worker and return a pollable job_id."""
        if not files:
            raise ValidationError("No files were provided for upload.")
        job_id = uuid.uuid4().hex
        self._jobs[job_id] = {
            "user_id": user_id,
            "status": "running",
            "current": 0,
            "total": len(files),
            "message": "Queued for background processing...",
            "results": [],
            "error": None,
        }

        def _on_prog(cur: int, tot: int, msg: str) -> None:
            self._jobs[job_id]["current"] = cur
            self._jobs[job_id]["total"] = tot
            self._jobs[job_id]["message"] = msg

        def _run() -> None:
            try:
                res = self.upload_documents(
                    user_id=user_id,
                    files=files,
                    course_id=course_id,
                    subject=subject,
                    semester=semester,
                    topic=topic,
                    allow_reprocess=allow_reprocess,
                    progress_callback=_on_prog,
                )
                self._jobs[job_id]["results"] = res
                self._jobs[job_id]["status"] = "completed"
                self._jobs[job_id]["message"] = "Completed"
            except Exception as exc:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["error"] = str(exc)

        self._executor.submit(_run)
        return job_id

    def get_background_job_status(self, user_id: str, job_id: str) -> dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None or job["user_id"] != user_id:
            raise AuthorizationError("Background job not found or access denied.")
        return dict(job)

    def upload_documents(
        self,
        user_id: str,
        files: list[tuple[str | None, bytes, str | None]],
        course_id: str | None = None,
        subject: str = "",
        semester: str = "",
        topic: str = "",
        allow_reprocess: bool = False,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> list[UploadItemResult]:
        """Validate, deduplicate by content hash, persist, and index uploaded study materials."""
        if not files:
            raise ValidationError("No files were provided for upload.")

        course_name = ""
        if course_id:
            course = self.get_course(user_id, course_id)
            course_name = course.name
            if not subject:
                subject = course.subject
            if not semester:
                semester = course.semester
            if not topic:
                topic = course.topic

        with self._lock:
            results: list[UploadItemResult] = []
            seen_batch_hashes: set[str] = set()
            total = len(files)
            user_dir = self.user_data_dir(user_id)

            for idx, (raw_name, payload, content_type) in enumerate(files, start=1):
                display_name = raw_name or f"file_{idx}"
                if progress_callback is not None:
                    progress_callback(idx, total, f"Validating & indexing '{display_name}'...")

                try:
                    with self.db.transaction() as conn:
                        usage_row = conn.execute(
                            "SELECT COUNT(*) AS cnt, COALESCE(SUM(size_bytes), 0) AS total_bytes FROM documents WHERE user_id = ?",
                            (user_id,),
                        ).fetchone()
                    if int(usage_row["cnt"]) >= self.config.max_user_documents:
                        raise UsageLimitError(
                            f"Document limit reached ({self.config.max_user_documents} files per account). Delete unused files to upload more."
                        )
                    if int(usage_row["total_bytes"]) + len(payload) > self.config.max_user_storage_bytes:
                        limit_mb = self.config.max_user_storage_bytes / (1024 * 1024)
                        raise UsageLimitError(
                            f"Workspace storage limit ({limit_mb:.0f} MB) exceeded. Remove unused files to free space."
                        )

                    original_name = validate_raw_filename(raw_name, self.config.allowed_extensions)
                    stored_base = sanitize_filename(raw_name, self.config.allowed_extensions)
                    validate_file_payload(
                        filename=stored_base,
                        payload=payload,
                        max_size_bytes=self.config.max_upload_size_bytes,
                        allowed_extensions=self.config.allowed_extensions,
                        content_type=content_type,
                    )

                    digest = sha256_bytes(payload)
                    if digest in seen_batch_hashes:
                        results.append(
                            UploadItemResult(
                                filename=original_name,
                                status="skipped_duplicate",
                                message="Skipped duplicate content within the same upload batch.",
                            )
                        )
                        continue

                    with self.db.transaction() as conn:
                        existing_dup = conn.execute(
                            """
                            SELECT d.*, c.name AS course_name
                            FROM documents d
                            LEFT JOIN courses c ON c.id = d.course_id
                            WHERE d.user_id = ? AND d.sha256_hash = ?
                            LIMIT 1
                            """,
                            (user_id, digest),
                        ).fetchone()

                    if existing_dup is not None:
                        if allow_reprocess:
                            existing_rec = _row_to_document(existing_dup)
                            reprocessed = self._index_document_record(user_id, existing_rec)
                            seen_batch_hashes.add(digest)
                            if reprocessed.status == STATUS_INDEXED:
                                results.append(
                                    UploadItemResult(
                                        filename=original_name,
                                        status="updated",
                                        message=f"Reprocessed '{existing_rec.original_filename}' ({reprocessed.chunk_count} chunks).",
                                    )
                                )
                            else:
                                results.append(
                                    UploadItemResult(
                                        filename=original_name,
                                        status="error",
                                        message=reprocessed.error_message or "Reprocessing failed.",
                                    )
                                )
                            continue

                        results.append(
                            UploadItemResult(
                                filename=original_name,
                                status="skipped_duplicate",
                                message=(
                                    f"Skipped duplicate (identical content already stored as "
                                    f"'{existing_dup['original_filename']}'). Use Reprocess if you want to re-index it."
                                ),
                            )
                        )
                        continue

                    doc_id = uuid.uuid4().hex
                    disk_name = f"{doc_id[:12]}_{stored_base}"
                    target_path = (user_dir / disk_name).resolve()
                    target_path.write_bytes(payload)
                    file_type = Path(stored_base).suffix.lower()
                    mime = (content_type or "").split(";", 1)[0].strip() or guess_mime_type(file_type)
                    now = utc_now_iso()

                    with self.db.transaction() as conn:
                        conn.execute(
                            """
                            INSERT INTO documents (
                                id, user_id, course_id, original_filename, stored_filename, storage_path,
                                file_type, mime_type, size_bytes, sha256_hash, status, error_message,
                                page_info, chunk_count, subject, semester, topic, uploaded_at, updated_at, indexed_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', 0, ?, ?, ?, ?, ?, NULL)
                            """,
                            (
                                doc_id,
                                user_id,
                                course_id,
                                original_name,
                                disk_name,
                                str(target_path),
                                file_type,
                                mime,
                                len(payload),
                                digest,
                                STATUS_UPLOADED,
                                subject.strip()[:80],
                                semester.strip()[:40],
                                topic.strip()[:80],
                                now,
                                now,
                            ),
                        )

                    seen_batch_hashes.add(digest)
                    created_rec = self.get_document(user_id, doc_id)
                    indexed_rec = self._index_document_record(user_id, created_rec)
                    if indexed_rec.status == STATUS_INDEXED:
                        results.append(
                            UploadItemResult(
                                filename=original_name,
                                status="indexed",
                                message=f"Indexed '{original_name}' ({indexed_rec.page_info}, {indexed_rec.chunk_count} chunks).",
                            )
                        )
                    else:
                        results.append(
                            UploadItemResult(
                                filename=original_name,
                                status="error",
                                message=indexed_rec.error_message or f"Failed to index '{original_name}'.",
                            )
                        )
                except StudyCompanionError as exc:
                    results.append(UploadItemResult(filename=display_name, status="error", message=str(exc)))
                except Exception as exc:
                    results.append(
                        UploadItemResult(
                            filename=display_name,
                            status="error",
                            message=f"Unexpected error processing '{display_name}': {exc}",
                        )
                    )

            return results

    def list_documents(
        self,
        user_id: str,
        course_id: str | None = None,
        subject: str | None = None,
        semester: str | None = None,
        topic: str | None = None,
        status: str | None = None,
    ) -> list[DocumentRecord]:
        clauses = ["d.user_id = ?"]
        params: list[Any] = [user_id]
        if course_id:
            clauses.append("d.course_id = ?")
            params.append(course_id)
        if subject:
            clauses.append("lower(d.subject) = lower(?)")
            params.append(subject.strip())
        if semester:
            clauses.append("lower(d.semester) = lower(?)")
            params.append(semester.strip())
        if topic:
            clauses.append("lower(d.topic) = lower(?)")
            params.append(topic.strip())
        if status and status in VALID_STATUSES:
            clauses.append("d.status = ?")
            params.append(status)

        where_sql = " AND ".join(clauses)
        with self.db.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT d.*, COALESCE(c.name, '') AS course_name
                FROM documents d
                LEFT JOIN courses c ON c.id = d.course_id
                WHERE {where_sql}
                ORDER BY d.uploaded_at DESC
                """,
                tuple(params),
            ).fetchall()
        return [_row_to_document(r) for r in rows]

    def get_document(self, user_id: str, document_id: str) -> DocumentRecord:
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT d.*, COALESCE(c.name, '') AS course_name
                FROM documents d
                LEFT JOIN courses c ON c.id = d.course_id
                WHERE d.id = ? AND d.user_id = ?
                """,
                (document_id, user_id),
            ).fetchone()
        if row is None:
            raise AuthorizationError("Document not found or access denied.")
        return _row_to_document(row)

    def find_document_by_hash(self, user_id: str, sha256_hash: str) -> DocumentRecord | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT d.*, COALESCE(c.name, '') AS course_name
                FROM documents d
                LEFT JOIN courses c ON c.id = d.course_id
                WHERE d.user_id = ? AND d.sha256_hash = ?
                LIMIT 1
                """,
                (user_id, sha256_hash),
            ).fetchone()
        return _row_to_document(row) if row is not None else None

    def download_document(self, user_id: str, document_id: str) -> tuple[str, str, bytes]:
        doc = self.get_document(user_id, document_id)
        file_path = self._safe_user_file_path(user_id, doc.storage_path)
        if not file_path.exists():
            raise StudyCompanionError(f"Stored file for '{doc.original_filename}' is missing.")
        mime = doc.mime_type or guess_mime_type(doc.file_type)
        return doc.original_filename, mime, file_path.read_bytes()

    def preview_document(self, user_id: str, document_id: str, max_chars: int = 4000) -> DocumentPreview:
        doc = self.get_document(user_id, document_id)
        parsed = self.get_parsed_sections(user_id, doc)
        sections: list[dict[str, str]] = []
        collected: list[str] = []
        total_len = 0
        truncated = False
        for item in parsed:
            label = str((item.metadata or {}).get("page_label") or "Section")
            text = item.get_content().strip()
            sections.append({"label": label, "text": text})
            if total_len < max_chars:
                remaining = max_chars - total_len
                snippet = text[:remaining]
                if len(text) > remaining:
                    truncated = True
                collected.append(f"[{label}]\n{snippet}")
                total_len += len(snippet)
            else:
                truncated = True

        return DocumentPreview(
            document=doc,
            sections=sections,
            preview_text="\n\n".join(collected),
            truncated=truncated,
        )

    def rename_document(self, user_id: str, document_id: str, new_filename: str) -> DocumentRecord:
        doc = self.get_document(user_id, document_id)
        validated_name = validate_raw_filename(new_filename, self.config.allowed_extensions)
        if Path(validated_name).suffix.lower() != doc.file_type.lower():
            raise ValidationError(
                f"Renamed file must keep the '{doc.file_type}' extension."
            )

        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE documents SET original_filename = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (validated_name, now, document_id, user_id),
            )

        update_document_vector_metadata(
            self.user_chroma_dir(user_id),
            self.user_collection_name(user_id),
            document_id,
            {"file_name": validated_name},
        )
        bump_user_data_version(user_id)
        return self.get_document(user_id, document_id)

    def update_document_organization(
        self,
        user_id: str,
        document_id: str,
        course_id: str | None = None,
        subject: str = "",
        semester: str = "",
        topic: str = "",
    ) -> DocumentRecord:
        self.get_document(user_id, document_id)
        course_name = ""
        if course_id:
            course = self.get_course(user_id, course_id)
            course_name = course.name

        now = utc_now_iso()
        clean_subject = subject.strip()[:80]
        clean_semester = semester.strip()[:40]
        clean_topic = topic.strip()[:80]

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE documents
                SET course_id = ?, subject = ?, semester = ?, topic = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (course_id, clean_subject, clean_semester, clean_topic, now, document_id, user_id),
            )

        update_document_vector_metadata(
            self.user_chroma_dir(user_id),
            self.user_collection_name(user_id),
            document_id,
            {
                "course_id": course_id,
                "course_name": course_name or None,
                "subject": clean_subject or None,
                "semester": clean_semester or None,
                "topic": clean_topic or None,
            },
        )
        bump_user_data_version(user_id)
        return self.get_document(user_id, document_id)

    def reprocess_document(self, user_id: str, document_id: str) -> DocumentRecord:
        """Intentionally reprocess an existing document (even if content hash matches)."""
        doc = self.get_document(user_id, document_id)
        with self._lock:
            return self._index_document_record(user_id, doc)

    def replace_document(
        self,
        user_id: str,
        document_id: str,
        raw_filename: str | None,
        payload: bytes,
        content_type: str | None = None,
    ) -> DocumentRecord:
        """Replace an existing document's file content, update metadata, and re-index vectors."""
        existing = self.get_document(user_id, document_id)
        original_name = validate_raw_filename(raw_filename, self.config.allowed_extensions)
        stored_base = sanitize_filename(raw_filename, self.config.allowed_extensions)
        validate_file_payload(
            filename=stored_base,
            payload=payload,
            max_size_bytes=self.config.max_upload_size_bytes,
            allowed_extensions=self.config.allowed_extensions,
            content_type=content_type,
        )

        digest = sha256_bytes(payload)
        with self.db.transaction() as conn:
            other_dup = conn.execute(
                "SELECT original_filename FROM documents WHERE user_id = ? AND sha256_hash = ? AND id != ?",
                (user_id, digest, document_id),
            ).fetchone()
            if other_dup is not None:
                raise ValidationError(
                    f"Another document ('{other_dup['original_filename']}') already has this exact content."
                )

        with self._lock:
            user_dir = self.user_data_dir(user_id)
            old_path = self._safe_user_file_path(user_id, existing.storage_path)
            new_disk_name = f"{document_id[:12]}_{stored_base}"
            new_path = (user_dir / new_disk_name).resolve()
            new_path.write_bytes(payload)

            if old_path.exists() and old_path != new_path:
                old_path.unlink()

            file_type = Path(stored_base).suffix.lower()
            mime = (content_type or "").split(";", 1)[0].strip() or guess_mime_type(file_type)
            now = utc_now_iso()
            with self.db.transaction() as conn:
                conn.execute(
                    """
                    UPDATE documents
                    SET original_filename = ?, stored_filename = ?, storage_path = ?, file_type = ?,
                        mime_type = ?, size_bytes = ?, sha256_hash = ?, status = ?, error_message = '',
                        updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (
                        original_name,
                        new_disk_name,
                        str(new_path),
                        file_type,
                        mime,
                        len(payload),
                        digest,
                        STATUS_UPLOADED,
                        now,
                        document_id,
                        user_id,
                    ),
                )

            refreshed = self.get_document(user_id, document_id)
            return self._index_document_record(user_id, refreshed)

    def delete_document(self, user_id: str, document_id: str) -> None:
        """Delete a document from DB, disk storage, extraction cache, and ChromaDB vector index."""
        doc = self.get_document(user_id, document_id)
        with self._lock:
            delete_document_vectors(
                self.user_chroma_dir(user_id),
                self.user_collection_name(user_id),
                document_id,
            )
            file_path = self._safe_user_file_path(user_id, doc.storage_path)
            if file_path.exists():
                file_path.unlink()
            with self.db.transaction() as conn:
                conn.execute(
                    "DELETE FROM study_summaries WHERE document_id = ? AND user_id = ?",
                    (document_id, user_id),
                )
                conn.execute(
                    "DELETE FROM quizzes WHERE document_id = ? AND user_id = ?",
                    (document_id, user_id),
                )
                conn.execute(
                    "DELETE FROM flashcards WHERE document_id = ? AND user_id = ?",
                    (document_id, user_id),
                )
                conn.execute(
                    "DELETE FROM documents WHERE id = ? AND user_id = ?",
                    (document_id, user_id),
                )
                still_referenced = conn.execute(
                    "SELECT 1 FROM documents WHERE sha256_hash = ? LIMIT 1",
                    (doc.sha256_hash,),
                ).fetchone()
            if still_referenced is None:
                self._extract_cache.invalidate(doc.sha256_hash)
            bump_user_data_version(user_id)
