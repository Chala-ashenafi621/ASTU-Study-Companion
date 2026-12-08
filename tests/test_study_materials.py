"""Tests for advanced study material management, courses, validation, dedup, and vector deletion."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from docx import Document as DocxDocument
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM
from pptx import Presentation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth import AuthService
from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from services import (
    STATUS_FAILED,
    STATUS_INDEXED,
    MaterialService,
)
from storage import Database
from utils.error_utils import StudyCompanionError, ValidationError
from utils.file_utils import validate_file_payload


def _make_pdf_bytes(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream_body)} >> stream\n".encode("ascii") + stream_body + b"endstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(pdf)


def _make_docx_bytes(text: str = "Software Engineering Principles") -> bytes:
    doc = DocxDocument()
    doc.add_heading("Course Overview", level=1)
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pptx_bytes(text: str = "Graph traversal with BFS") -> bytes:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Lecture 1"
    slide.placeholders[1].text = text
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"Week": [1, 2], "Topic": ["Arrays", "Trees"]}).to_excel(
            writer, sheet_name="Schedule", index=False
        )
    return buf.getvalue()


@pytest.fixture
def material_ctx(tmp_path: Path):
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_mat_test",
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
    user = auth.register_user("Dawit", "dawit@astu.edu.et", "DawitPass123")
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    return cfg, user, materials


def test_course_crud_and_multi_format_upload_with_progress(material_ctx):
    _, user, materials = material_ctx

    c1 = materials.create_course(user.id, "CSE2101", subject="Algorithms", semester="2026-I", topic="Graphs")
    c2 = materials.create_course(user.id, "MATH1101", subject="Calculus", semester="2026-I")
    assert len(materials.list_courses(user.id)) == 2

    renamed = materials.rename_course(user.id, c1.id, "CSE2101 Data Structures", topic="Trees & Graphs")
    assert renamed.name == "CSE2101 Data Structures"

    progress_events: list[tuple[int, int, str]] = []
    batch = [
        ("lecture.pdf", _make_pdf_bytes("Binary trees have a root node."), "application/pdf"),
        ("notes.docx", _make_docx_bytes(), "application/wps-office.docx"),
        ("slides.pptx", _make_pptx_bytes(), "application/wps-office.pptx"),
        ("summary.md", b"# Stacks\nLIFO structure.", "text/markdown"),
        ("tips.txt", b"Review recursion base cases.", "text/plain"),
        ("labs.csv", b"Lab,Room\n1,B201\n", "text/csv"),
        ("plan.xlsx", _make_xlsx_bytes(), "application/wps-office.xlsx"),
    ]
    results = materials.upload_documents(
        user.id,
        batch,
        course_id=c1.id,
        progress_callback=lambda cur, tot, msg: progress_events.append((cur, tot, msg)),
    )
    assert all(r.status == "indexed" for r in results)
    assert len(progress_events) == 7

    docs = materials.list_documents(user.id, course_id=c1.id)
    assert len(docs) == 7
    assert all(d.status == STATUS_INDEXED for d in docs)
    assert all(d.course_name == "CSE2101 Data Structures" for d in docs)

    # Deleting a course unassigns documents cleanly without deleting them
    materials.delete_course(user.id, c2.id)
    materials.delete_course(user.id, c1.id)
    remaining_docs = materials.list_documents(user.id)
    assert len(remaining_docs) == 7
    assert all(d.course_id is None for d in remaining_docs)


def test_duplicate_detection_intentional_reprocess_and_document_lifecycle(material_ctx):
    _, user, materials = material_ctx
    payload = b"Dynamic programming solves overlapping subproblems using memoization."

    res1 = materials.upload_documents(user.id, [("dp_notes.txt", payload, "text/plain")])
    assert res1[0].status == "indexed"
    doc = materials.list_documents(user.id)[0]
    initial_chunks = materials.get_user_chunk_count(user.id)
    assert initial_chunks >= 1

    # Different filename, identical SHA-256 content -> skipped as duplicate
    res_dup = materials.upload_documents(user.id, [("dp_copy.txt", payload, "text/plain")])
    assert res_dup[0].status == "skipped_duplicate"
    assert materials.get_user_chunk_count(user.id) == initial_chunks

    # Intentional reprocess succeeds without duplicating chunks
    reprocessed = materials.reprocess_document(user.id, doc.id)
    assert reprocessed.status == STATUS_INDEXED
    assert materials.get_user_chunk_count(user.id) == initial_chunks

    # Upload with allow_reprocess=True also reprocesses cleanly
    res_reproc = materials.upload_documents(
        user.id,
        [("dp_copy.txt", payload, "text/plain")],
        allow_reprocess=True,
    )
    assert res_reproc[0].status == "updated"
    assert materials.get_user_chunk_count(user.id) == initial_chunks

    # Preview & download
    preview = materials.preview_document(user.id, doc.id)
    assert "memoization" in preview.preview_text
    dl_name, dl_mime, dl_bytes = materials.download_document(user.id, doc.id)
    assert dl_name == "dp_notes.txt"
    assert dl_mime == "text/plain"
    assert dl_bytes == payload

    # Rename
    renamed_doc = materials.rename_document(user.id, doc.id, "dp_lecture_04.txt")
    assert renamed_doc.original_filename == "dp_lecture_04.txt"

    # Replace
    new_payload = b"Greedy algorithms make locally optimal choices at each step."
    replaced = materials.replace_document(user.id, doc.id, "greedy_lecture_05.txt", new_payload, "text/plain")
    assert replaced.original_filename == "greedy_lecture_05.txt"
    assert replaced.status == STATUS_INDEXED
    assert "Greedy" in materials.preview_document(user.id, doc.id).preview_text

    # Delete removes DB row, disk file, and ChromaDB vectors
    stored_path = Path(replaced.storage_path)
    assert stored_path.exists()
    materials.delete_document(user.id, doc.id)
    assert not stored_path.exists()
    assert materials.list_documents(user.id) == []
    assert materials.get_user_chunk_count(user.id) == 0


def test_corrupted_encrypted_empty_zip_slip_and_wps_mime_handling(material_ctx):
    _, user, materials = material_ctx

    # Zip-slip path traversal inside OOXML rejected
    slip_buf = io.BytesIO()
    with zipfile.ZipFile(slip_buf, "w") as zf:
        zf.writestr("../../evil.txt", "escape")
    with pytest.raises(StudyCompanionError, match="unsafe archive entry"):
        validate_file_payload("bad.docx", slip_buf.getvalue(), 1024 * 1024, SUPPORTED_EXTENSIONS)

    # OLE2 encrypted/legacy office signature rejected clearly
    with pytest.raises(StudyCompanionError, match="encrypted or legacy binary"):
        validate_file_payload("locked.xlsx", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"0" * 32, 1024 * 1024, SUPPORTED_EXTENSIONS)

    # WPS Office alternative MIMEs accepted for valid OOXML
    validate_file_payload("wps.docx", _make_docx_bytes(), 1024 * 1024, SUPPORTED_EXTENSIONS, content_type="application/kswps")
    validate_file_payload("wps.pptx", _make_pptx_bytes(), 1024 * 1024, SUPPORTED_EXTENSIONS, content_type="application/ksdps")
    validate_file_payload("wps.xlsx", _make_xlsx_bytes(), 1024 * 1024, SUPPORTED_EXTENSIONS, content_type="application/kset")

    # Empty/image-only PDF transitions to Failed with clear error_message
    failed_res = materials.upload_documents(user.id, [("scanned.pdf", _make_pdf_bytes(""), "application/pdf")])
    assert failed_res[0].status == "error"
    docs = materials.list_documents(user.id)
    assert len(docs) == 1
    assert docs[0].status == STATUS_FAILED
    assert "No readable text" in docs[0].error_message

    # Corrupted PDF (%PDF- header with invalid body) also fails gracefully with Failed status
    corrupt_res = materials.upload_documents(user.id, [("broken.pdf", b"%PDF-1.4\nnot valid xref", "application/pdf")])
    assert corrupt_res[0].status == "error"
    failed_docs = materials.list_documents(user.id, status=STATUS_FAILED)
    assert len(failed_docs) == 2
