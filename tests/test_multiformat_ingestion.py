"""Tests covering ingestion, validation, metadata, duplicate detection, and RAG for all 7 formats."""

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

from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from rag.loaders import load_documents_for_file
from rag.pipeline import RagPipeline
from utils.error_utils import StudyCompanionError
from utils.file_utils import sanitize_filename, validate_file_payload


def _make_pdf_bytes(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        (
            f"4 0 obj << /Length {len(stream_body)} >> stream\n".encode("ascii")
            + stream_body
            + b"endstream endobj\n"
        ),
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
    pdf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


def _make_docx_bytes() -> bytes:
    doc = DocxDocument()
    doc.add_heading("CSE2101 Course Syllabus", level=1)
    doc.add_paragraph("Algorithms cover Divide and Conquer and Dynamic Programming.")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Week"
    tbl.cell(0, 1).text = "Topic"
    tbl.cell(1, 0).text = "Week 3"
    tbl.cell(1, 1).text = "Merge Sort and Quick Sort"
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pptx_bytes() -> bytes:
    prs = Presentation()
    layout = prs.slide_layouts[1]
    slide1 = prs.slides.add_slide(layout)
    slide1.shapes.title.text = "Graph Algorithms"
    slide1.placeholders[1].text = "BFS uses a queue to find shortest paths in unweighted graphs."
    slide1.notes_slide.notes_text_frame.text = "Emphasize O(V + E) runtime."

    slide2 = prs.slides.add_slide(layout)
    slide2.shapes.title.text = "Depth-First Search"
    slide2.placeholders[1].text = "DFS supports topological sorting of DAGs."
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"Course": ["CSE2101", "CSE2202"], "Credits": [4, 3]}).to_excel(
            writer, sheet_name="Curriculum", index=False
        )
        pd.DataFrame({"Component": ["Midterm", "Final"], "Weight": ["30%", "50%"]}).to_excel(
            writer, sheet_name="Grading", index=False
        )
    return buf.getvalue()


@pytest.fixture
def multi_config(tmp_path: Path) -> AppConfig:
    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "chroma_db"
    data_dir.mkdir()
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    return AppConfig(
        api_key="test-key",
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        collection_name="astu_multi_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=5,
        max_upload_size_bytes=2 * 1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="INFO",
    )


def test_loaders_extract_structured_content_and_metadata_for_all_formats(tmp_path: Path):
    """Every supported format loads into LlamaIndex Documents with structure and consistent metadata."""
    samples = {
        "notes.pdf": _make_pdf_bytes("ASTU Library is open 8:00 AM to 10:00 PM."),
        "syllabus.docx": _make_docx_bytes(),
        "slides.pptx": _make_pptx_bytes(),
        "readme.md": b"# Lab Rules\nPush assignments to Git before Friday 5:00 PM.\n## Grading\nLate penalty is 10%.",
        "outline.txt": b"Week 1: Asymptotic Notation\nBig-O describes upper bounds.",
        "schedule.csv": b"Day,Activity,Room\nMonday,Lecture,B501\nWednesday,Lab,Lab-3\n",
        "grades.xlsx": _make_xlsx_bytes(),
    }

    for name, content in samples.items():
        path = tmp_path / name
        path.write_bytes(content)
        docs = load_documents_for_file(path)
        assert len(docs) >= 1, f"{name} produced no documents"
        for doc in docs:
            assert doc.metadata["file_name"] == name
            assert doc.metadata["file_type"] == path.suffix.lower()

    # Check format-specific structure preservation
    pdf_docs = load_documents_for_file(tmp_path / "notes.pdf")
    assert pdf_docs[0].metadata["page_label"] == "1"

    docx_text = load_documents_for_file(tmp_path / "syllabus.docx")[0].get_content()
    assert "# CSE2101 Course Syllabus" in docx_text
    assert "Week: Week 3 | Topic: Merge Sort and Quick Sort" in docx_text

    pptx_docs = load_documents_for_file(tmp_path / "slides.pptx")
    assert len(pptx_docs) == 2
    assert pptx_docs[0].metadata["page_label"] == "1"
    assert pptx_docs[1].metadata["page_label"] == "2"
    assert "Speaker Notes: Emphasize O(V + E) runtime." in pptx_docs[0].get_content()

    md_docs = load_documents_for_file(tmp_path / "readme.md")
    assert any("Lab Rules" in d.get_content() for d in md_docs)

    csv_text = load_documents_for_file(tmp_path / "schedule.csv")[0].get_content()
    assert "Columns (3): Day, Activity, Room" in csv_text
    assert "Row 1 | Day: Monday | Activity: Lecture | Room: B501" in csv_text

    xlsx_docs = load_documents_for_file(tmp_path / "grades.xlsx")
    assert len(xlsx_docs) == 2
    assert xlsx_docs[0].metadata["page_label"] == "Sheet: Curriculum"
    assert "Course: CSE2101 | Credits: 4" in xlsx_docs[0].get_content()
    assert xlsx_docs[1].metadata["page_label"] == "Sheet: Grading"


def test_validation_rejects_bad_extensions_mimes_signatures_and_empty_files():
    """File validator enforces extension, MIME, signature, size limit, and non-empty rules."""
    with pytest.raises(StudyCompanionError, match="Unsupported file type"):
        sanitize_filename("script.py", SUPPORTED_EXTENSIONS)

    with pytest.raises(StudyCompanionError, match="MIME type"):
        validate_file_payload("notes.docx", b"PK\x03\x04", 1024, SUPPORTED_EXTENSIONS, content_type="image/png")

    with pytest.raises(StudyCompanionError, match="MIME type"):
        validate_file_payload("slides.pptx", _make_pptx_bytes(), 1024 * 1024, SUPPORTED_EXTENSIONS, content_type="text/html")

    with pytest.raises(StudyCompanionError, match="OOXML package"):
        validate_file_payload("fake.docx", b"not a zip", 1024, SUPPORTED_EXTENSIONS, content_type="application/octet-stream")

    with pytest.raises(StudyCompanionError, match="no readable text"):
        validate_file_payload("blank.txt", b"   \n  ", 1024, SUPPORTED_EXTENSIONS, content_type="text/plain")

    with pytest.raises(StudyCompanionError, match="empty"):
        validate_file_payload("empty.csv", b"", 1024, SUPPORTED_EXTENSIONS, content_type="text/csv")


def test_ooxml_mime_flexibility_and_package_verification(multi_config: AppConfig):
    """Validates PPTX/DOCX/XLSX across Microsoft, WPS Office, and generic MIMEs while blocking spoofed/corrupt ZIPs."""
    pptx_bytes = _make_pptx_bytes()
    docx_bytes = _make_docx_bytes()
    xlsx_bytes = _make_xlsx_bytes()

    # Standard, WPS Office, legacy, ZIP, generic, empty, and custom vendor MIMEs all succeed on valid PPTX
    for pptx_mime in (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/wps-office.pptx",
        "application/vnd.ms-powerpoint",
        "application/zip",
        "application/octet-stream",
        "",
        "application/x-custom-office-slides",
    ):
        validate_file_payload(
            "FSE Chap 2 (4).pptx",
            pptx_bytes,
            2 * 1024 * 1024,
            SUPPORTED_EXTENSIONS,
            content_type=pptx_mime,
        )

    # Same flexible MIME + OOXML checks for DOCX and XLSX
    for docx_mime in (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/wps-office.docx",
        "application/msword",
        "application/octet-stream",
    ):
        validate_file_payload("syllabus.docx", docx_bytes, 2 * 1024 * 1024, SUPPORTED_EXTENSIONS, content_type=docx_mime)

    for xlsx_mime in (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/wps-office.xlsx",
        "application/vnd.ms-excel",
        "application/octet-stream",
    ):
        validate_file_payload("grades.xlsx", xlsx_bytes, 2 * 1024 * 1024, SUPPORTED_EXTENSIONS, content_type=xlsx_mime)

    # Plain ZIP without [Content_Types].xml rejected even with valid PPTX MIME
    plain_zip_buf = io.BytesIO()
    with zipfile.ZipFile(plain_zip_buf, "w") as zf:
        zf.writestr("hello.txt", "not an office presentation")
    with pytest.raises(StudyCompanionError, match=r"\[Content_Types\]\.xml"):
        validate_file_payload(
            "plain.pptx",
            plain_zip_buf.getvalue(),
            1024 * 1024,
            SUPPORTED_EXTENSIONS,
            content_type="application/wps-office.pptx",
        )

    # Cross-format spoofing (.docx renamed to .pptx) rejected because ppt/presentation.xml is missing
    with pytest.raises(StudyCompanionError, match="ppt/presentation.xml"):
        validate_file_payload(
            "disguised.pptx",
            docx_bytes,
            1024 * 1024,
            SUPPORTED_EXTENSIONS,
            content_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )

    # Truncated/corrupted PPTX rejected with helpful error
    with pytest.raises(StudyCompanionError, match="corrupted"):
        validate_file_payload(
            "truncated.pptx",
            pptx_bytes[: len(pptx_bytes) // 2],
            1024 * 1024,
            SUPPORTED_EXTENSIONS,
            content_type="application/wps-office.pptx",
        )

    # End-to-end RAG ingestion and citation with WPS Office MIME type
    pipeline = RagPipeline(multi_config, configure_models_on_init=False)
    results, chunks = pipeline.add_files_and_refresh(
        [("FSE Chap 2 (4).pptx", pptx_bytes, "application/wps-office.pptx")]
    )
    assert results[0].status == "indexed"
    assert chunks >= 2
    res, _ = pipeline.query("What does BFS use?", top_k=3)
    assert any(s.filename == "FSE Chap 2 (4).pptx" and s.page == "1" for s in res.sources)


def test_batch_upload_duplicate_avoidance_and_retrieval(multi_config: AppConfig):
    """Multi-file upload indexes all formats, skips duplicates, preserves citations, and queries cleanly."""
    pipeline = RagPipeline(multi_config, configure_models_on_init=False)
    docx_bytes = _make_docx_bytes()
    pptx_bytes = _make_pptx_bytes()
    xlsx_bytes = _make_xlsx_bytes()

    batch = [
        ("notes.pdf", _make_pdf_bytes("ASTU Central Library opens at 8:00 AM."), "application/pdf"),
        ("syllabus.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("slides.pptx", pptx_bytes, "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("readme.md", b"# Grading\nLate submissions lose 10% per day.", "text/markdown"),
        ("outline.txt", b"Algorithms course outline covers Big-O notation.", "text/plain"),
        ("schedule.csv", b"Day,Room\nMonday,B501\n", "text/csv"),
        ("grades.xlsx", xlsx_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        # Duplicate inside the same batch with a different filename
        ("slides_copy.pptx", pptx_bytes, "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        # Invalid file in batch should record error without blocking valid files
        ("bad.exe", b"MZ", "application/octet-stream"),
    ]

    results, total_chunks = pipeline.add_files_and_refresh(batch)
    statuses = {r.filename: r.status for r in results}

    for valid_name in ("notes.pdf", "syllabus.docx", "slides.pptx", "readme.md", "outline.txt", "schedule.csv", "grades.xlsx"):
        assert statuses[valid_name] == "indexed"
    assert statuses["slides_copy.pptx"] == "skipped_duplicate"
    assert statuses["bad.exe"] == "error"
    assert total_chunks >= 7
    assert len(pipeline.list_documents()) == 7

    # Re-uploading an already indexed file skips duplicate and avoids rebuild
    dup_results, chunks_after_dup = pipeline.add_files_and_refresh(
        [("syllabus.docx", docx_bytes, None)]
    )
    assert dup_results[0].status == "skipped_duplicate"
    assert chunks_after_dup == total_chunks

    # Query across uploaded formats preserves filenames & metadata
    query_res, _ = pipeline.query("Which room is the Monday lecture in?", top_k=5)
    assert query_res.answer
    assert len(query_res.sources) >= 1
    assert all(s.filename and s.file_type for s in query_res.sources)


def test_parentheses_spaces_hyphens_underscores_and_original_filename_citations(multi_config: AppConfig):
    """Files like 'FSE Chap 2 (4).pptx' upload cleanly and preserve original filenames in citations."""
    pipeline = RagPipeline(multi_config, configure_models_on_init=False)
    pptx_bytes = _make_pptx_bytes()

    batch = [
        ("FSE Chap 2 (4).pptx", pptx_bytes, "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
        ("Lecture-01_Notes (Summary).txt", b"Software engineering requirements elicitation uses interviews.", "text/plain"),
        ("Lab: Guide #2? (Draft).md", b"# Lab Guide\nUse pytest fixtures for unit testing.", "text/markdown"),
    ]
    results, _ = pipeline.add_files_and_refresh(batch)
    assert [r.status for r in results] == ["indexed", "indexed", "indexed"]
    assert [r.filename for r in results] == [
        "FSE Chap 2 (4).pptx",
        "Lecture-01_Notes (Summary).txt",
        "Lab: Guide #2? (Draft).md",
    ]

    listed_names = [d.filename for d in pipeline.list_documents()]
    assert "FSE Chap 2 (4).pptx" in listed_names
    assert "Lecture-01_Notes (Summary).txt" in listed_names
    # Original filename preserved even when stored file had ':' and '?' sanitized on disk
    assert "Lab: Guide #2? (Draft).md" in listed_names
    assert (multi_config.data_dir / "FSE Chap 2 (4).pptx").exists()
    assert (multi_config.data_dir / "Lab_ Guide _2_ (Draft).md").exists()

    res_pptx, _ = pipeline.query("What does BFS use in Graph Algorithms?", top_k=3)
    assert any(s.filename == "FSE Chap 2 (4).pptx" for s in res_pptx.sources)

    res_md, _ = pipeline.query("What should we use for unit testing in Lab Guide?", top_k=3)
    assert any(s.filename == "Lab: Guide #2? (Draft).md" for s in res_md.sources)
