"""Multi-format document loaders converting educational files into LlamaIndex Documents."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from llama_index.core import Document
from llama_index.readers.file import MarkdownReader, PDFReader
from pptx import Presentation
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from utils.error_utils import StudyCompanionError
from utils.file_utils import (
    DEFAULT_ALLOWED_EXTENSIONS,
    decode_text_bytes,
    discover_supported_files,
    load_filename_map,
)
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.loaders")
TABULAR_ROWS_PER_DOC = 50
INTERNAL_METADATA_KEYS = [
    "file_path",
    "stored_file_name",
    "user_id",
    "document_id",
    "study_doc_id",
    "course_id",
    "uploaded_at",
    "total_pages",
    "file_type",
    "slide_number",
    "semester",
    "subject",
    "topic",
]


def _normalize_document(
    doc: Document,
    file_path: Path,
    file_type: str,
    page_label: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> Document:
    """Attach consistent metadata across all ingested document formats."""
    metadata: dict[str, Any] = {
        "file_name": file_path.name,
        "file_path": str(file_path),
        "file_type": file_type,
    }
    if page_label is not None:
        metadata["page_label"] = str(page_label)
    if extra_meta:
        metadata.update(extra_meta)

    return Document(
        text=doc.get_content(),
        metadata=metadata,
        excluded_llm_metadata_keys=list(INTERNAL_METADATA_KEYS),
        excluded_embed_metadata_keys=list(INTERNAL_METADATA_KEYS),
    )


def _load_pdf(file_path: Path) -> list[Document]:
    try:
        pdf_reader = PdfReader(str(file_path))
    except PdfReadError as exc:
        raise StudyCompanionError(
            f"'{file_path.name}' appears to be corrupted or is not a readable PDF ({exc})."
        ) from exc

    if pdf_reader.is_encrypted:
        raise StudyCompanionError(
            f"'{file_path.name}' is password-protected/encrypted and cannot be processed."
        )

    total_pages = len(pdf_reader.pages)
    reader = PDFReader()
    raw_docs = reader.load_data(file=file_path)
    normalized: list[Document] = []
    for idx, doc in enumerate(raw_docs, start=1):
        if not doc.get_content().strip():
            continue
        page = (doc.metadata or {}).get("page_label") or str(idx)
        normalized.append(
            _normalize_document(
                doc,
                file_path,
                ".pdf",
                page_label=str(page),
                extra_meta={"total_pages": total_pages},
            )
        )
    return normalized


def _format_docx_paragraph(para: Paragraph) -> str | None:
    text = para.text.strip()
    if not text:
        return None
    style_name = (para.style.name if para.style else "") or ""
    lower_style = style_name.lower()
    if lower_style == "title":
        return f"# {text}"
    if lower_style.startswith("heading"):
        digits = "".join(ch for ch in style_name if ch.isdigit())
        level = min(max(int(digits), 1), 6) if digits else 2
        return f"{'#' * level} {text}"
    return text


def _format_docx_table(table: Table) -> str | None:
    rows_text: list[str] = []
    headers: list[str] = []
    for r_idx, row in enumerate(table.rows):
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        if not any(cells):
            continue
        if r_idx == 0:
            headers = cells
            rows_text.append("Table Columns: " + " | ".join(cells))
        elif headers and len(headers) == len(cells):
            pairs = [f"{h or f'Col{i+1}'}: {v}" for i, (h, v) in enumerate(zip(headers, cells)) if v]
            if pairs:
                rows_text.append("Row: " + " | ".join(pairs))
        else:
            rows_text.append(" | ".join(c for c in cells if c))
    return "\n".join(rows_text) if rows_text else None


def _load_docx(file_path: Path) -> list[Document]:
    doc = DocxDocument(str(file_path))
    blocks: list[str] = []
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            formatted = _format_docx_paragraph(Paragraph(child, doc))
            if formatted:
                blocks.append(formatted)
        elif isinstance(child, CT_Tbl):
            formatted_tbl = _format_docx_table(Table(child, doc))
            if formatted_tbl:
                blocks.append(formatted_tbl)

    content = "\n\n".join(blocks).strip()
    if not content:
        return []
    return [_normalize_document(Document(text=content), file_path, ".docx")]


def _load_pptx(file_path: Path) -> list[Document]:
    prs = Presentation(str(file_path))
    docs: list[Document] = []
    for slide_num, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        slide_title = ""
        if slide.shapes.title and slide.shapes.title.text:
            slide_title = slide.shapes.title.text.strip()
            if slide_title:
                parts.append(f"# Slide {slide_num}: {slide_title}")

        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                lines = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
                if lines:
                    parts.append("\n".join(lines))
            if shape.has_table:
                tbl_rows = []
                for row in shape.table.rows:
                    cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                    if any(cells):
                        tbl_rows.append(" | ".join(cells))
                if tbl_rows:
                    parts.append("Table:\n" + "\n".join(tbl_rows))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Speaker Notes: {notes}")

        slide_text = "\n\n".join(parts).strip()
        if not slide_text:
            continue

        docs.append(
            _normalize_document(
                Document(text=slide_text),
                file_path,
                ".pptx",
                page_label=str(slide_num),
                extra_meta={"slide_number": slide_num, "slide_title": slide_title},
            )
        )
    return docs


def _load_markdown(file_path: Path) -> list[Document]:
    reader = MarkdownReader()
    tups = reader.parse_tups(str(file_path))
    docs: list[Document] = []
    for header, text in tups:
        cleaned_text = text.strip()
        if header and cleaned_text:
            section_text = f"{header.strip()}\n{cleaned_text}"
        elif header:
            section_text = header.strip()
        else:
            section_text = cleaned_text

        if not section_text:
            continue

        extra = {"section_heading": header.strip()} if header else None
        section_label = header.strip().lstrip("#").strip() if header else None
        docs.append(
            _normalize_document(
                Document(text=section_text),
                file_path,
                ".md",
                page_label=section_label,
                extra_meta=extra,
            )
        )

    if not docs:
        fallback = decode_text_bytes(file_path.read_bytes()).strip()
        if fallback:
            docs.append(_normalize_document(Document(text=fallback), file_path, ".md"))
    return docs


def _load_text(file_path: Path) -> list[Document]:
    content = decode_text_bytes(file_path.read_bytes()).strip()
    if not content:
        return []
    return [_normalize_document(Document(text=content), file_path, ".txt")]


def _dataframe_to_documents(
    df: pd.DataFrame,
    file_path: Path,
    file_type: str,
    sheet_name: str | None = None,
) -> list[Document]:
    cleaned = df.dropna(how="all").fillna("")
    if cleaned.empty or len(cleaned.columns) == 0:
        return []

    headers = [str(col).strip() or f"Column_{idx + 1}" for idx, col in enumerate(cleaned.columns)]
    header_banner = (
        f"Sheet: {sheet_name}\n" if sheet_name else ""
    ) + f"Columns ({len(headers)}): {', '.join(headers)} | Total rows: {len(cleaned)}"

    formatted_rows: list[str] = []
    for row_num, (_, row) in enumerate(cleaned.iterrows(), start=1):
        pairs = [f"{col}: {str(val).strip()}" for col, val in zip(headers, row.tolist()) if str(val).strip() != ""]
        if pairs:
            formatted_rows.append(f"Row {row_num} | " + " | ".join(pairs))

    if not formatted_rows:
        return []

    docs: list[Document] = []
    for start in range(0, len(formatted_rows), TABULAR_ROWS_PER_DOC):
        batch = formatted_rows[start : start + TABULAR_ROWS_PER_DOC]
        text = header_banner + "\n" + "\n".join(batch)
        page_label = f"Sheet: {sheet_name}" if sheet_name else None
        extra = {"sheet_name": sheet_name} if sheet_name else None
        docs.append(
            _normalize_document(
                Document(text=text),
                file_path,
                file_type,
                page_label=page_label,
                extra_meta=extra,
            )
        )
    return docs


def _load_csv(file_path: Path) -> list[Document]:
    raw_text = decode_text_bytes(file_path.read_bytes())
    if not raw_text.strip():
        return []
    try:
        df = pd.read_csv(io.StringIO(raw_text))
    except pd.errors.EmptyDataError:
        return []
    return _dataframe_to_documents(df, file_path, ".csv")


def _load_xlsx(file_path: Path) -> list[Document]:
    sheets = pd.read_excel(file_path, sheet_name=None, engine="openpyxl")
    docs: list[Document] = []
    for sheet_name, df in sheets.items():
        docs.extend(_dataframe_to_documents(df, file_path, ".xlsx", sheet_name=str(sheet_name)))
    return docs


LOADERS_BY_EXTENSION = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".pptx": _load_pptx,
    ".md": _load_markdown,
    ".txt": _load_text,
    ".csv": _load_csv,
    ".xlsx": _load_xlsx,
}


def extract_document_structure_summary(docs: list[Document], file_type: str) -> dict[str, Any]:
    """Summarize page, slide, or sheet counts and human-readable location info from parsed Documents."""
    suffix = file_type.lower()
    if suffix == ".pdf":
        total_pages = next(
            (d.metadata.get("total_pages") for d in docs if d.metadata.get("total_pages")),
            len(docs),
        )
        return {
            "page_count": int(total_pages),
            "slide_count": None,
            "sheet_count": None,
            "page_info": f"{int(total_pages)} page(s)",
        }
    if suffix == ".pptx":
        slides = {d.metadata.get("slide_number") for d in docs if d.metadata.get("slide_number") is not None}
        count = len(slides) if slides else len(docs)
        return {
            "page_count": None,
            "slide_count": int(count),
            "sheet_count": None,
            "page_info": f"{int(count)} slide(s)",
        }
    if suffix == ".xlsx":
        sheets = []
        for d in docs:
            name = d.metadata.get("sheet_name")
            if name and name not in sheets:
                sheets.append(str(name))
        count = len(sheets) if sheets else len(docs)
        return {
            "page_count": None,
            "slide_count": None,
            "sheet_count": int(count),
            "page_info": f"{int(count)} sheet(s)" + (f" ({', '.join(sheets[:3])})" if sheets else ""),
        }
    if suffix == ".md":
        return {
            "page_count": None,
            "slide_count": None,
            "sheet_count": None,
            "page_info": f"{len(docs)} section(s)",
        }
    return {
        "page_count": None,
        "slide_count": None,
        "sheet_count": None,
        "page_info": f"{len(docs)} section(s)",
    }


def load_documents_for_file(
    file_path: Path,
    original_filename: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> list[Document]:
    """Load a single supported file into normalized LlamaIndex Documents."""
    display_name = original_filename or file_path.name
    suffix = file_path.suffix.lower()
    loader = LOADERS_BY_EXTENSION.get(suffix)
    if loader is None:
        raise StudyCompanionError(f"Unsupported file format '{suffix}' for '{display_name}'.")

    try:
        docs = loader(file_path)
    except StudyCompanionError:
        raise
    except Exception as exc:
        raise StudyCompanionError(f"Failed to read '{display_name}': {exc}") from exc

    non_empty = [d for d in docs if d.get_content().strip()]
    if not non_empty:
        raise StudyCompanionError(
            f"No readable text could be extracted from '{display_name}'. "
            "Ensure the file is not empty or image-only."
        )

    for doc in non_empty:
        doc.metadata["file_name"] = display_name
        if display_name != file_path.name:
            doc.metadata["stored_file_name"] = file_path.name
        if extra_metadata:
            for key, value in extra_metadata.items():
                if value is not None and value != "":
                    doc.metadata[key] = value
        doc.excluded_llm_metadata_keys = list(
            dict.fromkeys([*(doc.excluded_llm_metadata_keys or []), *INTERNAL_METADATA_KEYS])
        )
        doc.excluded_embed_metadata_keys = list(
            dict.fromkeys([*(doc.excluded_embed_metadata_keys or []), *INTERNAL_METADATA_KEYS])
        )
    return non_empty


def load_documents_from_directory(
    data_dir: Path,
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS,
) -> list[Document]:
    """Load all supported documents in data_dir into normalized LlamaIndex Documents."""
    files = discover_supported_files(data_dir, allowed_extensions)
    if not files:
        raise StudyCompanionError(f"No supported documents found in '{data_dir}'.")

    filename_map = load_filename_map(data_dir)
    all_docs: list[Document] = []
    for path in files:
        display_name = filename_map.get(path.name, path.name)
        logger.info("Ingesting '%s' (%s)...", display_name, path.suffix.lower())
        all_docs.extend(load_documents_for_file(path, original_filename=display_name))
    return all_docs
