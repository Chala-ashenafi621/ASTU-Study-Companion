"""Markdown and pure-Python multi-page PDF export utilities for answers, summaries, and study notes."""

from __future__ import annotations

import re
import textwrap
from typing import Any

UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "--",
    "\u2022": "*",
    "\u2192": "->",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2260": "!=",
    "\u00b7": "|",
}


def _to_latin1_safe(text: str) -> str:
    cleaned = text or ""
    for src, dst in UNICODE_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def format_sources_markdown(sources: list[dict[str, Any]] | None) -> str:
    """Format citation metadata dictionaries into Markdown bullet points."""
    if not sources:
        return ""
    lines = ["## Sources & Citations", ""]
    for idx, src in enumerate(sources, start=1):
        filename = src.get("filename") or src.get("file_name") or "Unknown source"
        page = src.get("page") or src.get("page_label")
        loc = f" ({page})" if page else ""
        course = f" — Course: {src['course_name']}" if src.get("course_name") else ""
        lines.append(f"{idx}. **{filename}**{loc}{course}")
    return "\n".join(lines)


def export_as_markdown(
    title: str,
    body: str,
    sources: list[dict[str, Any]] | None = None,
    metadata_lines: list[str] | None = None,
) -> bytes:
    """Build a well-formatted Markdown document with headings, metadata, and citations."""
    parts = [f"# {title.strip() or 'ASTU Study Companion Export'}", ""]
    if metadata_lines:
        for line in metadata_lines:
            if line.strip():
                parts.append(f"_{line.strip()}_  ")
        parts.append("")
    parts.append((body or "").strip())
    sources_md = format_sources_markdown(sources)
    if sources_md:
        parts.extend(["", sources_md])
    return ("\n".join(parts).strip() + "\n").encode("utf-8")


def export_as_pdf(
    title: str,
    body: str,
    sources: list[dict[str, Any]] | None = None,
    metadata_lines: list[str] | None = None,
) -> bytes:
    """Generate a valid multi-page PDF 1.4 document with headings, wrapped lines, and citations."""
    lines_spec: list[tuple[str, int, str]] = []  # (font_key F1/F2, font_size, text)

    lines_spec.append(("F2", 16, _to_latin1_safe(title.strip() or "ASTU Study Companion Export")))
    if metadata_lines:
        for m in metadata_lines:
            if m.strip():
                lines_spec.append(("F1", 9, _to_latin1_safe(m.strip())))
    lines_spec.append(("F1", 10, ""))

    full_body = (body or "").strip()
    sources_md = format_sources_markdown(sources)
    if sources_md:
        full_body = f"{full_body}\n\n{sources_md}" if full_body else sources_md

    for raw_line in full_body.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            lines_spec.append(("F1", 10, ""))
            continue
        if stripped.startswith("### "):
            heading = re.sub(r"\*\*(.+?)\*\*", r"\1", stripped[4:].strip())
            for w in textwrap.wrap(_to_latin1_safe(heading), width=75) or [""]:
                lines_spec.append(("F2", 11, w))
        elif stripped.startswith("## "):
            heading = re.sub(r"\*\*(.+?)\*\*", r"\1", stripped[3:].strip())
            lines_spec.append(("F1", 6, ""))
            for w in textwrap.wrap(_to_latin1_safe(heading), width=68) or [""]:
                lines_spec.append(("F2", 13, w))
        elif stripped.startswith("# "):
            heading = re.sub(r"\*\*(.+?)\*\*", r"\1", stripped[2:].strip())
            lines_spec.append(("F1", 6, ""))
            for w in textwrap.wrap(_to_latin1_safe(heading), width=62) or [""]:
                lines_spec.append(("F2", 14, w))
        else:
            clean_text = re.sub(r"\*\*(.+?)\*\*", r"\1", stripped)
            clean_text = re.sub(r"`(.+?)`", r"\1", clean_text)
            clean_text = re.sub(r"^[-*]\s+", "* ", clean_text)
            for w in textwrap.wrap(_to_latin1_safe(clean_text), width=86) or [""]:
                lines_spec.append(("F1", 10, w))

    # Paginate into A4 pages (595 x 842 pt)
    page_height = 842
    top_y = 790
    bottom_y = 52
    pages: list[list[tuple[str, int, int, str]]] = []
    current_page: list[tuple[str, int, int, str]] = []
    y = top_y

    for font, size, txt in lines_spec:
        leading = size + 5 if size >= 12 else (8 if not txt else 14)
        if y - leading < bottom_y:
            pages.append(current_page)
            current_page = []
            y = top_y
        if txt:
            current_page.append((font, size, y, txt))
        y -= leading
    if current_page or not pages:
        pages.append(current_page)

    # Build PDF objects: 1=Catalog, 2=Pages, 3=F1 Helvetica, 4=F2 Helvetica-Bold, then Page+Stream pairs
    objects: list[bytes] = []
    # Reserve indices 1..4
    objects.append(b"")  # 1 Catalog placeholder
    objects.append(b"")  # 2 Pages placeholder
    objects.append(b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> endobj\n")
    objects.append(b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >> endobj\n")

    page_obj_ids: list[int] = []
    for page_items in pages:
        stream_cmds = ["BT"]
        for font, size, ypos, txt in page_items:
            stream_cmds.append(f"/{font} {size} Tf 1 0 0 1 50 {ypos} Tm ({_pdf_escape(txt)}) Tj")
        stream_cmds.append("ET")
        stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1")

        page_id = len(objects) + 1
        content_id = len(objects) + 2
        page_obj_ids.append(page_id)

        objects.append(
            f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 595 {page_height}] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >> endobj\n".encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("ascii")
            + stream_bytes
            + b"endstream endobj\n"
        )

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects[0] = b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    objects[1] = f"2 0 obj << /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >> endobj\n".encode("ascii")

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
