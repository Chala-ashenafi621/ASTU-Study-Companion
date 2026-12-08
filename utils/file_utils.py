"""Multi-format file validation, filename sanitization, listing, and hashing utilities."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from utils.error_utils import StudyCompanionError

UNSAFE_STEM_CHARS_RE = re.compile(r"[^\w\s.\-()\[\],&+']", flags=re.UNICODE)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
FILENAME_MAP_FILE = ".filename_map.json"
DEFAULT_ALLOWED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".pptx", ".csv", ".xlsx")

ALLOWED_MIME_TYPES_BY_EXT: dict[str, set[str]] = {
    ".pdf": {"", "application/pdf", "application/x-pdf", "application/octet-stream"},
    ".docx": {
        "",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/wps-office.docx",
        "application/kswps",
        "application/msword",
        "application/zip",
        "application/x-zip-compressed",
        "application/octet-stream",
    },
    ".pptx": {
        "",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/wps-office.pptx",
        "application/ksdps",
        "application/vnd.ms-powerpoint",
        "application/powerpoint",
        "application/x-mspowerpoint",
        "application/zip",
        "application/x-zip-compressed",
        "application/octet-stream",
    },
    ".xlsx": {
        "",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/wps-office.xlsx",
        "application/kset",
        "application/vnd.ms-excel",
        "application/zip",
        "application/x-zip-compressed",
        "application/octet-stream",
    },
    ".txt": {"", "text/plain", "application/octet-stream"},
    ".md": {"", "text/markdown", "text/x-markdown", "text/plain", "application/octet-stream"},
    ".csv": {
        "",
        "text/csv",
        "application/csv",
        "text/plain",
        "application/vnd.ms-excel",
        "application/octet-stream",
    },
}

PRIMARY_MIME_BY_EXT: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
}

OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
MAX_OOXML_COMPRESSION_RATIO = 120

INCOMPATIBLE_MIME_PREFIXES = ("image/", "audio/", "video/", "font/")
INCOMPATIBLE_MIME_TYPES = {
    "text/html",
    "application/javascript",
    "text/javascript",
    "application/x-msdownload",
    "application/x-dosexec",
    "application/x-executable",
    "application/x-sh",
}

OOXML_REQUIRED_PARTS: dict[str, tuple[str, str]] = {
    ".pptx": ("PowerPoint (.pptx)", "ppt/presentation.xml"),
    ".docx": ("Word (.docx)", "word/document.xml"),
    ".xlsx": ("Excel (.xlsx)", "xl/workbook.xml"),
}
MAX_OOXML_ENTRIES = 5000
MAX_OOXML_UNCOMPRESSED_BYTES = 200 * 1024 * 1024


@dataclass(frozen=True)
class DocumentInfo:
    """Metadata describing a stored study document."""

    filename: str
    file_type: str
    size_bytes: int
    modified_at: str


def validate_raw_filename(
    raw_filename: str | None,
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS,
) -> str:
    """Validate raw filename against emptiness, control chars, traversal, and bad extensions."""
    if not raw_filename or not raw_filename.strip():
        raise StudyCompanionError("Uploaded file is missing a filename.")

    if CONTROL_CHARS_RE.search(raw_filename):
        raise StudyCompanionError("Invalid filename: control characters are not allowed.")

    if "/" in raw_filename or "\\" in raw_filename or ".." in raw_filename:
        raise StudyCompanionError(
            "Invalid filename: path separators and traversal sequences are not allowed."
        )

    cleaned = raw_filename.strip()
    if cleaned.startswith("."):
        raise StudyCompanionError("Invalid filename: hidden dotfiles are not allowed.")

    path_obj = Path(cleaned)
    suffix = path_obj.suffix.lower()
    if suffix not in allowed_extensions:
        allowed = ", ".join(allowed_extensions)
        raise StudyCompanionError(
            f"Unsupported file type '{suffix or 'none'}'. Supported formats: {allowed}."
        )

    if not path_obj.stem.strip():
        raise StudyCompanionError("Uploaded file must have a non-empty name before its extension.")

    return cleaned


def sanitize_filename(
    raw_filename: str | None,
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS,
) -> str:
    """
    Validate and safely sanitize a filename for local storage.

    Preserves common characters such as spaces, parentheses, hyphens, and underscores,
    while replacing potentially unsafe punctuation with underscores.
    """
    cleaned = validate_raw_filename(raw_filename, allowed_extensions=allowed_extensions)
    path_obj = Path(cleaned)
    suffix = path_obj.suffix.lower()
    stem = path_obj.stem

    sanitized_stem = UNSAFE_STEM_CHARS_RE.sub("_", stem)
    sanitized_stem = re.sub(r"_{2,}", "_", sanitized_stem).strip(" .")
    if not sanitized_stem:
        sanitized_stem = "document"

    max_stem_len = max(1, 180 - len(suffix))
    sanitized_stem = sanitized_stem[:max_stem_len].rstrip(" .") or "document"
    return f"{sanitized_stem}{suffix}"


def sanitize_pdf_filename(
    raw_filename: str | None,
    allowed_extensions: tuple[str, ...] = (".pdf",),
) -> str:
    """Backward-compatible wrapper around sanitize_filename."""
    return sanitize_filename(raw_filename, allowed_extensions=allowed_extensions)


def _validate_mime_hint(filename: str, suffix: str, content_type: str | None) -> None:
    """Reject clearly incompatible MIME types without blocking valid office vendor MIME strings."""
    if content_type is None:
        return

    normalized_mime = content_type.split(";", 1)[0].strip().lower()
    if not normalized_mime:
        return

    if normalized_mime.startswith(INCOMPATIBLE_MIME_PREFIXES) or normalized_mime in INCOMPATIBLE_MIME_TYPES:
        raise StudyCompanionError(
            f"MIME type '{normalized_mime}' is not valid for '{filename}' ({suffix})."
        )

    # For text/PDF formats, keep standard MIME checks; for OOXML formats, allow unknown
    # compatible office vendor MIME strings (e.g. WPS/LibreOffice) and verify actual package content.
    if suffix not in OOXML_REQUIRED_PARTS:
        allowed_mimes = ALLOWED_MIME_TYPES_BY_EXT.get(suffix, {"", "application/octet-stream"})
        if normalized_mime not in allowed_mimes:
            raise StudyCompanionError(
                f"MIME type '{normalized_mime}' is not valid for '{filename}' ({suffix})."
            )


def _validate_ooxml_package(filename: str, suffix: str, payload: bytes) -> None:
    """Verify that .pptx, .docx, or .xlsx bytes form an intact, non-malicious OOXML ZIP package."""
    label, required_part = OOXML_REQUIRED_PARTS[suffix]

    if payload.startswith(OLE2_MAGIC):
        raise StudyCompanionError(
            f"'{filename}' appears to be an encrypted or legacy binary Office document. "
            f"Save an unencrypted {label} file and upload again."
        )

    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_OOXML_ENTRIES:
                raise StudyCompanionError(
                    f"'{filename}' contains too many archive entries ({len(infos)}) to process safely."
                )

            total_uncompressed = 0
            for info in infos:
                member_name = info.filename
                if member_name.startswith(("/", "\\")) or ".." in Path(member_name.replace("\\", "/")).parts:
                    raise StudyCompanionError(
                        f"'{filename}' contains an unsafe archive entry path ('{member_name}')."
                    )
                total_uncompressed += info.file_size

            if total_uncompressed > MAX_OOXML_UNCOMPRESSED_BYTES:
                raise StudyCompanionError(
                    f"'{filename}' expands beyond the safe 200 MB uncompressed archive limit."
                )

            if len(payload) > 0 and total_uncompressed > 10 * 1024 * 1024:
                ratio = total_uncompressed / len(payload)
                if ratio > MAX_OOXML_COMPRESSION_RATIO:
                    raise StudyCompanionError(
                        f"'{filename}' has an unsafe compression ratio and was rejected."
                    )

            bad_member = zf.testzip()
            if bad_member is not None:
                raise StudyCompanionError(
                    f"'{filename}' appears corrupted (CRC check failed on '{bad_member}')."
                )

            names_lower = {name.lower() for name in zf.namelist()}
    except StudyCompanionError:
        raise
    except RuntimeError as exc:
        if "encrypted" in str(exc).lower():
            raise StudyCompanionError(
                f"'{filename}' is password-protected/encrypted and cannot be processed."
            ) from exc
        raise StudyCompanionError(
            f"'{filename}' is corrupted or not a valid {label} OOXML package."
        ) from exc
    except (zipfile.BadZipFile, OSError) as exc:
        raise StudyCompanionError(
            f"'{filename}' is corrupted or not a valid {label} OOXML package."
        ) from exc

    if "[content_types].xml" not in names_lower:
        raise StudyCompanionError(
            f"'{filename}' is not a valid {label} OOXML document (missing [Content_Types].xml)."
        )

    if required_part not in names_lower:
        raise StudyCompanionError(
            f"'{filename}' is not a valid {label} document (missing {required_part})."
        )


def guess_mime_type(file_type: str) -> str:
    """Return a standard MIME type for a supported file extension."""
    return PRIMARY_MIME_BY_EXT.get(file_type.lower(), "application/octet-stream")


def validate_file_payload(
    filename: str,
    payload: bytes,
    max_size_bytes: int,
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS,
    content_type: str | None = None,
) -> None:
    """Validate non-empty payload, size limits, MIME hints, and actual file content."""
    suffix = Path(filename).suffix.lower()
    if suffix not in allowed_extensions:
        allowed = ", ".join(allowed_extensions)
        raise StudyCompanionError(
            f"Unsupported file type '{suffix or 'none'}'. Supported formats: {allowed}."
        )

    if not payload:
        raise StudyCompanionError(f"Uploaded file '{filename}' is empty (0 bytes).")

    if len(payload) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise StudyCompanionError(
            f"Uploaded file '{filename}' exceeds the {max_mb:.1f} MB size limit."
        )

    _validate_mime_hint(filename, suffix, content_type)

    if suffix == ".pdf":
        if payload.lstrip()[:5] != b"%PDF-":
            raise StudyCompanionError(f"'{filename}' does not appear to be a valid PDF document.")
    elif suffix in OOXML_REQUIRED_PARTS:
        _validate_ooxml_package(filename, suffix, payload)
    elif suffix in {".txt", ".md", ".csv"}:
        if b"\x00" in payload:
            raise StudyCompanionError(f"'{filename}' contains binary data and is not valid text.")
        decoded = decode_text_bytes(payload)
        if not decoded.strip():
            raise StudyCompanionError(f"Uploaded file '{filename}' contains no readable text.")


def validate_pdf_bytes(payload: bytes, max_size_bytes: int) -> None:
    """Backward-compatible PDF payload check."""
    validate_file_payload(
        filename="document.pdf",
        payload=payload,
        max_size_bytes=max_size_bytes,
        allowed_extensions=(".pdf",),
    )


def decode_text_bytes(payload: bytes) -> str:
    """Decode text bytes trying UTF-8 (with BOM handling) and falling back to Latin-1."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise StudyCompanionError("Unable to decode text file using UTF-8 or Latin-1.")


def sha256_bytes(payload: bytes) -> str:
    """Compute a SHA-256 hex digest for in-memory bytes."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute a SHA-256 hex digest for a file in 64 KB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def find_duplicate_document(
    data_dir: Path,
    payload_sha256: str,
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS,
) -> Path | None:
    """Return an existing file in data_dir with matching SHA-256 hash, if any."""
    for existing in discover_supported_files(data_dir, allowed_extensions):
        if sha256_file(existing) == payload_sha256:
            return existing
    return None


def discover_supported_files(
    data_dir: Path,
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS,
) -> list[Path]:
    """Return sorted file paths in data_dir matching allowed_extensions."""
    if not data_dir.exists():
        return []
    allowed_set = {ext.lower() for ext in allowed_extensions}
    return sorted(
        path
        for path in data_dir.iterdir()
        if path.is_file() and path.suffix.lower() in allowed_set
    )


def format_file_size(size_bytes: int) -> str:
    """Format byte counts into a student-friendly string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def load_filename_map(data_dir: Path) -> dict[str, str]:
    """Load stored_filename -> original_filename mapping from data_dir if present."""
    map_path = data_dir / FILENAME_MAP_FILE
    if not map_path.exists():
        return {}
    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def save_filename_map(data_dir: Path, mapping: dict[str, str]) -> None:
    """Persist stored_filename -> original_filename mapping in data_dir."""
    map_path = data_dir / FILENAME_MAP_FILE
    if not mapping:
        if map_path.exists():
            map_path.unlink()
        return
    map_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")


def list_supported_documents(
    data_dir: Path,
    allowed_extensions: tuple[str, ...] = DEFAULT_ALLOWED_EXTENSIONS,
) -> list[DocumentInfo]:
    """List supported study files stored in data_dir with type, size, and UTC timestamp."""
    filename_map = load_filename_map(data_dir)
    items: list[DocumentInfo] = []
    for path in discover_supported_files(data_dir, allowed_extensions):
        stat = path.stat()
        items.append(
            DocumentInfo(
                filename=filename_map.get(path.name, path.name),
                file_type=path.suffix.lower(),
                size_bytes=stat.st_size,
                modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            )
        )
    return items


def list_pdf_documents(data_dir: Path) -> list[DocumentInfo]:
    """Backward-compatible helper listing supported PDF documents."""
    return list_supported_documents(data_dir, allowed_extensions=(".pdf",))
