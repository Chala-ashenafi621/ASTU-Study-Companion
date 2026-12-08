"""Tests for configuration loading (env + st.secrets) and shared utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.settings as settings_mod
from utils.error_utils import StudyCompanionError, format_friendly_api_error, redact_api_key
from utils.file_utils import format_file_size, sanitize_filename, validate_file_payload


def test_load_settings_validates_and_uses_env_and_st_secrets(monkeypatch, tmp_path: Path):
    missing_env = tmp_path / "nonexistent.env"
    monkeypatch.setattr(settings_mod, "load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(StudyCompanionError, match="Missing Gemini API key"):
        settings_mod.load_settings(data_dir=tmp_path, chroma_dir=tmp_path / "db", env_file=missing_env)

    # Verify st.secrets fallback works when env var is absent
    import streamlit as st

    monkeypatch.setattr(st, "secrets", {"GOOGLE_API_KEY": "secret-from-cloud", "CHUNK_SIZE": "256"})
    cfg = settings_mod.load_settings(data_dir=tmp_path, chroma_dir=tmp_path / "db", env_file=missing_env)
    assert cfg.api_key == "secret-from-cloud"
    assert "secret-from-cloud" not in repr(cfg)
    assert cfg.chunk_size == 256
    assert cfg.llm_model == "gemini-3.5-flash-lite"
    assert cfg.embed_model == "gemini-embedding-001"

    # Verify GEMINI_MODEL override via environment variable
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    with pytest.raises(StudyCompanionError, match="CHUNK_OVERLAP"):
        settings_mod.load_settings(data_dir=tmp_path, chroma_dir=tmp_path / "db", env_file=missing_env)

    monkeypatch.setenv("CHUNK_OVERLAP", "20")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "0")
    with pytest.raises(StudyCompanionError, match="MAX_UPLOAD_SIZE_MB"):
        settings_mod.load_settings(data_dir=tmp_path, chroma_dir=tmp_path / "db", env_file=missing_env)


def test_load_settings_reads_project_env_from_any_cwd(monkeypatch, tmp_path: Path):
    """Explicit .env path loads even when CWD differs or shell has an empty GOOGLE_API_KEY."""
    project_dir = tmp_path / "project"
    other_cwd = tmp_path / "elsewhere"
    project_dir.mkdir()
    other_cwd.mkdir()

    env_file = project_dir / ".env"
    env_file.write_text("GOOGLE_API_KEY=dotenv-loaded-key-999\n", encoding="utf-8")

    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(other_cwd)

    cfg = settings_mod.load_settings(data_dir=project_dir, chroma_dir=project_dir / "db", env_file=env_file)
    assert cfg.api_key == "dotenv-loaded-key-999"
    assert "dotenv-loaded-key-999" not in repr(cfg)


def test_file_validation_and_error_redaction():
    # Common characters (spaces, parentheses, hyphens, underscores) are preserved cleanly
    assert sanitize_filename("FSE Chap 2 (4).pptx") == "FSE Chap 2 (4).pptx"
    assert sanitize_filename("Lecture-01_Notes (Final).pdf") == "Lecture-01_Notes (Final).pdf"
    assert sanitize_filename("ASTU_CS-101 [Week 3], Notes.docx") == "ASTU_CS-101 [Week 3], Notes.docx"
    # Unusual punctuation is sanitized safely instead of rejecting valid documents
    assert sanitize_filename("Quiz: Part 1? (2).txt") == "Quiz_ Part 1_ (2).txt"

    # Path traversal, hidden dotfiles, control chars, and unsupported extensions remain blocked
    with pytest.raises(StudyCompanionError, match="missing a filename"):
        sanitize_filename("")
    with pytest.raises(StudyCompanionError, match="path separators"):
        sanitize_filename("../escape.pdf")
    with pytest.raises(StudyCompanionError, match="path separators"):
        sanitize_filename("folder/notes.pdf")
    with pytest.raises(StudyCompanionError, match="control characters"):
        sanitize_filename("bad\x00name.pdf")
    with pytest.raises(StudyCompanionError, match="hidden dotfiles"):
        sanitize_filename(".pdf")
    with pytest.raises(StudyCompanionError, match="Unsupported file type"):
        sanitize_filename("notes.exe")

    validate_file_payload("doc.pdf", b"%PDF-1.4 valid content", max_size_bytes=1024)
    with pytest.raises(StudyCompanionError, match="empty"):
        validate_file_payload("doc.pdf", b"", max_size_bytes=1024)
    with pytest.raises(StudyCompanionError, match="size limit"):
        validate_file_payload("doc.pdf", b"%PDF-1.4 " + b"x" * 2048, max_size_bytes=1024)
    with pytest.raises(StudyCompanionError, match="valid PDF"):
        validate_file_payload("doc.pdf", b"NOT_A_PDF", max_size_bytes=1024)

    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2.0 KB"

    redacted = redact_api_key("Failure with key=my-secret-key", "my-secret-key")
    assert "my-secret-key" not in redacted
    assert "[REDACTED]" in redacted
    assert "authentication failed" in format_friendly_api_error(Exception("401 API_KEY invalid")).lower()
    assert "not found or is unavailable" in format_friendly_api_error(Exception("404 NOT_FOUND")).lower()
    assert "rate limit" in format_friendly_api_error(Exception("429 RESOURCE_EXHAUSTED")).lower()
    assert "internet connection" in format_friendly_api_error(Exception("ConnectError")).lower()
