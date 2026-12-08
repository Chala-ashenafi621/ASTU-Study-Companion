"""Application settings loaded from environment variables, .env, or st.secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from utils.error_utils import StudyCompanionError

BASE_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = BASE_DIR / ".env"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBED_MODEL = "gemini-embedding-001"
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".pptx", ".csv", ".xlsx")


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration for ASTU Study Companion."""

    api_key: str = field(repr=False)
    data_dir: Path
    chroma_dir: Path
    collection_name: str
    llm_model: str
    embed_model: str
    chunk_size: int
    chunk_overlap: int
    similarity_top_k: int
    max_upload_size_bytes: int
    allowed_extensions: tuple[str, ...]
    log_level: str
    db_path: Path | None = None
    session_ttl_hours: int = 24
    reset_token_ttl_minutes: int = 15
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_user: str | None = None
    smtp_password: str | None = field(default=None, repr=False)
    smtp_from: str | None = None
    reset_outbox_dir: Path | None = None
    max_user_storage_bytes: int = 100 * 1024 * 1024
    max_user_documents: int = 100
    max_ai_calls_per_hour: int = 120
    admin_email: str | None = None
    fast_llm_model: str | None = None
    embed_batch_size: int = 32
    llm_timeout_seconds: int = 45
    max_context_chars: int = 12000
    min_relevance_score: float = 0.05
    enable_response_cache: bool = True

    def resolved_db_path(self) -> Path:
        """Return the SQLite database path, defaulting inside data_dir."""
        return self.db_path or (self.data_dir / "astu_companion.db")

    def resolved_reset_outbox_dir(self) -> Path:
        """Return the local dev mail outbox directory used when SMTP is unconfigured."""
        return self.reset_outbox_dir or (self.data_dir / ".mail_outbox")


def _get_secret_or_env(name: str, default: str | None = None) -> str | None:
    """Read a setting from environment variables first, falling back to st.secrets."""
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip() != "":
        return env_val.strip()

    try:
        import streamlit as st

        if name in st.secrets:
            secret_val = st.secrets[name]
            if secret_val is not None and str(secret_val).strip() != "":
                return str(secret_val).strip()
    except Exception:
        # Running outside Streamlit or without secrets.toml is expected in local/test runs.
        pass

    return default


def _parse_positive_int(name: str, raw: str | None, default: int, allow_zero: bool = False) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise StudyCompanionError(
            f"Invalid value for {name}: '{raw}'. Expected a whole number."
        ) from exc

    if allow_zero and value < 0:
        raise StudyCompanionError(f"{name} must be 0 or greater (got {value}).")
    if not allow_zero and value <= 0:
        raise StudyCompanionError(f"{name} must be greater than 0 (got {value}).")
    return value


def load_settings(
    data_dir: Path | None = None,
    chroma_dir: Path | None = None,
    chunk_size_override: int | None = None,
    chunk_overlap_override: int | None = None,
    top_k_override: int | None = None,
    env_file: Path | None = None,
) -> AppConfig:
    """Load project-root .env, resolve st.secrets fallback, validate parameters, and return AppConfig."""
    target_env = env_file if env_file is not None else ENV_FILE
    if target_env.exists():
        # Override only when an env var is unset or blank so explicit shell vars still win,
        # while an empty GOOGLE_API_KEY="" in the shell or edited .env never blocks loading.
        existing_google = (os.getenv("GOOGLE_API_KEY") or "").strip()
        existing_gemini = (os.getenv("GEMINI_API_KEY") or "").strip()
        should_override = (
            (not existing_google or existing_google == "your_google_api_key_here")
            and (not existing_gemini or existing_gemini == "your_google_api_key_here")
        )
        load_dotenv(dotenv_path=target_env, override=should_override)
    else:
        load_dotenv()

    api_key = (
        _get_secret_or_env("GOOGLE_API_KEY")
        or _get_secret_or_env("GEMINI_API_KEY")
        or ""
    ).strip()
    if not api_key or api_key == "your_google_api_key_here":
        raise StudyCompanionError(
            "Missing Gemini API key. Set GOOGLE_API_KEY (or GEMINI_API_KEY) in .env, "
            "your environment, or Streamlit Cloud Secrets."
        )

    chunk_size = (
        chunk_size_override
        if chunk_size_override is not None
        else _parse_positive_int("CHUNK_SIZE", _get_secret_or_env("CHUNK_SIZE"), 512)
    )
    chunk_overlap = (
        chunk_overlap_override
        if chunk_overlap_override is not None
        else _parse_positive_int("CHUNK_OVERLAP", _get_secret_or_env("CHUNK_OVERLAP"), 50, allow_zero=True)
    )
    similarity_top_k = (
        top_k_override
        if top_k_override is not None
        else _parse_positive_int("SIMILARITY_TOP_K", _get_secret_or_env("SIMILARITY_TOP_K"), 4)
    )
    max_upload_mb = _parse_positive_int(
        "MAX_UPLOAD_SIZE_MB", _get_secret_or_env("MAX_UPLOAD_SIZE_MB"), 10
    )

    if chunk_size <= 0:
        raise StudyCompanionError(f"CHUNK_SIZE must be greater than 0 (got {chunk_size}).")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise StudyCompanionError(
            f"CHUNK_OVERLAP must be between 0 and CHUNK_SIZE - 1 "
            f"(got overlap={chunk_overlap}, chunk_size={chunk_size})."
        )
    if similarity_top_k <= 0:
        raise StudyCompanionError(f"SIMILARITY_TOP_K must be greater than 0 (got {similarity_top_k}).")

    resolved_data_dir = data_dir or Path(_get_secret_or_env("DATA_DIR") or str(BASE_DIR / "data"))
    resolved_chroma_dir = chroma_dir or Path(
        _get_secret_or_env("CHROMA_PERSIST_DIR") or str(BASE_DIR / "chroma_db")
    )
    raw_db_path = _get_secret_or_env("DATABASE_PATH")
    resolved_db_path = Path(raw_db_path) if raw_db_path else (resolved_data_dir / "astu_companion.db")
    session_ttl_hours = _parse_positive_int(
        "SESSION_TTL_HOURS", _get_secret_or_env("SESSION_TTL_HOURS"), 24
    )
    reset_token_ttl_minutes = _parse_positive_int(
        "RESET_TOKEN_TTL_MINUTES", _get_secret_or_env("RESET_TOKEN_TTL_MINUTES"), 15
    )
    smtp_port = _parse_positive_int("SMTP_PORT", _get_secret_or_env("SMTP_PORT"), 587)
    raw_outbox = _get_secret_or_env("RESET_OUTBOX_DIR")
    resolved_outbox = Path(raw_outbox) if raw_outbox else (resolved_data_dir / ".mail_outbox")
    max_user_storage_mb = _parse_positive_int(
        "MAX_USER_STORAGE_MB", _get_secret_or_env("MAX_USER_STORAGE_MB"), 100
    )
    max_user_documents = _parse_positive_int(
        "MAX_USER_DOCUMENTS", _get_secret_or_env("MAX_USER_DOCUMENTS"), 100
    )
    max_ai_calls_per_hour = _parse_positive_int(
        "MAX_AI_CALLS_PER_HOUR", _get_secret_or_env("MAX_AI_CALLS_PER_HOUR"), 120
    )
    raw_admin_email = _get_secret_or_env("ADMIN_EMAIL")
    admin_email = raw_admin_email.strip().lower() if raw_admin_email else None
    fast_llm_model = _get_secret_or_env("GEMINI_FAST_MODEL")
    embed_batch_size = _parse_positive_int(
        "EMBED_BATCH_SIZE", _get_secret_or_env("EMBED_BATCH_SIZE"), 32
    )
    llm_timeout_seconds = _parse_positive_int(
        "LLM_TIMEOUT_SECONDS", _get_secret_or_env("LLM_TIMEOUT_SECONDS"), 45
    )
    max_context_chars = _parse_positive_int(
        "MAX_CONTEXT_CHARS", _get_secret_or_env("MAX_CONTEXT_CHARS"), 12000
    )
    raw_cache = (_get_secret_or_env("ENABLE_RESPONSE_CACHE", "true") or "true").lower()
    enable_response_cache = raw_cache not in {"0", "false", "no", "off"}

    return AppConfig(
        api_key=api_key,
        data_dir=resolved_data_dir,
        chroma_dir=resolved_chroma_dir,
        collection_name=_get_secret_or_env("CHROMA_COLLECTION_NAME", "astu_study_materials") or "astu_study_materials",
        llm_model=_get_secret_or_env("GEMINI_MODEL", DEFAULT_LLM_MODEL) or DEFAULT_LLM_MODEL,
        embed_model=_get_secret_or_env("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL) or DEFAULT_EMBED_MODEL,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        similarity_top_k=similarity_top_k,
        max_upload_size_bytes=max_upload_mb * 1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level=_get_secret_or_env("LOG_LEVEL", "INFO") or "INFO",
        db_path=resolved_db_path,
        session_ttl_hours=session_ttl_hours,
        reset_token_ttl_minutes=reset_token_ttl_minutes,
        smtp_host=_get_secret_or_env("SMTP_HOST"),
        smtp_port=smtp_port,
        smtp_user=_get_secret_or_env("SMTP_USER"),
        smtp_password=_get_secret_or_env("SMTP_PASSWORD"),
        smtp_from=_get_secret_or_env("SMTP_FROM"),
        reset_outbox_dir=resolved_outbox,
        max_user_storage_bytes=max_user_storage_mb * 1024 * 1024,
        max_user_documents=max_user_documents,
        max_ai_calls_per_hour=max_ai_calls_per_hour,
        admin_email=admin_email,
        fast_llm_model=fast_llm_model,
        embed_batch_size=embed_batch_size,
        llm_timeout_seconds=llm_timeout_seconds,
        max_context_chars=max_context_chars,
        enable_response_cache=enable_response_cache,
    )
