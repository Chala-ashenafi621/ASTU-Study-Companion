"""Domain error class, retry helper, and safe API error formatting."""

from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")


class StudyCompanionError(Exception):
    """User-facing domain error for configuration, file handling, or RAG failures."""


class ValidationError(StudyCompanionError):
    """Raised when user input, credentials, or uploaded files fail validation."""


class AuthenticationError(StudyCompanionError):
    """Raised when login, session verification, or password reset authentication fails."""


class AuthorizationError(StudyCompanionError):
    """Raised when a user attempts to access or modify another user's private resource."""


class UsageLimitError(StudyCompanionError):
    """Raised when a user exceeds configured storage, document count, or AI usage quotas."""


class AgentCancelledError(StudyCompanionError):
    """Raised when an ongoing AI Agent execution is cancelled by user request or timeout."""


def redact_api_key(message: str, api_key: str | None = None) -> str:
    """Replace an API key if it accidentally appears inside an exception message."""
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


def format_friendly_api_error(exc: Exception, api_key: str | None = None) -> str:
    """Translate common network, auth, and quota errors into actionable user messages."""
    message = redact_api_key(str(exc), api_key)
    lower = message.lower()

    if "api_key" in lower or "api key" in lower or "permission_denied" in lower or "401" in lower or "403" in lower:
        return (
            "Gemini API authentication failed. Please verify that GOOGLE_API_KEY is valid and active."
        )
    if "404" in lower or "not_found" in lower or "no longer available" in lower:
        return (
            "The configured Gemini model was not found or is unavailable. "
            "Check GEMINI_MODEL in .env or Secrets (default: gemini-3.5-flash-lite)."
        )
    if "429" in lower or "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower:
        return "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
    if "name resolution" in lower or "connecterror" in lower or "connection" in lower or "timed out" in lower:
        return "Could not reach the Gemini API. Please check your internet connection and try again."
    return f"An error occurred while communicating with Gemini: {message}"


def is_transient_api_error(exc: Exception) -> bool:
    """Return True for transient rate-limit, 5xx, timeout, or temporary connection failures."""
    lower = str(exc).lower()
    transient_markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "503",
        "502",
        "504",
        "unavailable",
        "timed out",
        "timeout",
        "connection reset",
        "temporarily",
    )
    return any(marker in lower for marker in transient_markers)


def retry_with_backoff(
    fn: Callable[[], T],
    retries: int = 2,
    base_delay_seconds: float = 0.5,
) -> T:
    """Retry a callable with bounded exponential backoff on transient API errors."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return fn()
        except StudyCompanionError:
            raise
        except Exception as exc:
            last_exc = exc
            if attempt >= retries or not is_transient_api_error(exc):
                raise
            time.sleep(base_delay_seconds * (2**attempt))
    assert last_exc is not None
    raise last_exc
