"""Structured logging configuration."""

from __future__ import annotations

import logging

APP_LOGGER_NAME = "astu_study_companion"


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure application logging while keeping noisy third-party loggers quiet."""
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )

    app_logger = logging.getLogger(APP_LOGGER_NAME)
    app_logger.setLevel(numeric_level)

    if numeric_level > logging.DEBUG:
        for noisy in ("httpx", "httpcore", "chromadb.telemetry", "google_genai"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    return app_logger
