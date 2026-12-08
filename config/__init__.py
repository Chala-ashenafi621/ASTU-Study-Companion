"""Configuration and prompt templates for ASTU Study Companion."""

from config.prompts import (
    GROUNDED_QA_TEMPLATE,
    GROUNDED_REFINE_TEMPLATE,
    GROUNDED_SYSTEM_PROMPT,
    NOT_FOUND_MESSAGE,
)
from config.settings import AppConfig, load_settings

__all__ = [
    "AppConfig",
    "GROUNDED_QA_TEMPLATE",
    "GROUNDED_REFINE_TEMPLATE",
    "GROUNDED_SYSTEM_PROMPT",
    "NOT_FOUND_MESSAGE",
    "load_settings",
]
