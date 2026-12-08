"""Extensible AI model provider abstraction separating Gemini/LLM calls from UI and services."""

from __future__ import annotations

import logging
import threading
from typing import Callable, Iterator, Protocol, runtime_checkable

from google.genai import types
from llama_index.core import Settings
from llama_index.llms.google_genai import GoogleGenAI

from config.settings import AppConfig
from rag.models import record_token_usage
from utils.error_utils import StudyCompanionError, format_friendly_api_error, retry_with_backoff
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.providers")


@runtime_checkable
class AIProvider(Protocol):
    """Protocol for pluggable conversational AI model providers."""

    provider_name: str
    model_name: str

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        model_override: str | None = None,
    ) -> str:
        """Generate a complete response string."""
        ...

    def stream(
        self,
        prompt: str,
        system_instruction: str | None = None,
        stop_event: threading.Event | None = None,
        model_override: str | None = None,
    ) -> Iterator[str]:
        """Yield incremental text chunks, honoring cooperative cancellation via stop_event."""
        ...


class GeminiProvider:
    """Google Gemini provider reusing initialized clients with retry, timeout, and streaming support."""

    provider_name = "gemini"

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.model_name = config.llm_model
        self._lock = threading.RLock()
        self._clients: dict[tuple[str, str], GoogleGenAI] = {}

    def _get_client(self, model: str, system_instruction: str | None = None) -> object:
        # Respect test-injected MockLLM or custom Settings.llm when running offline tests.
        global_llm = getattr(Settings, "llm", None)
        if global_llm is not None and "Mock" in type(global_llm).__name__:
            return global_llm

        if not system_instruction and model == self.config.llm_model and global_llm is not None:
            return global_llm

        key = (model, system_instruction or "")
        with self._lock:
            client = self._clients.get(key)
            if client is None:
                http_opts = types.HttpOptions(timeout=max(5000, self.config.llm_timeout_seconds * 1000))
                gen_cfg = (
                    types.GenerateContentConfig(system_instruction=system_instruction)
                    if system_instruction
                    else None
                )
                client = GoogleGenAI(
                    model=model,
                    api_key=self.config.api_key,
                    max_retries=3,
                    http_options=http_opts,
                    generation_config=gen_cfg,
                )
                self._clients[key] = client
            return client

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        model_override: str | None = None,
    ) -> str:
        target_model = (model_override or self.model_name).strip()
        client = self._get_client(target_model, system_instruction=system_instruction)
        try:
            response = retry_with_backoff(lambda: client.complete(prompt))
            text = str(getattr(response, "text", response)).strip()
            record_token_usage(prompt_text=prompt, completion_text=text)
            return text
        except StudyCompanionError:
            raise
        except Exception as exc:
            raise StudyCompanionError(format_friendly_api_error(exc, self.config.api_key)) from exc

    def stream(
        self,
        prompt: str,
        system_instruction: str | None = None,
        stop_event: threading.Event | None = None,
        model_override: str | None = None,
    ) -> Iterator[str]:
        target_model = (model_override or self.model_name).strip()
        client = self._get_client(target_model, system_instruction=system_instruction)

        try:
            if hasattr(client, "stream_complete") and "Mock" not in type(client).__name__:
                prev_len = 0
                full_text = ""
                for chunk in client.stream_complete(prompt):
                    if stop_event is not None and stop_event.is_set():
                        break
                    delta = getattr(chunk, "delta", None)
                    text_now = str(getattr(chunk, "text", "") or "")
                    if delta:
                        full_text += delta
                        yield delta
                    elif len(text_now) > prev_len:
                        piece = text_now[prev_len:]
                        prev_len = len(text_now)
                        full_text = text_now
                        yield piece
                record_token_usage(prompt_text=prompt, completion_text=full_text)
                return

            # Fallback for non-streaming/MockLLM clients: stream word/sentence chunks cleanly while checking stop_event.
            full_text = self.generate(prompt, system_instruction=system_instruction, model_override=model_override)
            for token in full_text.splitlines(keepends=True) or [full_text]:
                if stop_event is not None and stop_event.is_set():
                    break
                yield token
        except StudyCompanionError:
            raise
        except Exception as exc:
            raise StudyCompanionError(format_friendly_api_error(exc, self.config.api_key)) from exc


class ProviderRegistry:
    """Registry enabling alternative AI providers to be registered without rewriting services or UI."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[AppConfig], AIProvider]] = {
            "gemini": lambda cfg: GeminiProvider(cfg),
        }

    def register(self, name: str, factory: Callable[[AppConfig], AIProvider]) -> None:
        self._factories[name.strip().lower()] = factory

    def create(self, config: AppConfig, provider_name: str = "gemini") -> AIProvider:
        key = (provider_name or "gemini").strip().lower()
        factory = self._factories.get(key)
        if factory is None:
            raise StudyCompanionError(f"Unsupported AI provider '{provider_name}'.")
        return factory(config)


DEFAULT_PROVIDER_REGISTRY = ProviderRegistry()
