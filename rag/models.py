"""LLM, embedding model, client reuse, token tracking, and SentenceSplitter configuration."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from google.genai import types
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.llms.google_genai import GoogleGenAI

from config.prompts import GROUNDED_SYSTEM_PROMPT
from config.settings import AppConfig
from utils.error_utils import StudyCompanionError, format_friendly_api_error
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.models")

_MODEL_LOCK = threading.RLock()
_CACHED_FAST_LLM: tuple[str, object] | None = None
_CACHED_AGENT_LLM: tuple[str, object] | None = None


@dataclass
class TokenUsageStats:
    """Cumulative token and estimated cost statistics (in-process)."""

    total_calls: int = 0
    cache_hits: int = 0
    prompt_tokens_est: int = 0
    completion_tokens_est: int = 0
    estimated_cost_usd: float = 0.0


_USAGE_LOCK = threading.RLock()
_USAGE_STATS = TokenUsageStats()


def estimate_tokens(text: str) -> int:
    """Fast heuristic token count (~4 chars/token) when provider metadata is unavailable."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def record_token_usage(
    prompt_text: str = "",
    completion_text: str = "",
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cache_hit: bool = False,
) -> tuple[int, int]:
    """Record prompt/completion tokens and approximate USD cost ($0.10/1M in, $0.40/1M out)."""
    p_tok = prompt_tokens if prompt_tokens is not None else estimate_tokens(prompt_text)
    c_tok = completion_tokens if completion_tokens is not None else estimate_tokens(completion_text)
    cost = (p_tok * 0.10 + c_tok * 0.40) / 1_000_000.0
    with _USAGE_LOCK:
        _USAGE_STATS.total_calls += 1
        if cache_hit:
            _USAGE_STATS.cache_hits += 1
        else:
            _USAGE_STATS.prompt_tokens_est += p_tok
            _USAGE_STATS.completion_tokens_est += c_tok
            _USAGE_STATS.estimated_cost_usd += cost
    return p_tok, c_tok


def get_token_usage_stats() -> TokenUsageStats:
    """Return a snapshot of in-process LLM token and cost statistics."""
    with _USAGE_LOCK:
        return TokenUsageStats(
            total_calls=_USAGE_STATS.total_calls,
            cache_hits=_USAGE_STATS.cache_hits,
            prompt_tokens_est=_USAGE_STATS.prompt_tokens_est,
            completion_tokens_est=_USAGE_STATS.completion_tokens_est,
            estimated_cost_usd=round(_USAGE_STATS.estimated_cost_usd, 6),
        )


def reset_token_usage_stats() -> None:
    with _USAGE_LOCK:
        _USAGE_STATS.total_calls = 0
        _USAGE_STATS.cache_hits = 0
        _USAGE_STATS.prompt_tokens_est = 0
        _USAGE_STATS.completion_tokens_est = 0
        _USAGE_STATS.estimated_cost_usd = 0.0


def create_splitter(config: AppConfig) -> SentenceSplitter:
    """Create a SentenceSplitter with configured chunk_size and chunk_overlap."""
    return SentenceSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )


def configure_models(config: AppConfig) -> SentenceSplitter:
    """Configure LlamaIndex global Settings for Gemini LLM, batched embeddings, and SentenceSplitter."""
    global _CACHED_FAST_LLM, _CACHED_AGENT_LLM
    logger.info(
        "Configuring Gemini models (llm=%s, embed=%s, batch=%d, chunk_size=%d, chunk_overlap=%d).",
        config.llm_model,
        config.embed_model,
        config.embed_batch_size,
        config.chunk_size,
        config.chunk_overlap,
    )

    splitter = create_splitter(config)
    Settings.text_splitter = splitter
    http_opts = types.HttpOptions(timeout=max(5000, config.llm_timeout_seconds * 1000))

    try:
        Settings.llm = GoogleGenAI(
            model=config.llm_model,
            api_key=config.api_key,
            max_retries=3,
            http_options=http_opts,
            generation_config=types.GenerateContentConfig(
                system_instruction=GROUNDED_SYSTEM_PROMPT,
            ),
        )
        Settings.embed_model = GoogleGenAIEmbedding(
            model_name=config.embed_model,
            api_key=config.api_key,
            embed_batch_size=config.embed_batch_size,
            retries=3,
            timeout=config.llm_timeout_seconds,
        )
        with _MODEL_LOCK:
            _CACHED_FAST_LLM = None
            _CACHED_AGENT_LLM = None
    except Exception as exc:
        raise StudyCompanionError(format_friendly_api_error(exc, config.api_key)) from exc

    return splitter


def _get_configured_settings_llm():
    """Return Settings.llm only if explicitly configured, avoiding LlamaIndex's OpenAI fallback."""
    if getattr(Settings, "_llm", None) is None:
        return None
    return Settings.llm


def get_agent_llm(config: AppConfig):
    """Return a reusable Gemini LLM client suitable for LlamaIndex agent tool calling."""
    global _CACHED_AGENT_LLM
    primary = _get_configured_settings_llm()
    if primary is not None and (
        isinstance(primary, MockLLM)
        or "Mock" in type(primary).__name__
        or not isinstance(primary, GoogleGenAI)
    ):
        return primary

    with _MODEL_LOCK:
        if _CACHED_AGENT_LLM is not None and _CACHED_AGENT_LLM[0] == config.llm_model:
            return _CACHED_AGENT_LLM[1]
        http_opts = types.HttpOptions(timeout=max(5000, config.llm_timeout_seconds * 1000))
        client = GoogleGenAI(
            model=config.llm_model,
            api_key=config.api_key,
            max_retries=3,
            http_options=http_opts,
        )
        _CACHED_AGENT_LLM = (config.llm_model, client)
        return client


def get_fast_llm(config: AppConfig):
    """Return a lightweight reusable LLM client for query condensing/short tasks, falling back to Settings.llm."""
    global _CACHED_FAST_LLM
    primary = _get_configured_settings_llm()
    fast_name = (config.fast_llm_model or "").strip()
    if not fast_name or fast_name == config.llm_model:
        return primary
    if primary is not None and (isinstance(primary, MockLLM) or "Mock" in type(primary).__name__):
        return primary

    with _MODEL_LOCK:
        if _CACHED_FAST_LLM is not None and _CACHED_FAST_LLM[0] == fast_name:
            return _CACHED_FAST_LLM[1]
        http_opts = types.HttpOptions(timeout=max(5000, config.llm_timeout_seconds * 1000))
        client = GoogleGenAI(
            model=fast_name,
            api_key=config.api_key,
            max_retries=2,
            http_options=http_opts,
        )
        _CACHED_FAST_LLM = (fast_name, client)
        return client
