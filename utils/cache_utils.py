"""Thread-safe LRU caching for extracted document text, AI responses, and user version counters."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from llama_index.core import Document


class BoundedTTLCache:
    """Thread-safe bounded LRU + TTL cache."""

    def __init__(self, max_items: int = 256, ttl_seconds: float = 1800.0) -> None:
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            ts, value = entry
            if (now - ts) > self.ttl_seconds:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (now, value)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def invalidate_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for k in keys:
                self._store.pop(k, None)
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class ExtractedDocumentCache:
    """
    Two-tier (in-memory LRU + disk JSON) cache for parsed document sections keyed by content SHA-256.

    Avoids re-parsing PDF/DOCX/PPTX/XLSX files across preview, study tools, and reprocessing.
    """

    def __init__(self, cache_dir: Path | None = None, max_memory_items: int = 64) -> None:
        self.cache_dir = cache_dir
        self._mem = BoundedTTLCache(max_items=max_memory_items, ttl_seconds=3600.0)

    def _disk_path(self, sha256_hash: str) -> Path | None:
        if self.cache_dir is None or not sha256_hash:
            return None
        return self.cache_dir / f"{sha256_hash}.json"

    def get(self, sha256_hash: str, display_filename: str) -> list[Document] | None:
        if not sha256_hash:
            return None
        cached = self._mem.get(sha256_hash)
        if cached is None:
            path = self._disk_path(sha256_hash)
            if path is not None and path.exists():
                try:
                    cached = json.loads(path.read_text(encoding="utf-8"))
                    self._mem.set(sha256_hash, cached)
                except (OSError, json.JSONDecodeError):
                    cached = None
        if not cached:
            return None

        docs: list[Document] = []
        for item in cached:
            meta = dict(item.get("metadata") or {})
            meta["file_name"] = display_filename
            docs.append(
                Document(
                    text=item.get("text", ""),
                    metadata=meta,
                    excluded_llm_metadata_keys=list(item.get("excluded_llm_metadata_keys") or []),
                    excluded_embed_metadata_keys=list(item.get("excluded_embed_metadata_keys") or []),
                )
            )
        return docs

    def put(self, sha256_hash: str, docs: list[Document]) -> None:
        if not sha256_hash or not docs:
            return
        serialized = [
            {
                "text": d.get_content(),
                "metadata": dict(d.metadata or {}),
                "excluded_llm_metadata_keys": list(d.excluded_llm_metadata_keys or []),
                "excluded_embed_metadata_keys": list(d.excluded_embed_metadata_keys or []),
            }
            for d in docs
        ]
        self._mem.set(sha256_hash, serialized)
        path = self._disk_path(sha256_hash)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(serialized), encoding="utf-8")
            except OSError:
                pass

    def invalidate(self, sha256_hash: str) -> None:
        if not sha256_hash:
            return
        self._mem.invalidate_prefix(sha256_hash)
        path = self._disk_path(sha256_hash)
        if path is not None and path.exists():
            try:
                path.unlink()
            except OSError:
                pass


def build_cache_key(*parts: Any) -> str:
    """Compute a deterministic SHA-256 cache key from arbitrary JSON-serializable parts."""
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# Global per-user data-version counter for instant cache invalidation on writes.
_USER_VERSION_LOCK = threading.RLock()
_USER_DATA_VERSIONS: dict[str, int] = {}


def get_user_data_version(user_id: str) -> int:
    with _USER_VERSION_LOCK:
        return _USER_DATA_VERSIONS.get(user_id, 0)


def bump_user_data_version(user_id: str) -> int:
    with _USER_VERSION_LOCK:
        next_v = _USER_DATA_VERSIONS.get(user_id, 0) + 1
        _USER_DATA_VERSIONS[user_id] = next_v
        return next_v
