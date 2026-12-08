"""Persistent ChromaDB vector store management for multi-format study documents."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

from config.settings import AppConfig
from rag.loaders import load_documents_for_file
from utils.error_utils import StudyCompanionError, format_friendly_api_error
from utils.file_utils import discover_supported_files, load_filename_map, sha256_file
from utils.logging_utils import APP_LOGGER_NAME

MANIFEST_FILENAME = "index_manifest.json"
logger = logging.getLogger(f"{APP_LOGGER_NAME}.store")

_STORE_LOCK = threading.RLock()
_CHROMA_CLIENTS: dict[Path, Any] = {}
_CHROMA_COLLECTIONS: dict[tuple[Path, str], Any] = {}
_VECTOR_INDEX_CACHE: dict[tuple[Path, str], VectorStoreIndex] = {}


def _get_chroma_client(chroma_dir: Path):
    resolved = chroma_dir.resolve()
    with _STORE_LOCK:
        client = _CHROMA_CLIENTS.get(resolved)
        if client is None:
            resolved.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(resolved),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            _CHROMA_CLIENTS[resolved] = client
        return client


def invalidate_chroma_caches(chroma_dir: Path, collection_name: str | None = None) -> None:
    """Invalidate cached ChromaDB clients/collections/indexes for a directory (e.g. on user deletion)."""
    resolved = chroma_dir.resolve()
    with _STORE_LOCK:
        if collection_name is None:
            _CHROMA_CLIENTS.pop(resolved, None)
            for key in [k for k in _CHROMA_COLLECTIONS if k[0] == resolved]:
                _CHROMA_COLLECTIONS.pop(key, None)
            for key in [k for k in _VECTOR_INDEX_CACHE if k[0] == resolved]:
                _VECTOR_INDEX_CACHE.pop(key, None)
        else:
            _CHROMA_COLLECTIONS.pop((resolved, collection_name), None)
            _VECTOR_INDEX_CACHE.pop((resolved, collection_name), None)


def validate_supported_files(
    data_dir: Path,
    allowed_extensions: tuple[str, ...],
) -> list[Path]:
    """Return sorted supported file paths in data_dir or raise StudyCompanionError if empty."""
    if not data_dir.exists():
        raise StudyCompanionError(
            f"Data directory not found at '{data_dir}'. Create it or upload study materials."
        )

    files = discover_supported_files(data_dir, allowed_extensions)
    if not files:
        exts = ", ".join(allowed_extensions)
        raise StudyCompanionError(
            f"No supported documents found in '{data_dir}'. Supported formats: {exts}."
        )
    return files


def compute_index_manifest(
    doc_files: list[Path],
    data_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
    embed_model: str,
) -> dict[str, Any]:
    """Compute a deterministic fingerprint of study files and indexing parameters."""
    filename_map = load_filename_map(data_dir)
    file_entries = [
        {
            "name": str(doc_path.relative_to(data_dir)),
            "original_name": filename_map.get(doc_path.name, doc_path.name),
            "size": doc_path.stat().st_size,
            "sha256": sha256_file(doc_path),
        }
        for doc_path in sorted(doc_files)
    ]
    return {
        "files": file_entries,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embed_model": embed_model,
    }


def manifests_match(manifest_path: Path, expected_manifest: dict[str, Any]) -> bool:
    """Return True if a saved manifest exists and matches expected_manifest."""
    if not manifest_path.exists():
        return False
    try:
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        return saved == expected_manifest
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read saved index manifest (%s); rebuilding index.", exc)
        return False


def get_chroma_chunk_count(chroma_dir: Path, collection_name: str) -> int:
    """Return the number of vectors currently stored in ChromaDB."""
    if not chroma_dir.exists():
        return 0
    try:
        collection = _open_chroma_collection(chroma_dir, collection_name)
        return int(collection.count())
    except Exception as exc:
        logger.warning("Could not read ChromaDB chunk count: %s", exc)
        return 0


def load_or_build_index(
    config: AppConfig,
    doc_files: list[Path],
    splitter: SentenceSplitter,
    force_rebuild: bool = False,
) -> tuple[VectorStoreIndex, bool]:
    """
    Reuse the persisted ChromaDB vector index if up to date, or build and persist a new one.

    Returns (index, reused_existing).
    """
    config.chroma_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.chroma_dir / MANIFEST_FILENAME
    current_manifest = compute_index_manifest(
        doc_files=doc_files,
        data_dir=config.data_dir,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        embed_model=config.embed_model,
    )

    try:
        chroma_client = chromadb.PersistentClient(
            path=str(config.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        chroma_collection = chroma_client.get_or_create_collection(config.collection_name)
    except Exception as exc:
        raise StudyCompanionError(
            f"Failed to initialize persistent ChromaDB storage at '{config.chroma_dir}': {exc}"
        ) from exc

    existing_count = chroma_collection.count()
    manifest_ok = manifests_match(manifest_path, current_manifest)

    if not force_rebuild and existing_count > 0 and manifest_ok:
        logger.info(
            "Reusing persisted ChromaDB index (%d stored chunk(s)) from '%s'.",
            existing_count,
            config.chroma_dir,
        )
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
        )
        return index, True

    if existing_count > 0:
        logger.info("Clearing stale ChromaDB collection before rebuilding index.")
        chroma_client.delete_collection(config.collection_name)
        chroma_collection = chroma_client.get_or_create_collection(config.collection_name)

    logger.info("Loading %d document(s) from '%s'...", len(doc_files), config.data_dir)
    filename_map = load_filename_map(config.data_dir)
    documents = []
    for path in sorted(doc_files):
        documents.extend(
            load_documents_for_file(path, original_filename=filename_map.get(path.name, path.name))
        )

    try:
        nodes = splitter.get_nodes_from_documents(documents)
    except Exception as exc:
        raise StudyCompanionError(f"Failed to split document text into chunks: {exc}") from exc

    logger.info("Split into %d chunk(s). Generating embeddings and persisting to ChromaDB...", len(nodes))
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    try:
        index = VectorStoreIndex(nodes, storage_context=storage_context)
    except Exception as exc:
        raise StudyCompanionError(format_friendly_api_error(exc, config.api_key)) from exc

    manifest_path.write_text(json.dumps(current_manifest, indent=2), encoding="utf-8")
    logger.info(
        "Index built and persisted to '%s' (%d chunk(s) stored).",
        config.chroma_dir,
        chroma_collection.count(),
    )
    return index, False


def _open_chroma_collection(chroma_dir: Path, collection_name: str):
    resolved = chroma_dir.resolve()
    key = (resolved, collection_name)
    with _STORE_LOCK:
        col = _CHROMA_COLLECTIONS.get(key)
        if col is not None:
            return col
        client = _get_chroma_client(resolved)
        col = client.get_or_create_collection(collection_name)
        _CHROMA_COLLECTIONS[key] = col
        return col


def load_existing_vector_index(chroma_dir: Path, collection_name: str) -> VectorStoreIndex | None:
    """Load or return a cached ChromaDB VectorStoreIndex if it contains at least one chunk."""
    if not chroma_dir.exists():
        return None
    resolved = chroma_dir.resolve()
    key = (resolved, collection_name)
    with _STORE_LOCK:
        cached = _VECTOR_INDEX_CACHE.get(key)
        if cached is not None:
            return cached
    try:
        collection = _open_chroma_collection(resolved, collection_name)
        if collection.count() == 0:
            return None
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            storage_context=storage_context,
        )
        with _STORE_LOCK:
            _VECTOR_INDEX_CACHE[key] = index
        return index
    except Exception as exc:
        logger.warning("Could not load existing ChromaDB index: %s", exc)
        return None


def upsert_document_nodes(
    chroma_dir: Path,
    collection_name: str,
    document_id: str,
    nodes: list[Any],
    api_key: str | None = None,
) -> tuple[VectorStoreIndex, int]:
    """Replace all vectors for `document_id` with `nodes` in ChromaDB and return (index, chunk_count)."""
    resolved = chroma_dir.resolve()
    key = (resolved, collection_name)
    try:
        collection = _open_chroma_collection(resolved, collection_name)
        collection.delete(where={"study_doc_id": document_id})
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        if collection.count() == 0:
            index = VectorStoreIndex(nodes, storage_context=storage_context)
        else:
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                storage_context=storage_context,
            )
            index.insert_nodes(nodes)
        with _STORE_LOCK:
            _VECTOR_INDEX_CACHE[key] = index
        return index, len(nodes)
    except Exception as exc:
        raise StudyCompanionError(format_friendly_api_error(exc, api_key)) from exc


def delete_document_vectors(chroma_dir: Path, collection_name: str, document_id: str) -> int:
    """Remove all indexed chunks belonging to `document_id` from ChromaDB. Returns remaining count."""
    if not chroma_dir.exists():
        return 0
    resolved = chroma_dir.resolve()
    try:
        collection = _open_chroma_collection(resolved, collection_name)
        collection.delete(where={"study_doc_id": document_id})
        remaining = int(collection.count())
        if remaining == 0:
            with _STORE_LOCK:
                _VECTOR_INDEX_CACHE.pop((resolved, collection_name), None)
        return remaining
    except Exception as exc:
        raise StudyCompanionError(f"Failed to remove document vectors from index: {exc}") from exc


def update_document_vector_metadata(
    chroma_dir: Path,
    collection_name: str,
    document_id: str,
    metadata_updates: dict[str, Any],
) -> int:
    """Update stored metadata on all ChromaDB chunks for `document_id` without re-embedding."""
    if not chroma_dir.exists():
        return 0
    resolved = chroma_dir.resolve()
    collection = _open_chroma_collection(resolved, collection_name)
    existing = collection.get(where={"study_doc_id": document_id}, include=["metadatas"])
    ids = existing.get("ids") or []
    metadatas = existing.get("metadatas") or []
    if not ids:
        return 0

    updated_metadatas: list[dict[str, Any]] = []
    for meta in metadatas:
        new_meta = dict(meta or {})
        for key, val in metadata_updates.items():
            if val is None or val == "":
                new_meta.pop(key, None)
            else:
                new_meta[key] = val

        raw_node_content = new_meta.get("_node_content")
        if isinstance(raw_node_content, str):
            try:
                parsed = json.loads(raw_node_content)
                if isinstance(parsed, dict) and isinstance(parsed.get("metadata"), dict):
                    inner_meta = dict(parsed["metadata"])
                    for key, val in metadata_updates.items():
                        if val is None or val == "":
                            inner_meta.pop(key, None)
                        else:
                            inner_meta[key] = val
                    parsed["metadata"] = inner_meta
                    new_meta["_node_content"] = json.dumps(parsed)
            except json.JSONDecodeError:
                pass
        updated_metadatas.append(new_meta)

    collection.update(ids=ids, metadatas=updated_metadatas)
    return len(ids)
