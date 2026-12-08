"""Modular LlamaIndex + ChromaDB + Gemini RAG package for ASTU Study Companion."""

from rag.loaders import load_documents_for_file, load_documents_from_directory
from rag.models import configure_models, create_splitter
from rag.pipeline import (
    QueryOptions,
    QueryResult,
    RagPipeline,
    RetrievedChunk,
    SourceCitation,
    UploadItemResult,
    answer_question,
    create_query_engine,
    extract_retrieved_chunks,
    extract_sources,
    query_index_with_options,
)
from rag.store import (
    MANIFEST_FILENAME,
    compute_index_manifest,
    get_chroma_chunk_count,
    load_or_build_index,
    manifests_match,
)

__all__ = [
    "MANIFEST_FILENAME",
    "QueryOptions",
    "QueryResult",
    "RagPipeline",
    "RetrievedChunk",
    "SourceCitation",
    "UploadItemResult",
    "answer_question",
    "compute_index_manifest",
    "configure_models",
    "create_query_engine",
    "create_splitter",
    "extract_retrieved_chunks",
    "extract_sources",
    "get_chroma_chunk_count",
    "load_documents_for_file",
    "load_documents_from_directory",
    "load_or_build_index",
    "manifests_match",
    "query_index_with_options",
]
