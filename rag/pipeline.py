"""RAG query orchestration, source citation extraction, and multi-format pipeline manager."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from llama_index.core import QueryBundle, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.vector_stores import FilterCondition, FilterOperator, MetadataFilter, MetadataFilters

from config.prompts import (
    CONDENSE_FOLLOWUP_PROMPT,
    DEFAULT_ANSWER_STYLE,
    GROUNDED_QA_TEMPLATE,
    GROUNDED_REFINE_TEMPLATE,
    NOT_FOUND_MESSAGE,
    build_qa_template,
)
from config.settings import AppConfig
from rag.loaders import load_documents_for_file
from rag.models import configure_models, create_splitter, estimate_tokens, record_token_usage
from rag.store import get_chroma_chunk_count, load_or_build_index
from utils.error_utils import StudyCompanionError, format_friendly_api_error, retry_with_backoff
from utils.file_utils import (
    DocumentInfo,
    discover_supported_files,
    find_duplicate_document,
    list_supported_documents,
    load_filename_map,
    sanitize_filename,
    save_filename_map,
    sha256_bytes,
    validate_file_payload,
    validate_raw_filename,
)
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.pipeline")


@dataclass(frozen=True)
class SourceCitation:
    """Deduplicated metadata describing a retrieved document source."""

    filename: str
    page: str | None = None
    score: float | None = None
    file_type: str | None = None
    document_id: str | None = None
    course_name: str | None = None
    section: str | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """Detailed retrieved chunk used for UI source expanders, debug view, and evaluation."""

    rank: int
    filename: str
    page: str | None
    score: float | None
    text: str
    file_type: str | None = None
    document_id: str | None = None
    course_name: str | None = None
    section: str | None = None


@dataclass(frozen=True)
class QueryResult:
    """Structured RAG or AI Agent response with grounded answer, source citations, and tool activity."""

    answer: str
    sources: list[SourceCitation]
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    sources_summary: str = ""
    answer_style: str = DEFAULT_ANSWER_STYLE
    condensed_query: str | None = None
    insufficient_context: bool = False
    latency_ms: float = 0.0
    tokens_estimated: int = 0
    cache_hit: bool = False
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    reasoning_summary: str = ""


@dataclass(frozen=True)
class QueryOptions:
    """Configurable options for source-scoped, style-aware, multi-turn academic Q&A."""

    top_k: int | None = None
    answer_style: str = DEFAULT_ANSWER_STYLE
    user_id: str | None = None
    course_id: str | None = None
    document_ids: list[str] | None = None
    compare_documents: bool = False
    conversation_history: list[dict[str, str]] | None = None
    follow_up_action: str | None = None
    max_context_chars: int = 12000


@dataclass(frozen=True)
class UploadItemResult:
    """Per-file outcome from a single or batch document upload."""

    filename: str
    status: str  # "indexed", "updated", "skipped_duplicate", "error"
    message: str


def create_query_engine(
    index: VectorStoreIndex,
    similarity_top_k: int,
    filters: MetadataFilters | None = None,
    qa_template: Any = None,
):
    """Create a grounded LlamaIndex query engine over the vector index."""
    return index.as_query_engine(
        similarity_top_k=similarity_top_k,
        filters=filters,
        text_qa_template=qa_template or GROUNDED_QA_TEMPLATE,
        refine_template=GROUNDED_REFINE_TEMPLATE,
    )


def _extract_node_meta(
    node_with_score: Any,
) -> tuple[str, str | None, float | None, str, str | None, str | None, str | None, str | None]:
    node = getattr(node_with_score, "node", node_with_score)
    metadata = getattr(node, "metadata", None) or {}

    filename = metadata.get("file_name")
    if not filename and metadata.get("file_path"):
        filename = Path(str(metadata["file_path"])).name
    filename_str = str(filename) if filename else "Unknown source"

    raw_type = metadata.get("file_type")
    if not raw_type and filename_str != "Unknown source":
        raw_type = Path(filename_str).suffix.lower() or None
    file_type = str(raw_type) if raw_type else None

    raw_page = (
        metadata.get("page_label")
        or metadata.get("slide_number")
        or metadata.get("page_number")
        or metadata.get("page")
        or metadata.get("section_heading")
        or metadata.get("sheet_name")
    )
    page = str(raw_page) if raw_page not in (None, "") else None

    raw_score = getattr(node_with_score, "score", None)
    score = float(raw_score) if isinstance(raw_score, (int, float)) else None

    raw_doc_id = metadata.get("study_doc_id") or metadata.get("document_id")
    document_id = str(raw_doc_id) if raw_doc_id and str(raw_doc_id) != "None" else None
    course_name = str(metadata["course_name"]) if metadata.get("course_name") else None
    section = (
        str(metadata.get("section_heading") or metadata.get("slide_title") or metadata.get("sheet_name"))
        if (metadata.get("section_heading") or metadata.get("slide_title") or metadata.get("sheet_name"))
        else None
    )

    text = node.get_content() if hasattr(node, "get_content") else str(getattr(node, "text", ""))
    return filename_str, page, score, text.strip(), file_type, document_id, course_name, section


def extract_retrieved_chunks(source_nodes: list[Any] | None) -> list[RetrievedChunk]:
    """Convert retrieved NodeWithScore items into ordered RetrievedChunk objects."""
    if not source_nodes:
        return []

    chunks: list[RetrievedChunk] = []
    for idx, node_with_score in enumerate(source_nodes, start=1):
        filename, page, score, text, file_type, document_id, course_name, section = _extract_node_meta(
            node_with_score
        )
        chunks.append(
            RetrievedChunk(
                rank=idx,
                filename=filename,
                page=page,
                score=score,
                text=text,
                file_type=file_type,
                document_id=document_id,
                course_name=course_name,
                section=section,
            )
        )
    return chunks


def extract_sources(source_nodes: list[Any] | None) -> list[SourceCitation]:
    """Extract and deduplicate filename, page/slide, type, and highest score from retrieved nodes."""
    if not source_nodes:
        return []

    citations_by_key: dict[tuple[str, str | None], SourceCitation] = {}
    for node_with_score in source_nodes:
        filename, page, score, _, file_type, document_id, course_name, section = _extract_node_meta(
            node_with_score
        )
        key = (filename, page)
        existing = citations_by_key.get(key)
        if existing is None or (
            score is not None and (existing.score is None or score > existing.score)
        ):
            citations_by_key[key] = SourceCitation(
                filename=filename,
                page=page,
                score=score,
                file_type=file_type,
                document_id=document_id,
                course_name=course_name,
                section=section,
            )

    return list(citations_by_key.values())


def _format_citation_loc(page: str | None, file_type: str | None) -> str:
    if not page:
        return ""
    if file_type == ".pptx":
        return f"Slide {page}"
    if file_type == ".xlsx" and page.startswith("Sheet:"):
        return page
    if file_type == ".pdf":
        return f"Page {page}"
    return f"Section {page}"


def build_sources_summary(sources: list[SourceCitation]) -> str:
    """Create a concise human-readable summary of all retrieved sources used for an answer."""
    if not sources:
        return "No supporting sources were retrieved from the selected materials."

    grouped: dict[str, list[str]] = {}
    for src in sources:
        locs = grouped.setdefault(src.filename, [])
        loc = _format_citation_loc(src.page, src.file_type)
        if loc and loc not in locs:
            locs.append(loc)

    parts = []
    for filename, locs in grouped.items():
        parts.append(f"{filename} ({', '.join(locs)})" if locs else filename)
    return f"Consulted {len(grouped)} document(s): " + "; ".join(parts)


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "tell",
    "that", "the", "this", "to", "what", "when", "where", "which", "who", "why",
    "with", "explain", "describe", "give", "example", "examples", "please",
}


def _tokenize_for_ranking(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


def build_metadata_filters(
    user_id: str | None = None,
    course_id: str | None = None,
    document_ids: list[str] | None = None,
) -> MetadataFilters | None:
    """Construct LlamaIndex MetadataFilters for user, course, and document scoping."""
    filters: list[MetadataFilter] = []
    if user_id:
        filters.append(MetadataFilter(key="user_id", value=user_id, operator=FilterOperator.EQ))
    if course_id:
        filters.append(MetadataFilter(key="course_id", value=course_id, operator=FilterOperator.EQ))
    if document_ids:
        clean_ids = [d for d in document_ids if d]
        if len(clean_ids) == 1:
            filters.append(MetadataFilter(key="study_doc_id", value=clean_ids[0], operator=FilterOperator.EQ))
        elif len(clean_ids) > 1:
            filters.append(MetadataFilter(key="study_doc_id", value=clean_ids, operator=FilterOperator.IN))
    if not filters:
        return None
    return MetadataFilters(filters=filters, condition=FilterCondition.AND)


def filter_nodes_by_metadata(
    nodes_with_score: list[Any],
    user_id: str | None = None,
    course_id: str | None = None,
    document_ids: list[str] | None = None,
) -> list[Any]:
    """Defense-in-depth metadata post-filter ensuring strict scope enforcement."""
    allowed_doc_ids = set(document_ids) if document_ids else None
    filtered: list[Any] = []
    for nws in nodes_with_score:
        node = getattr(nws, "node", nws)
        meta = getattr(node, "metadata", None) or {}
        if user_id and meta.get("user_id") != user_id:
            continue
        if course_id and meta.get("course_id") != course_id:
            continue
        if allowed_doc_ids is not None:
            node_doc_id = meta.get("study_doc_id") or meta.get("document_id")
            if node_doc_id not in allowed_doc_ids:
                continue
        filtered.append(nws)
    return filtered


def rerank_retrieved_nodes(
    query_text: str,
    nodes_with_score: list[Any],
    top_k: int,
    compare_documents: bool = False,
) -> list[Any]:
    """
    Hybrid vector + lexical reranker with near-duplicate suppression and optional
    balanced multi-document coverage for comparison queries.
    """
    if not nodes_with_score or top_k <= 0:
        return []

    query_tokens = _tokenize_for_ranking(query_text)
    query_token_set = set(query_tokens)
    query_bigrams = set(zip(query_tokens, query_tokens[1:]))

    scored: list[tuple[float, float, Any, str]] = []
    seen_signatures: set[str] = set()

    for nws in nodes_with_score:
        filename, page, vec_score, text, _, doc_id, course_name, section = _extract_node_meta(nws)
        if not text:
            continue
        sig = f"{doc_id or filename}|{page or ''}|{re.sub(r'\\s+', ' ', text[:160].lower())}"
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)

        chunk_tokens = _tokenize_for_ranking(f"{filename} {course_name or ''} {section or ''} {text}")
        chunk_token_set = set(chunk_tokens)
        chunk_bigrams = set(zip(chunk_tokens, chunk_tokens[1:]))

        lex_overlap = (len(query_token_set & chunk_token_set) / max(len(query_token_set), 1)) if query_token_set else 0.0
        bigram_overlap = (len(query_bigrams & chunk_bigrams) / max(len(query_bigrams), 1)) if query_bigrams else 0.0
        base_vec = float(vec_score) if isinstance(vec_score, (int, float)) else 0.0
        combined = 0.62 * base_vec + 0.28 * lex_overlap + 0.10 * bigram_overlap
        doc_key = doc_id or filename
        scored.append((combined, lex_overlap, nws, doc_key))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return []

    # Prune trailing irrelevant chunks that have zero lexical overlap and score far below top hit.
    best_score = scored[0][0]
    if best_score > 0.05 and len(scored) > 1:
        pruned = [
            item
            for idx, item in enumerate(scored)
            if idx == 0 or item[1] > 0.0 or item[0] >= best_score * 0.35
        ]
        scored = pruned or scored[:1]

    if not compare_documents:
        return [item[2] for item in scored[:top_k]]

    # Balanced round-robin selection across distinct documents so comparisons include all sources.
    by_doc: dict[str, list[Any]] = {}
    for _, _, nws, doc_key in scored:
        by_doc.setdefault(doc_key, []).append(nws)

    selected: list[Any] = []
    doc_queues = list(by_doc.values())
    while len(selected) < top_k and any(doc_queues):
        for q in doc_queues:
            if q and len(selected) < top_k:
                selected.append(q.pop(0))
    return selected


def compress_context_nodes(
    nodes_with_score: list[Any],
    max_context_chars: int = 12000,
) -> list[Any]:
    """Enforce a prompt context character budget across ranked chunks to cut token latency."""
    if not nodes_with_score or max_context_chars <= 0:
        return nodes_with_score
    kept: list[Any] = []
    used = 0
    for nws in nodes_with_score:
        node = getattr(nws, "node", nws)
        text = node.get_content() if hasattr(node, "get_content") else str(getattr(node, "text", ""))
        compact = re.sub(r"\n{3,}", "\n\n", text).strip()
        if used > 0 and used + len(compact) > max_context_chars:
            break
        kept.append(nws)
        used += len(compact)
    return kept or nodes_with_score[:1]


def format_history_text(history: list[dict[str, str]] | None, max_turns: int = 6) -> str:
    """Format recent user/assistant conversation turns for follow-up resolution."""
    if not history:
        return ""
    recent = history[-max_turns:]
    lines = []
    for turn in recent:
        role = "Student" if turn.get("role") == "user" else "Assistant"
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content[:500]}")
    return "\n".join(lines)


def contextualize_followup_query(
    question: str,
    conversation_history: list[dict[str, str]] | None,
    llm: Any = None,
) -> str:
    """Rewrite a follow-up question into a standalone retrieval query when prior turns exist."""
    cleaned = question.strip()
    if not conversation_history:
        return cleaned

    history_text = format_history_text(conversation_history, max_turns=4)
    if not history_text:
        return cleaned

    # Check if LLM is a real configured model (not MockLLM) before calling complete().
    llm_name = type(llm).__name__ if llm is not None else ""
    if llm is not None and "Mock" not in llm_name and hasattr(llm, "complete"):
        try:
            prompt = CONDENSE_FOLLOWUP_PROMPT.format(history=history_text, question=cleaned)
            rewritten = str(llm.complete(prompt)).strip().strip('"').strip("'")
            if rewritten and len(rewritten) <= 300:
                return rewritten
        except Exception as exc:
            logger.debug("Follow-up query condensing fell back to deterministic mode: %s", exc)

    # Deterministic fallback: combine latest user topic tokens if follow-up uses anaphora.
    lower_tokens = set(re.findall(r"[a-z]+", cleaned.lower()))
    followup_cues = {"it", "its", "this", "that", "they", "them", "those", "these", "above", "previous", "more", "example", "examples", "clarify", "explain"}
    if lower_tokens & followup_cues or len(cleaned.split()) <= 7:
        prior_users = [
            (t.get("content") or "").strip()
            for t in reversed(conversation_history)
            if t.get("role") == "user" and (t.get("content") or "").strip()
        ]
        if prior_users:
            return f"{cleaned} (Context: {prior_users[0][:160]})"
    return cleaned


def is_insufficient_answer(answer_text: str) -> bool:
    """Return True if the synthesized answer explicitly reports missing/insufficient context."""
    lower = re.sub(r"\s+", " ", (answer_text or "").lower()).strip()
    phrases = (
        NOT_FOUND_MESSAGE.lower(),
        "could not find this information in the uploaded materials",
        "cannot be found in the uploaded materials",
        "not enough information",
        "does not contain enough information",
    )
    return any(p in lower for p in phrases)


def answer_question(
    query_engine: Any,
    question: str,
    on_retrieved: Callable[[list[RetrievedChunk]], None] | None = None,
    answer_style: str = DEFAULT_ANSWER_STYLE,
    condensed_query: str | None = None,
) -> QueryResult:
    """Retrieve chunks, optionally inspect them via on_retrieved, and synthesize a grounded answer."""
    retrieval_query = condensed_query or question
    if hasattr(query_engine, "retrieve") and hasattr(query_engine, "synthesize"):
        retrieval_bundle = QueryBundle(retrieval_query)
        source_nodes = query_engine.retrieve(retrieval_bundle) or []
        chunks = extract_retrieved_chunks(source_nodes)
        if on_retrieved is not None:
            on_retrieved(chunks)

        if not source_nodes:
            logger.warning("No source chunks retrieved; returning not-found fallback.")
            return QueryResult(
                answer=NOT_FOUND_MESSAGE,
                sources=[],
                retrieved_chunks=[],
                sources_summary=build_sources_summary([]),
                answer_style=answer_style,
                condensed_query=condensed_query,
                insufficient_context=True,
            )

        synthesis_bundle = QueryBundle(question)
        response = query_engine.synthesize(synthesis_bundle, nodes=source_nodes)
        answer_text = str(response).strip() or NOT_FOUND_MESSAGE
        sources = extract_sources(source_nodes)
        return QueryResult(
            answer=answer_text,
            sources=sources,
            retrieved_chunks=chunks,
            sources_summary=build_sources_summary(sources),
            answer_style=answer_style,
            condensed_query=condensed_query,
            insufficient_context=is_insufficient_answer(answer_text),
        )

    response = query_engine.query(question)
    source_nodes = getattr(response, "source_nodes", None) or []
    chunks = extract_retrieved_chunks(source_nodes)
    if on_retrieved is not None:
        on_retrieved(chunks)

    if not source_nodes:
        return QueryResult(
            answer=NOT_FOUND_MESSAGE,
            sources=[],
            retrieved_chunks=[],
            sources_summary=build_sources_summary([]),
            answer_style=answer_style,
            condensed_query=condensed_query,
            insufficient_context=True,
        )

    answer_text = str(response).strip() or NOT_FOUND_MESSAGE
    sources = extract_sources(source_nodes)
    return QueryResult(
        answer=answer_text,
        sources=sources,
        retrieved_chunks=chunks,
        sources_summary=build_sources_summary(sources),
        answer_style=answer_style,
        condensed_query=condensed_query,
        insufficient_context=is_insufficient_answer(answer_text),
    )


def query_index_with_options(
    index: VectorStoreIndex,
    question: str,
    options: QueryOptions | None = None,
    default_top_k: int = 4,
    on_retrieved: Callable[[list[RetrievedChunk]], None] | None = None,
    rewrite_llm: Any = None,
) -> tuple[QueryResult, int]:
    """
    Run filtered, hybrid-reranked, context-compressed, conversation-aware grounded RAG against a VectorStoreIndex.
    """
    t0 = time.perf_counter()
    cleaned = question.strip()
    if not cleaned:
        raise StudyCompanionError("Please enter a non-empty question.")

    opts = options or QueryOptions()
    effective_top_k = opts.top_k if opts.top_k is not None else default_top_k
    if effective_top_k <= 0:
        raise StudyCompanionError(f"top_k must be greater than 0 (got {effective_top_k}).")

    llm = rewrite_llm if rewrite_llm is not None else getattr(Settings, "llm", None)
    condensed = contextualize_followup_query(cleaned, opts.conversation_history, llm=llm)
    history_text = format_history_text(opts.conversation_history, max_turns=4)
    qa_template = build_qa_template(
        answer_style=opts.answer_style,
        compare_documents=opts.compare_documents,
        follow_up_action=opts.follow_up_action,
        conversation_history_text=history_text,
    )

    filters = build_metadata_filters(
        user_id=opts.user_id,
        course_id=opts.course_id,
        document_ids=opts.document_ids,
    )
    candidate_k = max(effective_top_k * 2, effective_top_k + 3)

    # For multi-document comparison, retrieve from each document separately to avoid one doc dominating.
    raw_nodes: list[Any] = []
    if opts.compare_documents and opts.document_ids and len(opts.document_ids) > 1:
        per_doc_k = max(effective_top_k, 3)
        for doc_id in opts.document_ids:
            doc_filters = build_metadata_filters(
                user_id=opts.user_id,
                course_id=opts.course_id,
                document_ids=[doc_id],
            )
            try:
                doc_retriever = index.as_retriever(similarity_top_k=per_doc_k, filters=doc_filters)
                doc_nodes = retry_with_backoff(lambda r=doc_retriever: r.retrieve(QueryBundle(condensed)) or [])
            except Exception:
                doc_retriever = index.as_retriever(similarity_top_k=per_doc_k)
                doc_nodes = retry_with_backoff(lambda r=doc_retriever: r.retrieve(QueryBundle(condensed)) or [])
            doc_nodes = filter_nodes_by_metadata(
                doc_nodes,
                user_id=opts.user_id,
                course_id=opts.course_id,
                document_ids=[doc_id],
            )
            raw_nodes.extend(doc_nodes)
    else:
        try:
            retriever = index.as_retriever(similarity_top_k=candidate_k, filters=filters)
            raw_nodes = retry_with_backoff(lambda: retriever.retrieve(QueryBundle(condensed)) or [])
        except Exception:
            retriever = index.as_retriever(similarity_top_k=candidate_k)
            raw_nodes = retry_with_backoff(lambda: retriever.retrieve(QueryBundle(condensed)) or [])
        raw_nodes = filter_nodes_by_metadata(
            raw_nodes,
            user_id=opts.user_id,
            course_id=opts.course_id,
            document_ids=opts.document_ids,
        )

    reranked_nodes = rerank_retrieved_nodes(
        query_text=condensed,
        nodes_with_score=raw_nodes,
        top_k=effective_top_k,
        compare_documents=opts.compare_documents,
    )
    reranked_nodes = compress_context_nodes(reranked_nodes, max_context_chars=opts.max_context_chars)
    chunks = extract_retrieved_chunks(reranked_nodes)
    if on_retrieved is not None:
        on_retrieved(chunks)

    if not reranked_nodes:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return (
            QueryResult(
                answer=NOT_FOUND_MESSAGE,
                sources=[],
                retrieved_chunks=[],
                sources_summary=build_sources_summary([]),
                answer_style=opts.answer_style,
                condensed_query=condensed if condensed != cleaned else None,
                insufficient_context=True,
                latency_ms=elapsed_ms,
                tokens_estimated=0,
            ),
            effective_top_k,
        )

    synthesizer = get_response_synthesizer(
        text_qa_template=qa_template,
        refine_template=GROUNDED_REFINE_TEMPLATE,
    )
    response = retry_with_backoff(lambda: synthesizer.synthesize(QueryBundle(cleaned), nodes=reranked_nodes))
    answer_text = str(response).strip() or NOT_FOUND_MESSAGE
    sources = extract_sources(reranked_nodes)
    context_text = "\n".join(c.text for c in chunks)
    p_tok, c_tok = record_token_usage(prompt_text=f"{cleaned}\n{context_text}", completion_text=answer_text)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return (
        QueryResult(
            answer=answer_text,
            sources=sources,
            retrieved_chunks=chunks,
            sources_summary=build_sources_summary(sources),
            answer_style=opts.answer_style,
            condensed_query=condensed if condensed != cleaned else None,
            insufficient_context=is_insufficient_answer(answer_text),
            latency_ms=elapsed_ms,
            tokens_estimated=p_tok + c_tok,
        ),
        effective_top_k,
    )


def stream_question_answer(
    index: VectorStoreIndex,
    question: str,
    options: QueryOptions | None = None,
    default_top_k: int = 4,
    rewrite_llm: Any = None,
) -> tuple[Iterator[str], list[SourceCitation], list[RetrievedChunk], str, str | None, int]:
    """
    Retrieve + rerank chunks and return a streaming token iterator + pre-computed citations.

    Falls back to single-chunk yield if the configured LLM does not support streaming.
    """
    cleaned = question.strip()
    if not cleaned:
        raise StudyCompanionError("Please enter a non-empty question.")

    opts = options or QueryOptions()
    effective_top_k = opts.top_k if opts.top_k is not None else default_top_k
    llm = rewrite_llm if rewrite_llm is not None else getattr(Settings, "llm", None)
    condensed = contextualize_followup_query(cleaned, opts.conversation_history, llm=llm)
    history_text = format_history_text(opts.conversation_history, max_turns=4)
    qa_template = build_qa_template(
        answer_style=opts.answer_style,
        compare_documents=opts.compare_documents,
        follow_up_action=opts.follow_up_action,
        conversation_history_text=history_text,
    )
    filters = build_metadata_filters(
        user_id=opts.user_id,
        course_id=opts.course_id,
        document_ids=opts.document_ids,
    )
    candidate_k = max(effective_top_k * 2, effective_top_k + 3)
    try:
        retriever = index.as_retriever(similarity_top_k=candidate_k, filters=filters)
        raw_nodes = retriever.retrieve(QueryBundle(condensed)) or []
    except Exception:
        retriever = index.as_retriever(similarity_top_k=candidate_k)
        raw_nodes = retriever.retrieve(QueryBundle(condensed)) or []
    raw_nodes = filter_nodes_by_metadata(
        raw_nodes, user_id=opts.user_id, course_id=opts.course_id, document_ids=opts.document_ids
    )
    reranked = compress_context_nodes(
        rerank_retrieved_nodes(condensed, raw_nodes, top_k=effective_top_k, compare_documents=opts.compare_documents),
        max_context_chars=opts.max_context_chars,
    )
    chunks = extract_retrieved_chunks(reranked)
    sources = extract_sources(reranked)
    summary = build_sources_summary(sources)

    if not reranked:
        def _empty_stream() -> Iterator[str]:
            yield NOT_FOUND_MESSAGE
        return _empty_stream(), [], [], summary, (condensed if condensed != cleaned else None), effective_top_k

    context_str = "\n\n".join(
        f"[{c.filename} | {c.page or 'Section'}]\n{c.text}" for c in chunks
    )
    prompt_str = qa_template.format(context_str=context_str, query_str=cleaned)
    primary_llm = getattr(Settings, "llm", None)

    def _token_gen() -> Iterator[str]:
        if primary_llm is not None and hasattr(primary_llm, "stream_complete") and "Mock" not in type(primary_llm).__name__:
            prev_len = 0
            full_text = ""
            for chunk in primary_llm.stream_complete(prompt_str):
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
            record_token_usage(prompt_text=prompt_str, completion_text=full_text)
        else:
            resp = primary_llm.complete(prompt_str) if primary_llm is not None else NOT_FOUND_MESSAGE
            txt = str(getattr(resp, "text", resp)).strip() or NOT_FOUND_MESSAGE
            record_token_usage(prompt_text=prompt_str, completion_text=txt)
            yield txt

    return _token_gen(), sources, chunks, summary, (condensed if condensed != cleaned else None), effective_top_k


class RagPipeline:
    """
    Monolithic, thread-safe RAG coordinator used directly by the Streamlit app.

    Supports PDF, DOCX, PPTX, TXT, MD, CSV, and XLSX uploads, duplicate avoidance,
    persistent ChromaDB reuse/rebuilds, and grounded Q&A queries.
    """

    def __init__(self, config: AppConfig, configure_models_on_init: bool = True) -> None:
        self.config = config
        self._lock = threading.RLock()
        self._index: VectorStoreIndex | None = None
        self._reused_last_index: bool | None = None
        self._splitter: SentenceSplitter = (
            configure_models(config) if configure_models_on_init else create_splitter(config)
        )

    @property
    def index_ready(self) -> bool:
        with self._lock:
            return self._index is not None

    @property
    def reused_last_index(self) -> bool | None:
        with self._lock:
            return self._reused_last_index

    def list_documents(self) -> list[DocumentInfo]:
        """List supported study files stored in config.data_dir."""
        return list_supported_documents(self.config.data_dir, self.config.allowed_extensions)

    def get_chunk_count(self) -> int:
        """Return number of vectors stored in ChromaDB."""
        return get_chroma_chunk_count(self.config.chroma_dir, self.config.collection_name)

    def initialize(self) -> bool:
        """Load or build ChromaDB index if supported files exist; returns False if empty."""
        with self._lock:
            self.config.data_dir.mkdir(parents=True, exist_ok=True)
            doc_files = discover_supported_files(
                self.config.data_dir,
                self.config.allowed_extensions,
            )
            if not doc_files:
                logger.info("No study files in '%s' at startup; awaiting upload.", self.config.data_dir)
                self._index = None
                self._reused_last_index = None
                return False

            index, reused = load_or_build_index(
                config=self.config,
                doc_files=doc_files,
                splitter=self._splitter,
                force_rebuild=False,
            )
            self._index = index
            self._reused_last_index = reused
            return True

    def add_files_and_refresh(
        self,
        files: list[tuple[str | None, bytes, str | None]],
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[list[UploadItemResult], int]:
        """
        Validate, deduplicate, save, and index one or more uploaded study files.

        Each tuple in `files` is `(raw_filename, payload_bytes, content_type)`.
        Rebuilds ChromaDB at most once after staging all valid non-duplicate files.
        Returns `(results, total_indexed_chunks)`.
        """
        if not files:
            raise StudyCompanionError("No files were provided for upload.")

        with self._lock:
            self.config.data_dir.mkdir(parents=True, exist_ok=True)
            results: list[UploadItemResult] = []
            rollback_map: dict[Path, bytes | None] = {}
            prev_filename_map = load_filename_map(self.config.data_dir)
            filename_map = dict(prev_filename_map)
            seen_batch_hashes: dict[str, str] = {}
            total = len(files)

            for idx, (raw_name, payload, content_type) in enumerate(files, start=1):
                display_name = raw_name or f"file_{idx}"
                if progress_callback is not None:
                    progress_callback(idx, total, f"Processing '{display_name}'...")

                try:
                    original_name = validate_raw_filename(raw_name, self.config.allowed_extensions)
                    stored_name = sanitize_filename(raw_name, self.config.allowed_extensions)
                    validate_file_payload(
                        filename=stored_name,
                        payload=payload,
                        max_size_bytes=self.config.max_upload_size_bytes,
                        allowed_extensions=self.config.allowed_extensions,
                        content_type=content_type,
                    )

                    digest = sha256_bytes(payload)
                    if digest in seen_batch_hashes:
                        results.append(
                            UploadItemResult(
                                filename=original_name,
                                status="skipped_duplicate",
                                message=f"Skipped duplicate of '{seen_batch_hashes[digest]}' in the same upload.",
                            )
                        )
                        continue

                    existing_dup = find_duplicate_document(
                        self.config.data_dir,
                        digest,
                        self.config.allowed_extensions,
                    )
                    if existing_dup is not None:
                        existing_display = filename_map.get(existing_dup.name, existing_dup.name)
                        results.append(
                            UploadItemResult(
                                filename=original_name,
                                status="skipped_duplicate",
                                message=f"Skipped duplicate (identical content already indexed as '{existing_display}').",
                            )
                        )
                        continue

                    target_path = self.config.data_dir / stored_name
                    prev_bytes = target_path.read_bytes() if target_path.exists() else None
                    existed_before = target_path.exists()
                    target_path.write_bytes(payload)

                    try:
                        # Validate that the file actually parses into readable text before committing.
                        load_documents_for_file(target_path, original_filename=original_name)
                    except Exception:
                        if prev_bytes is not None:
                            target_path.write_bytes(prev_bytes)
                        elif target_path.exists():
                            target_path.unlink()
                        raise

                    if target_path not in rollback_map:
                        rollback_map[target_path] = prev_bytes
                    if stored_name != original_name:
                        filename_map[stored_name] = original_name
                    else:
                        filename_map.pop(stored_name, None)
                    seen_batch_hashes[digest] = original_name

                    status = "updated" if existed_before else "indexed"
                    msg = f"{'Updated' if existed_before else 'Validated'} '{original_name}'."
                    results.append(UploadItemResult(filename=original_name, status=status, message=msg))
                except StudyCompanionError as exc:
                    results.append(UploadItemResult(filename=display_name, status="error", message=str(exc)))
                except Exception as exc:
                    results.append(
                        UploadItemResult(
                            filename=display_name,
                            status="error",
                            message=f"Unexpected error processing '{display_name}': {exc}",
                        )
                    )

            staged_count = sum(1 for r in results if r.status in {"indexed", "updated"})
            if staged_count > 0:
                try:
                    save_filename_map(self.config.data_dir, filename_map)
                    doc_files = discover_supported_files(
                        self.config.data_dir,
                        self.config.allowed_extensions,
                    )
                    index, reused = load_or_build_index(
                        config=self.config,
                        doc_files=doc_files,
                        splitter=self._splitter,
                        force_rebuild=False,
                    )
                    self._index = index
                    self._reused_last_index = reused
                except Exception:
                    save_filename_map(self.config.data_dir, prev_filename_map)
                    for path, prev in rollback_map.items():
                        if prev is not None:
                            path.write_bytes(prev)
                        elif path.exists():
                            path.unlink()
                    raise

            return results, self.get_chunk_count()

    def add_pdf_and_refresh(self, raw_filename: str | None, payload: bytes) -> tuple[str, bool, int]:
        """Backward-compatible single-file upload helper."""
        results, total_chunks = self.add_files_and_refresh([(raw_filename, payload, None)])
        outcome = results[0]
        if outcome.status == "error":
            raise StudyCompanionError(outcome.message)
        rebuilt = outcome.status in {"indexed", "updated"}
        return outcome.filename, rebuilt, total_chunks

    def query(
        self,
        question: str,
        top_k: int | None = None,
        on_retrieved: Callable[[list[RetrievedChunk]], None] | None = None,
    ) -> tuple[QueryResult, int]:
        """Run grounded retrieval + answer synthesis against the persisted index."""
        cleaned = question.strip()
        if not cleaned:
            raise StudyCompanionError("Please enter a non-empty question.")

        with self._lock:
            if self._index is None and not self.initialize():
                raise StudyCompanionError(
                    "No study materials have been uploaded yet. Upload a supported file first."
                )

            effective_top_k = top_k if top_k is not None else self.config.similarity_top_k
            if effective_top_k <= 0:
                raise StudyCompanionError(f"top_k must be greater than 0 (got {effective_top_k}).")

            query_engine = create_query_engine(self._index, similarity_top_k=effective_top_k)
            try:
                result = answer_question(query_engine, cleaned, on_retrieved=on_retrieved)
            except StudyCompanionError:
                raise
            except Exception as exc:
                raise StudyCompanionError(format_friendly_api_error(exc, self.config.api_key)) from exc

            return result, effective_top_k
