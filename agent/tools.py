"""Real, schema-validated LlamaIndex tools grounded in ASTU AI Assistant's RAG pipeline."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from llama_index.core import QueryBundle, Settings
from llama_index.core.tools import FunctionTool

from config.prompts import (
    DEFAULT_ANSWER_STYLE,
    NOT_FOUND_MESSAGE,
    build_learning_explanation_prompt,
    build_summary_prompt,
)
from config.settings import AppConfig
from rag.models import get_fast_llm, record_token_usage
from rag.pipeline import (
    RetrievedChunk,
    SourceCitation,
    _tokenize_for_ranking,
    build_metadata_filters,
    build_sources_summary,
    compress_context_nodes,
    extract_retrieved_chunks,
    extract_sources,
    filter_nodes_by_metadata,
    rerank_retrieved_nodes,
)
from rag.store import load_existing_vector_index
from services.materials import STATUS_INDEXED, DocumentRecord, MaterialService
from services.study_tools import (
    _extract_json_array,
    _normalize_question_item,
)
from config.prompts import build_quiz_prompt
from utils.error_utils import (
    StudyCompanionError,
    ValidationError,
    format_friendly_api_error,
    retry_with_backoff,
)
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.agent.tools")

_GENERIC_TOPIC_WORDS = {
    "all",
    "document",
    "documents",
    "file",
    "files",
    "lecture",
    "lectures",
    "material",
    "materials",
    "my",
    "note",
    "notes",
    "study",
    "uploaded",
    "chapter",
    "chapters",
    "content",
    "contents",
    "summary",
    "everything",
}


def _format_location_label(page: str | None, file_type: str | None) -> str:
    if not page:
        return "Section"
    if file_type == ".pptx":
        return f"Slide {page}"
    if file_type == ".xlsx" and str(page).startswith("Sheet:"):
        return str(page)
    if file_type == ".pdf":
        return f"Page {page}"
    return str(page)


def _is_generic_topic(topic: str) -> bool:
    tokens = set(re.findall(r"[a-z0-9]+", (topic or "").lower()))
    if not tokens:
        return True
    meaningful = tokens - _GENERIC_TOPIC_WORDS
    return len(meaningful) == 0


@dataclass
class AgentToolContext:
    """User-scoped runtime context and collector shared across agent tool calls in a single turn."""

    user_id: str
    materials: MaterialService
    config: AppConfig
    course_id: str | None = None
    document_ids: list[str] | None = None
    top_k: int = 4
    answer_style: str = DEFAULT_ANSWER_STYLE
    llm: Any = None
    collected_sources: list[SourceCitation] = field(default_factory=list)
    collected_chunks: list[RetrievedChunk] = field(default_factory=list)
    tool_traces: list[dict[str, Any]] = field(default_factory=list)

    def add_evidence(
        self,
        sources: list[SourceCitation],
        chunks: list[RetrievedChunk],
    ) -> None:
        """Deduplicate and accumulate retrieved citations and chunks across multiple tool invocations."""
        existing_src_keys = {(s.filename, s.page, s.document_id) for s in self.collected_sources}
        for src in sources:
            key = (src.filename, src.page, src.document_id)
            if key not in existing_src_keys:
                existing_src_keys.add(key)
                self.collected_sources.append(src)

        existing_chunk_keys = {(c.filename, c.page, c.text[:120]) for c in self.collected_chunks}
        for chk in chunks:
            ckey = (chk.filename, chk.page, chk.text[:120])
            if ckey not in existing_chunk_keys:
                existing_chunk_keys.add(ckey)
                next_rank = len(self.collected_chunks) + 1
                self.collected_chunks.append(
                    RetrievedChunk(
                        rank=next_rank,
                        filename=chk.filename,
                        page=chk.page,
                        score=chk.score,
                        text=chk.text,
                        file_type=chk.file_type,
                        document_id=chk.document_id,
                        course_name=chk.course_name,
                        section=chk.section,
                    )
                )


class StudyToolkit:
    """Encapsulates the five core academic agent tools bound safely to a user's workspace."""

    def __init__(self, context: AgentToolContext) -> None:
        self.ctx = context

    def _get_llm(self) -> Any:
        if self.ctx.llm is not None:
            return self.ctx.llm
        fast = get_fast_llm(self.ctx.config)
        if fast is not None:
            return fast
        primary = Settings.llm if getattr(Settings, "_llm", None) is not None else None
        if primary is None:
            raise StudyCompanionError("Gemini LLM is not configured.")
        return primary

    def _call_llm(self, prompt: str) -> str:
        llm = self._get_llm()
        try:
            response = retry_with_backoff(lambda: llm.complete(prompt))
            text = str(getattr(response, "text", response)).strip()
            record_token_usage(prompt_text=prompt, completion_text=text)
            return text
        except StudyCompanionError:
            raise
        except Exception as exc:
            raise StudyCompanionError(format_friendly_api_error(exc, self.ctx.config.api_key)) from exc

    def _list_scoped_indexed_docs(self) -> list[DocumentRecord]:
        docs = self.ctx.materials.list_documents(
            user_id=self.ctx.user_id,
            course_id=self.ctx.course_id,
            status=STATUS_INDEXED,
        )
        if self.ctx.document_ids:
            allowed = set(self.ctx.document_ids)
            docs = [d for d in docs if d.id in allowed]
        return docs

    def _retrieve_context(
        self,
        query: str,
        top_k: int | None = None,
        allow_broad_fallback: bool = False,
    ) -> tuple[list[RetrievedChunk], list[SourceCitation], str]:
        """
        Retrieve relevant document chunks from ChromaDB + hybrid reranking, with safe section fallback.

        Returns `(chunks, sources, status)` where status is `"ok"`, `"empty_kb"`, or `"not_relevant"`.
        """
        indexed_docs = self._list_scoped_indexed_docs()
        if not indexed_docs:
            return [], [], "empty_kb"

        clean_query = (query or "").strip()
        k = max(1, int(top_k or self.ctx.top_k or self.ctx.config.similarity_top_k))
        doc_ids = [d.id for d in indexed_docs] if self.ctx.document_ids else None
        is_generic = _is_generic_topic(clean_query)

        chunks: list[RetrievedChunk] = []
        sources: list[SourceCitation] = []

        if clean_query and not is_generic:
            index = load_existing_vector_index(
                self.ctx.materials.user_chroma_dir(self.ctx.user_id),
                self.ctx.materials.user_collection_name(self.ctx.user_id),
            )
            if index is not None:
                filters = build_metadata_filters(
                    user_id=self.ctx.user_id,
                    course_id=self.ctx.course_id,
                    document_ids=doc_ids,
                )
                candidate_k = max(k * 2, k + 4)
                try:
                    retriever = index.as_retriever(similarity_top_k=candidate_k, filters=filters)
                    raw_nodes = retry_with_backoff(lambda: retriever.retrieve(QueryBundle(clean_query)) or [])
                except Exception:
                    retriever = index.as_retriever(similarity_top_k=candidate_k)
                    raw_nodes = retry_with_backoff(lambda: retriever.retrieve(QueryBundle(clean_query)) or [])

                raw_nodes = filter_nodes_by_metadata(
                    raw_nodes,
                    user_id=self.ctx.user_id,
                    course_id=self.ctx.course_id,
                    document_ids=doc_ids,
                )
                reranked = rerank_retrieved_nodes(
                    query_text=clean_query,
                    nodes_with_score=raw_nodes,
                    top_k=k,
                    compare_documents=len(indexed_docs) > 1 and is_generic,
                )
                reranked = compress_context_nodes(
                    reranked, max_context_chars=self.ctx.config.max_context_chars
                )
                chunks = extract_retrieved_chunks(reranked)
                sources = extract_sources(reranked)

                # Check if vector hits are genuinely relevant or completely off-topic.
                query_tokens = set(_tokenize_for_ranking(clean_query))
                if chunks and query_tokens:
                    has_lexical_hit = any(
                        bool(query_tokens & set(_tokenize_for_ranking(f"{c.filename} {c.section or ''} {c.text}")))
                        for c in chunks
                    )
                    max_score = max((c.score for c in chunks if isinstance(c.score, (int, float))), default=0.0)
                    if not has_lexical_hit and max_score < 0.35:
                        chunks = []
                        sources = []

        # Fallback: parsed section scan when topic is generic (e.g., "uploaded notes") or vector match missed keyword.
        if not chunks and (allow_broad_fallback or not clean_query or is_generic):
            query_tokens = set(_tokenize_for_ranking(clean_query)) if clean_query and not is_generic else set()
            fallback_chunks: list[RetrievedChunk] = []
            fallback_sources_map: dict[tuple[str, str | None, str | None], SourceCitation] = {}
            used_chars = 0
            max_chars = min(self.ctx.config.max_context_chars, 9000)

            for doc in indexed_docs:
                try:
                    sections = self.ctx.materials.get_parsed_sections(self.ctx.user_id, doc)
                except StudyCompanionError:
                    continue
                for sec in sections:
                    if used_chars >= max_chars:
                        break
                    sec_text = sec.get_content().strip()
                    if not sec_text:
                        continue
                    meta = sec.metadata or {}
                    label = str(
                        meta.get("page_label")
                        or meta.get("slide_number")
                        or meta.get("section_heading")
                        or meta.get("sheet_name")
                        or "Section"
                    )
                    if query_tokens:
                        sec_tokens = set(_tokenize_for_ranking(f"{doc.original_filename} {label} {sec_text}"))
                        if not (query_tokens & sec_tokens):
                            continue
                    take = sec_text[: max_chars - used_chars]
                    used_chars += len(take)
                    fallback_chunks.append(
                        RetrievedChunk(
                            rank=len(fallback_chunks) + 1,
                            filename=doc.original_filename,
                            page=label,
                            score=None,
                            text=take,
                            file_type=doc.file_type,
                            document_id=doc.id,
                            course_name=doc.course_name or None,
                            section=label,
                        )
                    )
                    skey = (doc.original_filename, label, doc.id)
                    fallback_sources_map.setdefault(
                        skey,
                        SourceCitation(
                            filename=doc.original_filename,
                            page=label,
                            score=None,
                            file_type=doc.file_type,
                            document_id=doc.id,
                            course_name=doc.course_name or None,
                            section=label,
                        ),
                    )
                if used_chars >= max_chars:
                    break

            chunks = fallback_chunks
            sources = list(fallback_sources_map.values())

        if not chunks:
            return [], [], "not_relevant"

        self.ctx.add_evidence(sources, chunks)
        return chunks, sources, "ok"

    def _record_trace(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        started_at: float,
        status: str,
        output_preview: str,
    ) -> None:
        duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        self.ctx.tool_traces.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "status": status,
                "duration_ms": duration_ms,
                "output_preview": output_preview[:260],
            }
        )

    # --- Tool 1: Search Study Materials ---

    def search_study_materials(self, query: str) -> str:
        """Search the student's uploaded study materials in ChromaDB and return relevant excerpts with citations."""
        t0 = time.perf_counter()
        if not isinstance(query, str) or not query.strip():
            self._record_trace("search_study_materials", {"query": query}, t0, "error", "Empty query")
            raise ValidationError("Search query cannot be empty. Provide a topic or question to search.")

        clean_query = query.strip()
        chunks, sources, status = self._retrieve_context(clean_query, allow_broad_fallback=False)
        if status == "empty_kb":
            msg = (
                "No indexed study materials were found in your knowledge base. "
                "Upload PDF, DOCX, PPTX, TXT, MD, CSV, or XLSX files to search them."
            )
            self._record_trace("search_study_materials", {"query": clean_query}, t0, "empty", msg)
            return msg
        if status != "ok" or not chunks:
            msg = (
                f"No relevant excerpts matching '{clean_query}' were found in your uploaded study materials."
            )
            self._record_trace("search_study_materials", {"query": clean_query}, t0, "no_match", msg)
            return msg

        lines = [f"Retrieved {len(chunks)} relevant excerpt(s) for '{clean_query}':"]
        for chunk in chunks:
            loc = _format_location_label(chunk.page, chunk.file_type)
            score_str = f" | relevance: {chunk.score:.2f}" if isinstance(chunk.score, (int, float)) else ""
            course_str = f" | course: {chunk.course_name}" if chunk.course_name else ""
            lines.append(
                f"\n[{chunk.rank}] Source: {chunk.filename} | {loc}{course_str}{score_str}\n"
                f"Excerpt:\n{chunk.text}"
            )
        lines.append(f"\n{build_sources_summary(sources)}")
        out = "\n".join(lines)
        self._record_trace("search_study_materials", {"query": clean_query}, t0, "ok", out)
        return out

    # --- Tool 2: Summarize Study Materials ---

    def summarize_material(self, topic: str = "") -> str:
        """Retrieve relevant lecture content and produce a structured summary with definitions, concepts, examples, and citations."""
        t0 = time.perf_counter()
        if topic is not None and not isinstance(topic, str):
            self._record_trace("summarize_material", {"topic": topic}, t0, "error", "Invalid topic type")
            raise ValidationError("Topic must be a text string.")

        clean_topic = (topic or "").strip()
        chunks, sources, status = self._retrieve_context(
            clean_topic or "uploaded notes",
            top_k=max(self.ctx.top_k, 6),
            allow_broad_fallback=True,
        )
        if status == "empty_kb":
            msg = (
                "Cannot summarize because no indexed study materials were found. "
                "Please upload and index your study files first."
            )
            self._record_trace("summarize_material", {"topic": clean_topic}, t0, "empty", msg)
            return msg
        if status != "ok" or not chunks:
            msg = (
                f"No relevant material about '{clean_topic}' was found in your uploaded study materials to summarize."
            )
            self._record_trace("summarize_material", {"topic": clean_topic}, t0, "no_match", msg)
            return msg

        context_str = "\n\n".join(
            f"[{c.filename} | {_format_location_label(c.page, c.file_type)}]\n{c.text}"
            for c in chunks
        )
        scope_label = f"Topic: {clean_topic}" if clean_topic else "Uploaded study materials"
        prompt = build_summary_prompt(
            style="detailed",
            scope_label=scope_label,
            topic=clean_topic,
            context=context_str,
        )
        summary_text = self._call_llm(prompt) or NOT_FOUND_MESSAGE
        sources_line = build_sources_summary(sources)
        out = f"{summary_text}\n\n---\n**Sources:** {sources_line}"
        self._record_trace("summarize_material", {"topic": clean_topic}, t0, "ok", out)
        return out

    # --- Tool 3: Generate Practice Questions ---

    def generate_quiz(self, topic: str = "", count: int = 5) -> str:
        """Retrieve relevant study material and generate grounded practice questions with separate answers and explanations."""
        t0 = time.perf_counter()
        if topic is not None and not isinstance(topic, str):
            self._record_trace("generate_quiz", {"topic": topic, "count": count}, t0, "error", "Invalid topic")
            raise ValidationError("Topic must be a text string.")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 20:
            self._record_trace("generate_quiz", {"topic": topic, "count": count}, t0, "error", "Invalid count")
            raise ValidationError("Question count must be an integer between 1 and 20.")

        clean_topic = (topic or "").strip()
        chunks, sources, status = self._retrieve_context(
            clean_topic or "uploaded notes",
            top_k=max(self.ctx.top_k, 6),
            allow_broad_fallback=True,
        )
        if status == "empty_kb":
            msg = (
                "Cannot generate practice questions because no indexed study materials were found. "
                "Please upload and index your course notes first."
            )
            self._record_trace("generate_quiz", {"topic": clean_topic, "count": count}, t0, "empty", msg)
            return msg
        if status != "ok" or not chunks:
            msg = (
                f"No relevant material about '{clean_topic}' was found in your uploaded notes to generate grounded questions."
            )
            self._record_trace("generate_quiz", {"topic": clean_topic, "count": count}, t0, "no_match", msg)
            return msg

        context_str = "\n\n".join(
            f"[{c.filename} | {_format_location_label(c.page, c.file_type)}]\n{c.text}"
            for c in chunks
        )
        q_types = ["mcq", "true_false", "short_answer"]
        prompt = build_quiz_prompt(
            num_questions=count,
            question_types=q_types,
            difficulty="medium",
            topic=clean_topic,
            context=context_str,
        )
        raw = self._call_llm(prompt)
        fallback_ref = sources[0].filename if sources else "Uploaded material"

        normalized: list[dict[str, Any]] = []
        try:
            items = _extract_json_array(raw)
            allowed_set = set(q_types)
            for item in items:
                norm = _normalize_question_item(item, allowed_set, fallback_ref)
                if norm is not None:
                    normalized.append(norm)
                if len(normalized) >= count:
                    break
        except Exception:
            # If a model returned already-formatted prose instead of JSON, return it transparently with sources.
            if raw and len(raw) > 20 and NOT_FOUND_MESSAGE.lower() not in raw.lower():
                out = f"{raw}\n\n---\n**Sources:** {build_sources_summary(sources)}"
                self._record_trace("generate_quiz", {"topic": clean_topic, "count": count}, t0, "ok_raw", out)
                return out
            msg = "Could not generate structured practice questions from the retrieved material."
            self._record_trace("generate_quiz", {"topic": clean_topic, "count": count}, t0, "parse_error", msg)
            return msg

        if not normalized:
            msg = (
                f"The retrieved material did not contain enough supported facts to generate grounded questions"
                + (f" on '{clean_topic}'." if clean_topic else ".")
            )
            self._record_trace("generate_quiz", {"topic": clean_topic, "count": count}, t0, "no_match", msg)
            return msg

        q_lines = ["### Practice Questions *(Attempt these first before checking the answer key below)*"]
        a_lines = ["### Answer Key & Explanations"]
        type_labels = {
            "mcq": "Multiple Choice",
            "true_false": "True / False",
            "short_answer": "Short Answer",
        }

        for idx, q in enumerate(normalized, start=1):
            t_label = type_labels.get(q["question_type"], "Question")
            q_lines.append(f"\n**Question {idx} ({t_label}):** {q['question']}")
            if q["options"]:
                for opt_idx, opt in enumerate(q["options"]):
                    prefix = chr(ord("A") + opt_idx)
                    q_lines.append(f"- **{prefix}.** {opt}")

            a_lines.append(
                f"\n**Question {idx} Answer:** {q['correct_answer']}\n"
                f"- **Explanation:** {q['explanation']}\n"
                f"- **Source:** {q['source_ref']}"
            )

        out = "\n".join(q_lines) + "\n\n---\n\n" + "\n".join(a_lines) + f"\n\n---\n**Sources:** {build_sources_summary(sources)}"
        self._record_trace("generate_quiz", {"topic": clean_topic, "count": count}, t0, "ok", out)
        return out

    # --- Tool 4: Explain Concept ---

    def explain_concept(self, topic: str) -> str:
        """Retrieve relevant material and explain an academic concept clearly with examples and citations."""
        t0 = time.perf_counter()
        if not isinstance(topic, str) or not topic.strip():
            self._record_trace("explain_concept", {"topic": topic}, t0, "error", "Empty topic")
            raise ValidationError("Concept topic cannot be empty. Provide a concept name to explain.")

        clean_topic = topic.strip()
        chunks, sources, status = self._retrieve_context(clean_topic, allow_broad_fallback=False)
        if status == "empty_kb":
            msg = (
                f"No uploaded study materials are indexed yet to explain '{clean_topic}' from your notes."
            )
            self._record_trace("explain_concept", {"topic": clean_topic}, t0, "empty", msg)
            return msg
        if status != "ok" or not chunks:
            msg = (
                f"Could not find '{clean_topic}' in your uploaded study materials."
            )
            self._record_trace("explain_concept", {"topic": clean_topic}, t0, "no_match", msg)
            return msg

        context_str = "\n\n".join(
            f"[{c.filename} | {_format_location_label(c.page, c.file_type)}]\n{c.text}"
            for c in chunks
        )
        prompt = build_learning_explanation_prompt(
            concept=clean_topic,
            level="intermediate",
            step_by_step=True,
            include_examples=True,
            context=context_str,
        )
        explanation = self._call_llm(prompt) or NOT_FOUND_MESSAGE
        out = f"{explanation}\n\n---\n**Sources:** {build_sources_summary(sources)}"
        self._record_trace("explain_concept", {"topic": clean_topic}, t0, "ok", out)
        return out

    # --- Tool 5: List Uploaded Documents ---

    def list_uploaded_documents(self) -> str:
        """List all study documents currently uploaded/indexed in the student's knowledge base with metadata."""
        t0 = time.perf_counter()
        docs = self.ctx.materials.list_documents(
            user_id=self.ctx.user_id,
            course_id=self.ctx.course_id,
        )
        if self.ctx.document_ids:
            allowed = set(self.ctx.document_ids)
            docs = [d for d in docs if d.id in allowed]

        if not docs:
            msg = (
                "No study documents are currently uploaded in your knowledge base. "
                "You can upload PDF, DOCX, PPTX, TXT, MD, CSV, or XLSX files in Study Materials or attach them in chat."
            )
            self._record_trace("list_uploaded_documents", {}, t0, "empty", msg)
            return msg

        chunk_total = self.ctx.materials.get_user_chunk_count(self.ctx.user_id)
        lines = [f"Found {len(docs)} uploaded document(s) ({chunk_total} total indexed vector chunks):"]
        for idx, doc in enumerate(docs, start=1):
            meta_parts = [
                f"type: {doc.file_type}",
                f"status: {doc.status}",
                f"chunks: {doc.chunk_count}",
            ]
            if doc.page_info:
                meta_parts.append(doc.page_info)
            if doc.course_name:
                meta_parts.append(f"course: {doc.course_name}")
            if doc.subject:
                meta_parts.append(f"subject: {doc.subject}")
            if doc.topic:
                meta_parts.append(f"topic: {doc.topic}")
            lines.append(f"{idx}. **{doc.original_filename}** ({', '.join(meta_parts)})")

        out = "\n".join(lines)
        self._record_trace("list_uploaded_documents", {}, t0, "ok", out)
        return out


def create_study_tools(context: AgentToolContext) -> tuple[StudyToolkit, list[FunctionTool]]:
    """Build a StudyToolkit and its corresponding LlamaIndex FunctionTool list for agent orchestration."""
    toolkit = StudyToolkit(context)

    def search_study_materials(query: str) -> str:
        """Search the student's uploaded study materials in ChromaDB for relevant chunks and source citations."""
        return toolkit.search_study_materials(query=query)

    def summarize_material(topic: str = "") -> str:
        """Retrieve relevant lecture notes and generate a structured summary with definitions, examples, and citations."""
        return toolkit.summarize_material(topic=topic)

    def generate_quiz(topic: str = "", count: int = 5) -> str:
        """Generate grounded practice questions (MCQ, True/False, Short Answer) with separate answers and explanations."""
        return toolkit.generate_quiz(topic=topic, count=count)

    def explain_concept(topic: str) -> str:
        """Retrieve uploaded study material about a concept and explain it in clear, student-friendly language with examples."""
        return toolkit.explain_concept(topic=topic)

    def list_uploaded_documents() -> str:
        """List all currently uploaded and indexed study documents along with their course, format, and chunk metadata."""
        return toolkit.list_uploaded_documents()

    tools: list[FunctionTool] = [
        FunctionTool.from_defaults(
            fn=search_study_materials,
            name="search_study_materials",
            description=(
                "Search the uploaded study materials in ChromaDB for relevant document chunks, "
                "preserving filenames, page/slide numbers, and metadata. Use for factual lookups or finding sections."
            ),
        ),
        FunctionTool.from_defaults(
            fn=summarize_material,
            name="summarize_material",
            description=(
                "Retrieve relevant lecture content and generate a structured academic summary "
                "with key definitions, concepts, examples, and source citations. Pass a topic/chapter or empty string for all materials."
            ),
        ),
        FunctionTool.from_defaults(
            fn=generate_quiz,
            name="generate_quiz",
            description=(
                "Retrieve relevant study material and generate `count` (1-20) practice questions "
                "(MCQ, True/False, Short Answer) with a separate Answer Key and explanations. "
                "Pass a topic or empty string to quiz across uploaded notes."
            ),
        ),
        FunctionTool.from_defaults(
            fn=explain_concept,
            name="explain_concept",
            description=(
                "Retrieve uploaded study material about a specific concept or topic and explain it clearly "
                "in student-friendly language with practical examples and preserved citations."
            ),
        ),
        FunctionTool.from_defaults(
            fn=list_uploaded_documents,
            name="list_uploaded_documents",
            description=(
                "List all currently uploaded and indexed documents in the student's knowledge base "
                "with file types, status, page/slide counts, chunk counts, and course metadata."
            ),
        ),
    ]
    return toolkit, tools
