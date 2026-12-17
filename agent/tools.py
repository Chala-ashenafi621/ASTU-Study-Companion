"""Modular, schema-validated LlamaIndex tool registry and tools for ASTU AI Assistant."""

from __future__ import annotations

import ast
import logging
import math
import operator
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from llama_index.core import QueryBundle, Settings
from llama_index.core.tools import FunctionTool

from config.prompts import (
    DEFAULT_ANSWER_STYLE,
    NOT_FOUND_MESSAGE,
    build_flashcards_prompt,
    build_learning_explanation_prompt,
    build_quiz_prompt,
    build_study_notes_prompt,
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
from services.study_tools import _extract_json_array, _normalize_question_item
from storage.database import utc_now_iso
from utils.error_utils import (
    AgentCancelledError,
    StudyCompanionError,
    ValidationError,
    format_friendly_api_error,
    redact_api_key,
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

_SAFE_MATH_BIN_OPS: dict[type[ast.AST], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_MATH_UNARY_OPS: dict[type[ast.AST], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": lambda *args: sum(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple)) else sum(args),
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "fabs": math.fabs,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "comb": math.comb,
    "perm": math.perm,
    "degrees": math.degrees,
    "radians": math.radians,
    "pow": pow,
}

_SAFE_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_VALID_CODE_FOCUS = {"explain", "debug", "complexity", "review"}

TOOL_ACTION_LABELS: dict[str, str] = {
    "search_study_materials": "Searching your study materials",
    "summarize_material": "Summarizing course materials",
    "generate_quiz": "Generating practice quiz questions",
    "explain_concept": "Explaining concept from your notes",
    "list_uploaded_documents": "Checking uploaded documents",
    "compare_documents": "Comparing information across documents",
    "create_flashcards": "Creating grounded study flashcards",
    "create_revision_notes": "Creating structured revision notes",
    "generate_practice_exam": "Generating timed practice exam",
    "calculate_expression": "Evaluating mathematical expression",
    "analyze_code": "Analyzing code structure and bugs",
    "search_conversation_history": "Searching conversation history",
    "create_study_plan": "Creating structured learning plan",
    "manage_study_tasks": "Managing study plan tasks",
    "delete_study_plan": "Preparing study plan deletion confirmation",
}


def get_tool_action_label(tool_name: str) -> str:
    """Return a clean human-readable status message for a tool execution."""
    return TOOL_ACTION_LABELS.get(tool_name, f"Running {tool_name.replace('_', ' ')}")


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


def _sanitize_for_trace(value: Any, api_key: str | None = None) -> Any:
    """Redact API keys and truncate oversized strings before storing traces."""
    if isinstance(value, str):
        cleaned = redact_api_key(value, api_key)
        return cleaned[:400]
    if isinstance(value, dict):
        return {str(k): _sanitize_for_trace(v, api_key) for k, v in list(value.items())[:20]}
    if isinstance(value, list):
        return [_sanitize_for_trace(v, api_key) for v in value[:20]]
    return value


def _safe_eval_math_expression(expression: str) -> float | int:
    """Safely evaluate a mathematical expression using a strict AST whitelist (never eval/exec)."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValidationError("Mathematical expression cannot be empty.")
    cleaned = expression.strip()
    if len(cleaned) > 300:
        raise ValidationError("Mathematical expression is too long (max 300 characters).")
    # Allow user-friendly caret `^` as exponent only when clearly arithmetic? Better to keep Python `**` or reject unclear syntax.
    normalized = cleaned.replace("×", "*").replace("÷", "/").replace("−", "-")

    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ValidationError(f"Invalid mathematical expression syntax: {exc.msg}") from exc

    def _eval_node(node: ast.AST, depth: int = 0) -> float | int:
        if depth > 25:
            raise ValidationError("Expression nesting depth exceeds safe limit.")
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValidationError("Only numeric constants are allowed in calculations.")
            return node.value
        if isinstance(node, ast.Name):
            if node.id in _SAFE_MATH_CONSTANTS:
                return _SAFE_MATH_CONSTANTS[node.id]
            raise ValidationError(f"Unknown mathematical symbol '{node.id}'.")
        if isinstance(node, ast.UnaryOp):
            op_fn = _SAFE_MATH_UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValidationError("Unsupported unary operator.")
            return op_fn(_eval_node(node.operand, depth + 1))
        if isinstance(node, ast.BinOp):
            op_fn = _SAFE_MATH_BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValidationError("Unsupported binary operator.")
            left = _eval_node(node.left, depth + 1)
            right = _eval_node(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(float(right)) > 1000:
                raise ValidationError("Exponent magnitude exceeds safe bound (max 1000).")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ValidationError("Division or modulo by zero is undefined.")
            return op_fn(left, right)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValidationError("Only direct math function calls without keyword arguments are allowed.")
            fn = _SAFE_MATH_FUNCS.get(node.func.id)
            if fn is None:
                raise ValidationError(f"Unsupported function '{node.func.id}'.")
            if len(node.args) > 10:
                raise ValidationError("Too many arguments in function call.")
            args = [_eval_node(arg, depth + 1) for arg in node.args]
            if node.func.id == "factorial":
                if not args or isinstance(args[0], bool) or not isinstance(args[0], int) or args[0] < 0 or args[0] > 170:
                    raise ValidationError("factorial() requires an integer between 0 and 170.")
            try:
                return fn(*args)
            except (ValueError, OverflowError, ZeroDivisionError, TypeError) as exc:
                raise ValidationError(f"Math domain error in {node.func.id}(): {exc}") from exc
        if isinstance(node, (ast.Tuple, ast.List)):
            if len(node.elts) > 20:
                raise ValidationError("Too many elements in mathematical sequence.")
            return tuple(_eval_node(el, depth + 1) for el in node.elts)  # type: ignore[return-value]
        raise ValidationError(f"Disallowed construct in mathematical expression: {type(node).__name__}.")

    result = _eval_node(tree)
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ValidationError("Calculation resulted in an undefined or infinite value.")
    return result


def _analyze_code_structure(code: str) -> dict[str, Any]:
    """Statically inspect source code (never executes code) for syntax errors, functions, classes, and anti-patterns."""
    lines = code.splitlines()
    summary: dict[str, Any] = {
        "line_count": len(lines),
        "char_count": len(code),
        "python_ast_valid": False,
        "syntax_error": None,
        "functions": [],
        "classes": [],
        "imports": [],
        "warnings": [],
    }
    try:
        tree = ast.parse(code)
        summary["python_ast_valid"] = True
    except SyntaxError as exc:
        summary["syntax_error"] = {
            "line": exc.lineno,
            "offset": exc.offset,
            "message": exc.msg,
            "text": (exc.text or "").strip(),
        }
        return summary

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            summary["functions"].append(
                {
                    "name": node.name,
                    "line": node.lineno,
                    "args": [a.arg for a in node.args.args],
                }
            )
            for default in node.args.defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    summary["warnings"].append(
                        f"Line {node.lineno}: Function `{node.name}` uses a mutable default argument."
                    )
        elif isinstance(node, ast.ClassDef):
            summary["classes"].append({"name": node.name, "line": node.lineno})
        elif isinstance(node, ast.Import):
            for alias in node.names:
                summary["imports"].append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            summary["imports"].append(mod)
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            summary["warnings"].append(f"Line {node.lineno}: Bare `except:` catches system-exiting exceptions.")
        elif isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comp, ast.Constant) and comp.value is None:
                    summary["warnings"].append(f"Line {node.lineno}: Prefer `is None` / `is not None` over `== None`.")

    return summary


@dataclass(frozen=True)
class ToolSpec:
    """Metadata and callable definition for a registered agent tool."""

    name: str
    category: str
    description: str
    action_label: str
    fn: Callable[..., str]
    requires_confirmation: bool = False


class ToolRegistry:
    """Modular registry organizing agent tools by category and generating LlamaIndex FunctionTools."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"Duplicate tool registration: {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def list_specs(self, category: str | None = None) -> list[ToolSpec]:
        specs = list(self._specs.values())
        if category is not None:
            return [s for s in specs if s.category == category]
        return specs

    def action_label_for(self, name: str) -> str:
        spec = self._specs.get(name)
        return spec.action_label if spec is not None else get_tool_action_label(name)

    def to_function_tools(self) -> list[FunctionTool]:
        return [
            FunctionTool.from_defaults(
                fn=spec.fn,
                name=spec.name,
                description=spec.description,
            )
            for spec in self._specs.values()
        ]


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
    qa_service: Any = None
    learning_service: Any = None
    study_tools_service: Any = None
    max_tool_calls: int | None = None
    stop_event: threading.Event | None = None
    allow_sensitive_execution: bool = False
    collected_sources: list[SourceCitation] = field(default_factory=list)
    collected_chunks: list[RetrievedChunk] = field(default_factory=list)
    tool_traces: list[dict[str, Any]] = field(default_factory=list)
    pending_confirmations: list[dict[str, Any]] = field(default_factory=list)

    def check_execution_allowed(self, tool_name: str) -> None:
        """Enforce cooperative stop-signal and per-turn tool-call budget before running a tool."""
        if self.stop_event is not None and self.stop_event.is_set():
            raise AgentCancelledError("Agent execution was stopped by the user.")
        if self.max_tool_calls is not None and len(self.tool_traces) >= self.max_tool_calls:
            raise ValidationError(
                f"Tool call limit ({self.max_tool_calls} per turn) reached before running `{tool_name}`."
            )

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
    """Encapsulates all study, general assistant, planning, and search tools bound safely to a user's workspace."""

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

    def _get_qa_service(self) -> Any:
        if self.ctx.qa_service is not None:
            return self.ctx.qa_service
        from services.qa import QAService

        svc = QAService(
            db=self.ctx.materials.db,
            config=self.ctx.config,
            materials=self.ctx.materials,
        )
        self.ctx.qa_service = svc
        return svc

    def _get_learning_service(self) -> Any:
        if self.ctx.learning_service is not None:
            return self.ctx.learning_service
        from services.learning import LearningService

        svc = LearningService(
            db=self.ctx.materials.db,
            materials=self.ctx.materials,
            qa=self._get_qa_service(),
        )
        self.ctx.learning_service = svc
        return svc

    def _call_llm(self, prompt: str) -> str:
        if self.ctx.stop_event is not None and self.ctx.stop_event.is_set():
            raise AgentCancelledError("Agent execution was stopped by the user.")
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
        document_ids_override: list[str] | None = None,
        compare_documents: bool = False,
    ) -> tuple[list[RetrievedChunk], list[SourceCitation], str]:
        """
        Retrieve relevant document chunks from ChromaDB + hybrid reranking, with safe section fallback.

        Returns `(chunks, sources, status)` where status is `"ok"`, `"empty_kb"`, or `"not_relevant"`.
        """
        indexed_docs = self._list_scoped_indexed_docs()
        if document_ids_override is not None:
            allowed_override = set(document_ids_override)
            indexed_docs = [d for d in indexed_docs if d.id in allowed_override]
        if not indexed_docs:
            return [], [], "empty_kb"

        clean_query = (query or "").strip()
        k = max(1, int(top_k or self.ctx.top_k or self.ctx.config.similarity_top_k))
        doc_ids = [d.id for d in indexed_docs] if (self.ctx.document_ids or document_ids_override is not None) else None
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
                    compare_documents=compare_documents or (len(indexed_docs) > 1 and is_generic),
                )
                reranked = compress_context_nodes(
                    reranked, max_context_chars=self.ctx.config.max_context_chars
                )
                chunks = extract_retrieved_chunks(reranked)
                sources = extract_sources(reranked)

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
        safe_args = _sanitize_for_trace(arguments, self.ctx.config.api_key)
        safe_preview = redact_api_key(output_preview or "", self.ctx.config.api_key)[:260]
        self.ctx.tool_traces.append(
            {
                "tool_name": tool_name,
                "action_label": get_tool_action_label(tool_name),
                "arguments": safe_args,
                "status": status,
                "duration_ms": duration_ms,
                "output_preview": safe_preview,
            }
        )

    def _prepare_tool(self, tool_name: str, arguments: dict[str, Any]) -> float:
        t0 = time.perf_counter()
        try:
            self.ctx.check_execution_allowed(tool_name)
        except Exception as exc:
            status = "cancelled" if isinstance(exc, AgentCancelledError) else "error"
            self._record_trace(tool_name, arguments, t0, status, str(exc))
            raise
        return t0

    # --- Study Tools ---

    def search_study_materials(self, query: str) -> str:
        """Search the student's uploaded study materials in ChromaDB and return relevant excerpts with citations."""
        t0 = self._prepare_tool("search_study_materials", {"query": query})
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
            msg = f"No relevant excerpts matching '{clean_query}' were found in your uploaded study materials."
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

    def summarize_material(self, topic: str = "") -> str:
        """Retrieve relevant lecture content and produce a structured summary with definitions, concepts, examples, and citations."""
        t0 = self._prepare_tool("summarize_material", {"topic": topic})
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
            msg = f"No relevant material about '{clean_topic}' was found in your uploaded study materials to summarize."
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

    def generate_quiz(self, topic: str = "", count: int = 5) -> str:
        """Retrieve relevant study material and generate grounded practice questions with separate answers and explanations."""
        t0 = self._prepare_tool("generate_quiz", {"topic": topic, "count": count})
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
            msg = f"No relevant material about '{clean_topic}' was found in your uploaded notes to generate grounded questions."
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
            if raw and len(raw) > 20 and NOT_FOUND_MESSAGE.lower() not in raw.lower():
                out = f"{raw}\n\n---\n**Sources:** {build_sources_summary(sources)}"
                self._record_trace("generate_quiz", {"topic": clean_topic, "count": count}, t0, "ok_raw", out)
                return out
            msg = "Could not generate structured practice questions from the retrieved material."
            self._record_trace("generate_quiz", {"topic": clean_topic, "count": count}, t0, "parse_error", msg)
            return msg

        if not normalized:
            msg = (
                "The retrieved material did not contain enough supported facts to generate grounded questions"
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

    def explain_concept(self, topic: str) -> str:
        """Retrieve relevant material and explain an academic concept clearly with examples and citations."""
        t0 = self._prepare_tool("explain_concept", {"topic": topic})
        if not isinstance(topic, str) or not topic.strip():
            self._record_trace("explain_concept", {"topic": topic}, t0, "error", "Empty topic")
            raise ValidationError("Concept topic cannot be empty. Provide a concept name to explain.")

        clean_topic = topic.strip()
        chunks, sources, status = self._retrieve_context(clean_topic, allow_broad_fallback=False)
        if status == "empty_kb":
            msg = f"No uploaded study materials are indexed yet to explain '{clean_topic}' from your notes."
            self._record_trace("explain_concept", {"topic": clean_topic}, t0, "empty", msg)
            return msg
        if status != "ok" or not chunks:
            msg = f"Could not find '{clean_topic}' in your uploaded study materials."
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

    def list_uploaded_documents(self) -> str:
        """List all study documents currently uploaded/indexed in the student's knowledge base with metadata."""
        t0 = self._prepare_tool("list_uploaded_documents", {})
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
                "You can upload PDF, DOCX, PPTX, TXT, MD, CSV, or XLSX files in Knowledge Base or attach them in chat."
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

    def compare_documents(self, topic: str, document_names: str = "") -> str:
        """Compare and contrast how a topic is covered across two or more uploaded study documents."""
        t0 = self._prepare_tool("compare_documents", {"topic": topic, "document_names": document_names})
        if not isinstance(topic, str) or not topic.strip():
            self._record_trace("compare_documents", {"topic": topic}, t0, "error", "Empty topic")
            raise ValidationError("Comparison topic cannot be empty.")
        if document_names is not None and not isinstance(document_names, str):
            self._record_trace("compare_documents", {"topic": topic}, t0, "error", "Invalid document_names")
            raise ValidationError("document_names must be a comma-separated string of filenames.")

        clean_topic = topic.strip()
        indexed_docs = self._list_scoped_indexed_docs()
        if len(indexed_docs) < 2:
            msg = (
                f"At least 2 indexed documents are required to compare across documents "
                f"(found {len(indexed_docs)})."
            )
            self._record_trace("compare_documents", {"topic": clean_topic}, t0, "empty", msg)
            return msg

        doc_ids_filter: list[str] | None = None
        clean_names = (document_names or "").strip()
        if clean_names:
            requested_terms = [n.strip().lower() for n in clean_names.split(",") if n.strip()]
            matched = [
                d for d in indexed_docs
                if any(term in d.original_filename.lower() for term in requested_terms)
            ]
            if len(matched) < 2:
                msg = (
                    f"Could not match at least 2 indexed documents for '{clean_names}'. "
                    f"Available indexed documents: {', '.join(d.original_filename for d in indexed_docs)}."
                )
                self._record_trace(
                    "compare_documents",
                    {"topic": clean_topic, "document_names": clean_names},
                    t0,
                    "no_match",
                    msg,
                )
                return msg
            doc_ids_filter = [d.id for d in matched]
            target_docs = matched
        else:
            target_docs = indexed_docs

        per_doc_chunks: list[RetrievedChunk] = []
        per_doc_sources: list[SourceCitation] = []
        for doc in target_docs[:5]:
            c_list, s_list, status = self._retrieve_context(
                clean_topic,
                top_k=max(2, self.ctx.top_k // 2 + 1),
                allow_broad_fallback=True,
                document_ids_override=[doc.id],
                compare_documents=True,
            )
            if status == "ok":
                per_doc_chunks.extend(c_list)
                per_doc_sources.extend(s_list)

        if len({c.filename for c in per_doc_chunks}) < 2:
            msg = (
                f"Found relevant excerpts on '{clean_topic}' in fewer than 2 documents, "
                "so a multi-document comparison cannot be grounded across multiple sources."
            )
            self._record_trace("compare_documents", {"topic": clean_topic}, t0, "no_match", msg)
            return msg

        context_str = "\n\n".join(
            f"[{c.filename} | {_format_location_label(c.page, c.file_type)}]\n{c.text}"
            for c in per_doc_chunks
        )
        prompt = (
            "You are ASTU AI Assistant. Compare and contrast the topic across the uploaded documents below.\n"
            "Rules:\n"
            "1. Use ONLY the provided excerpts.\n"
            "2. Organize clearly into: **Similarities**, **Differences / Complementary Details**, and **Source Breakdown**.\n"
            "3. Cite exact filenames and page/slide/section labels inline.\n"
            f"4. Do NOT fabricate claims not supported by the excerpts.\n\n"
            f"Topic to Compare: {clean_topic}\n\n"
            f"Document Excerpts:\n{context_str}\n\n"
            "Structured Comparison:"
        )
        comparison = self._call_llm(prompt) or NOT_FOUND_MESSAGE
        out = f"{comparison}\n\n---\n**Sources:** {build_sources_summary(per_doc_sources)}"
        self._record_trace(
            "compare_documents",
            {"topic": clean_topic, "document_names": clean_names},
            t0,
            "ok",
            out,
        )
        return out

    def create_flashcards(self, topic: str = "", count: int = 6) -> str:
        """Generate grounded study flashcards from uploaded materials and save them to the user's flashcard deck."""
        t0 = self._prepare_tool("create_flashcards", {"topic": topic, "count": count})
        if topic is not None and not isinstance(topic, str):
            self._record_trace("create_flashcards", {"topic": topic, "count": count}, t0, "error", "Invalid topic")
            raise ValidationError("Topic must be a text string.")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 20:
            self._record_trace("create_flashcards", {"topic": topic, "count": count}, t0, "error", "Invalid count")
            raise ValidationError("Flashcard count must be an integer between 1 and 20.")

        clean_topic = (topic or "").strip()
        chunks, sources, status = self._retrieve_context(
            clean_topic or "uploaded notes",
            top_k=max(self.ctx.top_k, 6),
            allow_broad_fallback=True,
        )
        if status == "empty_kb":
            msg = "Cannot create flashcards because no indexed study materials were found."
            self._record_trace("create_flashcards", {"topic": clean_topic, "count": count}, t0, "empty", msg)
            return msg
        if status != "ok" or not chunks:
            msg = f"No relevant study material about '{clean_topic}' was found to create flashcards."
            self._record_trace("create_flashcards", {"topic": clean_topic, "count": count}, t0, "no_match", msg)
            return msg

        context_str = "\n\n".join(
            f"[{c.filename} | {_format_location_label(c.page, c.file_type)}]\n{c.text}"
            for c in chunks
        )
        prompt = build_flashcards_prompt(num_cards=count, topic=clean_topic, context=context_str)
        raw = self._call_llm(prompt)
        fallback_ref = sources[0].filename if sources else "Uploaded material"

        cards: list[dict[str, str]] = []
        try:
            items = _extract_json_array(raw)
            for item in items[:count]:
                q = str(item.get("question") or "").strip()
                a = str(item.get("answer") or item.get("correct_answer") or "").strip()
                if not q or not a:
                    continue
                cards.append(
                    {
                        "question": q,
                        "answer": a,
                        "topic": str(item.get("topic") or clean_topic or "General").strip()[:80],
                        "source_ref": str(item.get("source_ref") or fallback_ref).strip()[:160],
                    }
                )
        except Exception:
            cards = []

        if not cards:
            msg = "Could not extract grounded flashcards from the retrieved material."
            self._record_trace("create_flashcards", {"topic": clean_topic, "count": count}, t0, "parse_error", msg)
            return msg

        # Persist flashcards into the user's flashcard table
        now = utc_now_iso()
        doc_id = chunks[0].document_id if chunks else None
        resolved_course_id = self.ctx.course_id
        with self.ctx.materials.db.transaction() as conn:
            for card in cards:
                conn.execute(
                    """
                    INSERT INTO flashcards (
                        id, user_id, course_id, document_id, topic, question, answer,
                        mastery_status, source_ref, review_count, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'learning', ?, 0, ?, ?)
                    """,
                    (
                        uuid.uuid4().hex,
                        self.ctx.user_id,
                        resolved_course_id,
                        doc_id,
                        card["topic"],
                        card["question"],
                        card["answer"],
                        card["source_ref"],
                        now,
                        now,
                    ),
                )

        lines = [f"Created and saved **{len(cards)}** grounded flashcard(s):"]
        for idx, card in enumerate(cards, start=1):
            lines.append(
                f"\n**Card {idx}** *({card['topic']} · {card['source_ref']})*\n"
                f"- **Q:** {card['question']}\n"
                f"- **A:** {card['answer']}"
            )
        lines.append(f"\n---\n**Sources:** {build_sources_summary(sources)}")
        out = "\n".join(lines)
        self._record_trace("create_flashcards", {"topic": clean_topic, "count": count}, t0, "ok", out)
        return out

    def create_revision_notes(self, topic: str = "", chapter: str = "") -> str:
        """Generate structured revision notes from uploaded materials and save them to the user's study notes."""
        t0 = self._prepare_tool("create_revision_notes", {"topic": topic, "chapter": chapter})
        if (topic is not None and not isinstance(topic, str)) or (chapter is not None and not isinstance(chapter, str)):
            self._record_trace("create_revision_notes", {"topic": topic, "chapter": chapter}, t0, "error", "Invalid types")
            raise ValidationError("Topic and chapter must be text strings.")

        clean_topic = (topic or "").strip()
        clean_chapter = (chapter or "").strip()
        query = " ".join(p for p in (clean_topic, clean_chapter) if p).strip() or "uploaded notes"

        chunks, sources, status = self._retrieve_context(
            query,
            top_k=max(self.ctx.top_k, 6),
            allow_broad_fallback=True,
        )
        if status == "empty_kb":
            msg = "Cannot create revision notes because no indexed study materials were found."
            self._record_trace("create_revision_notes", {"topic": clean_topic, "chapter": clean_chapter}, t0, "empty", msg)
            return msg
        if status != "ok" or not chunks:
            msg = f"No relevant study material was found for '{query}'."
            self._record_trace("create_revision_notes", {"topic": clean_topic, "chapter": clean_chapter}, t0, "no_match", msg)
            return msg

        context_str = "\n\n".join(
            f"[{c.filename} | {_format_location_label(c.page, c.file_type)}]\n{c.text}"
            for c in chunks
        )
        prompt = build_study_notes_prompt(topic=clean_topic or clean_chapter, context=context_str)
        notes_text = self._call_llm(prompt) or NOT_FOUND_MESSAGE

        note_title = f"Revision Notes: {clean_topic or clean_chapter or chunks[0].filename}"[:120]
        now = utc_now_iso()
        note_id = uuid.uuid4().hex
        src_dicts = [
            {
                "filename": s.filename,
                "page": s.page,
                "file_type": s.file_type,
                "document_id": s.document_id,
                "course_name": s.course_name,
            }
            for s in sources
        ]
        import json

        with self.ctx.materials.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO saved_materials (
                    id, user_id, document_id, conversation_id, course_id, topic, chapter,
                    note_type, title, content, sources_json, created_at, updated_at
                )
                VALUES (?, ?, ?, NULL, ?, ?, ?, 'study_note', ?, ?, ?, ?, ?)
                """,
                (
                    note_id,
                    self.ctx.user_id,
                    chunks[0].document_id,
                    self.ctx.course_id,
                    clean_topic[:80],
                    clean_chapter[:80],
                    note_title,
                    notes_text,
                    json.dumps(src_dicts),
                    now,
                    now,
                ),
            )

        out = (
            f"Saved **{note_title}** (ID: `{note_id[:8]}`):\n\n"
            f"{notes_text}\n\n---\n**Sources:** {build_sources_summary(sources)}"
        )
        self._record_trace("create_revision_notes", {"topic": clean_topic, "chapter": clean_chapter}, t0, "ok", out)
        return out

    def generate_practice_exam(
        self,
        topic: str = "",
        count: int = 6,
        difficulty: str = "medium",
        time_limit_minutes: int = 20,
    ) -> str:
        """Generate a grounded practice exam from uploaded study materials and persist it to the database."""
        t0 = self._prepare_tool(
            "generate_practice_exam",
            {"topic": topic, "count": count, "difficulty": difficulty, "time_limit_minutes": time_limit_minutes},
        )
        if topic is not None and not isinstance(topic, str):
            raise ValidationError("Topic must be a text string.")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 25:
            raise ValidationError("Practice exam question count must be an integer between 1 and 25.")
        clean_diff = (difficulty or "medium").strip().lower()
        if clean_diff not in {"easy", "medium", "hard"}:
            raise ValidationError("Difficulty must be 'easy', 'medium', or 'hard'.")
        if isinstance(time_limit_minutes, bool) or not isinstance(time_limit_minutes, int) or time_limit_minutes < 0 or time_limit_minutes > 180:
            raise ValidationError("time_limit_minutes must be an integer between 0 and 180.")

        clean_topic = (topic or "").strip()
        chunks, sources, status = self._retrieve_context(
            clean_topic or "uploaded notes",
            top_k=max(self.ctx.top_k, 6),
            allow_broad_fallback=True,
        )
        if status == "empty_kb":
            msg = "Cannot generate a practice exam because no indexed study materials were found."
            self._record_trace("generate_practice_exam", {"topic": clean_topic}, t0, "empty", msg)
            return msg
        if status != "ok" or not chunks:
            msg = f"No relevant material about '{clean_topic}' was found to build a practice exam."
            self._record_trace("generate_practice_exam", {"topic": clean_topic}, t0, "no_match", msg)
            return msg

        context_str = "\n\n".join(
            f"[{c.filename} | {_format_location_label(c.page, c.file_type)}]\n{c.text}"
            for c in chunks
        )
        q_types = ["mcq", "true_false", "short_answer"]
        prompt = build_quiz_prompt(
            num_questions=count,
            question_types=q_types,
            difficulty=clean_diff,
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
            normalized = []

        if not normalized:
            msg = "Could not generate a structured practice exam from the retrieved material."
            self._record_trace("generate_practice_exam", {"topic": clean_topic}, t0, "parse_error", msg)
            return msg

        import json

        exam_id = uuid.uuid4().hex
        now = utc_now_iso()
        exam_title = f"Practice Exam: {clean_topic or chunks[0].filename}"[:120]
        doc_ids = list(dict.fromkeys(c.document_id for c in chunks if c.document_id))
        src_dicts = [{"filename": s.filename, "page": s.page, "file_type": s.file_type} for s in sources]
        with self.ctx.materials.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO practice_exams (
                    id, user_id, course_id, document_ids_json, title, topic, difficulty,
                    question_types_json, time_limit_minutes, questions_json, sources_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exam_id,
                    self.ctx.user_id,
                    self.ctx.course_id,
                    json.dumps(doc_ids),
                    exam_title,
                    clean_topic[:80],
                    clean_diff,
                    json.dumps(q_types),
                    time_limit_minutes,
                    json.dumps(normalized),
                    json.dumps(src_dicts),
                    now,
                ),
            )

        q_lines = [
            f"### {exam_title} *(Difficulty: {clean_diff.title()} · Time Limit: {time_limit_minutes} min · Saved ID: `{exam_id[:8]}`)*"
        ]
        a_lines = ["### Exam Answer Key & Explanations"]
        for idx, q in enumerate(normalized, start=1):
            q_lines.append(f"\n**Q{idx} ({q['question_type']}):** {q['question']}")
            for opt_idx, opt in enumerate(q["options"]):
                q_lines.append(f"- **{chr(65 + opt_idx)}.** {opt}")
            a_lines.append(
                f"\n**Q{idx} Answer:** {q['correct_answer']}\n"
                f"- **Explanation:** {q['explanation']} *(Source: {q['source_ref']})*"
            )

        out = "\n".join(q_lines) + "\n\n---\n\n" + "\n".join(a_lines) + f"\n\n---\n**Sources:** {build_sources_summary(sources)}"
        self._record_trace("generate_practice_exam", {"topic": clean_topic, "count": count}, t0, "ok", out)
        return out

    # --- General Assistant, Search & Planning Tools ---

    def calculate_expression(self, expression: str) -> str:
        """Safely evaluate a mathematical expression (arithmetic, powers, roots, trigonometry, logs, combinatorics)."""
        t0 = self._prepare_tool("calculate_expression", {"expression": expression})
        try:
            value = _safe_eval_math_expression(expression)
        except ValidationError as exc:
            self._record_trace("calculate_expression", {"expression": expression}, t0, "error", str(exc))
            raise
        if isinstance(value, float) and value.is_integer():
            formatted = str(int(value))
        elif isinstance(value, float):
            formatted = f"{value:.10g}"
        else:
            formatted = str(value)
        out = f"`{expression.strip()}` = **{formatted}**"
        self._record_trace("calculate_expression", {"expression": expression.strip()}, t0, "ok", out)
        return out

    def analyze_code(self, code: str, focus: str = "explain") -> str:
        """Statically analyze code structure, syntax errors, potential bugs, or time/space complexity without executing it."""
        t0 = self._prepare_tool("analyze_code", {"code": code, "focus": focus})
        if not isinstance(code, str) or not code.strip():
            self._record_trace("analyze_code", {"focus": focus}, t0, "error", "Empty code")
            raise ValidationError("Code snippet cannot be empty.")
        if len(code) > 12000:
            self._record_trace("analyze_code", {"focus": focus}, t0, "error", "Code too long")
            raise ValidationError("Code snippet is too large (max 12,000 characters).")
        clean_focus = (focus or "explain").strip().lower()
        if clean_focus not in _VALID_CODE_FOCUS:
            self._record_trace("analyze_code", {"focus": focus}, t0, "error", "Invalid focus")
            raise ValidationError(f"Focus must be one of: {', '.join(sorted(_VALID_CODE_FOCUS))}.")

        static = _analyze_code_structure(code)
        lines = [
            f"### Static Code Inspection ({static['line_count']} lines, focus: `{clean_focus}`)",
        ]
        if static["syntax_error"]:
            se = static["syntax_error"]
            lines.append(
                f"- **Python Syntax Check:** Failed at line {se['line']} (col {se['offset']}): `{se['message']}`"
                + (f" — `{se['text']}`" if se["text"] else "")
            )
        elif static["python_ast_valid"]:
            fn_names = ", ".join(f"`{f['name']}({', '.join(f['args'])})`" for f in static["functions"]) or "none"
            cls_names = ", ".join(f"`{c['name']}`" for c in static["classes"]) or "none"
            lines.append(f"- **Python Syntax Check:** Valid AST")
            lines.append(f"- **Functions:** {fn_names}")
            lines.append(f"- **Classes:** {cls_names}")
            if static["warnings"]:
                lines.append("- **Static Warnings:**")
                for w in static["warnings"]:
                    lines.append(f"  - {w}")

        prompt = (
            "You are ASTU AI Assistant analyzing student code statically (DO NOT claim you executed the code).\n"
            f"Analysis Focus: {clean_focus}\n"
            f"Static Inspection Findings:\n{chr(10).join(lines)}\n\n"
            f"Code:\n```\n{code.strip()}\n```\n\n"
            "Provide a clear, accurate technical response covering logic, bugs/edge cases, and complexity or fixes as requested:"
        )
        llm_analysis = self._call_llm(prompt)
        out = "\n".join(lines) + f"\n\n{llm_analysis}"
        self._record_trace("analyze_code", {"focus": clean_focus, "lines": static["line_count"]}, t0, "ok", out)
        return out

    def search_conversation_history(self, query: str, include_archived: bool = False) -> str:
        """Search the authenticated user's past conversation titles and messages."""
        t0 = self._prepare_tool("search_conversation_history", {"query": query, "include_archived": include_archived})
        if not isinstance(query, str) or not query.strip():
            self._record_trace("search_conversation_history", {"query": query}, t0, "error", "Empty query")
            raise ValidationError("Conversation search query cannot be empty.")

        clean_query = query.strip()
        qa_svc = self._get_qa_service()
        hits = qa_svc.search_conversations(
            user_id=self.ctx.user_id,
            query=clean_query,
            include_archived=bool(include_archived),
        )
        if not hits:
            msg = f"No past conversations matching '{clean_query}' were found."
            self._record_trace("search_conversation_history", {"query": clean_query}, t0, "no_match", msg)
            return msg

        lines = [f"Found {len(hits)} matching conversation(s) for '{clean_query}':"]
        for idx, hit in enumerate(hits[:10], start=1):
            conv = hit.conversation
            arch_tag = " [archived]" if conv.is_archived else ""
            snippet = f" — _{hit.matched_snippet}_" if hit.matched_snippet else ""
            lines.append(f"{idx}. **{conv.title}** (`{conv.id[:8]}`{arch_tag}){snippet}")

        out = "\n".join(lines)
        self._record_trace("search_conversation_history", {"query": clean_query}, t0, "ok", out)
        return out

    def create_study_plan(
        self,
        title: str,
        goal: str,
        topic: str = "",
        target_date: str = "",
        activities: list[str] | None = None,
    ) -> str:
        """Create and save a structured learning plan with checklist tasks for the student."""
        t0 = self._prepare_tool(
            "create_study_plan",
            {"title": title, "goal": goal, "topic": topic, "target_date": target_date, "activities": activities},
        )
        if not isinstance(title, str) or not title.strip():
            self._record_trace("create_study_plan", {"title": title}, t0, "error", "Empty title")
            raise ValidationError("Study plan title cannot be empty.")
        if not isinstance(goal, str) or not goal.strip():
            self._record_trace("create_study_plan", {"title": title, "goal": goal}, t0, "error", "Empty goal")
            raise ValidationError("Study plan goal cannot be empty.")

        clean_activities: list[str] = []
        if activities is not None:
            if not isinstance(activities, list):
                raise ValidationError("activities must be a list of task strings.")
            clean_activities = [str(a).strip() for a in activities if str(a).strip()][:20]

        learning_svc = self._get_learning_service()
        plan = learning_svc.create_study_plan(
            user_id=self.ctx.user_id,
            title=title,
            goal=goal,
            course_id=self.ctx.course_id,
            topic=topic or "",
            target_date=target_date or "",
            activities=clean_activities,
        )
        lines = [
            f"Created study plan **{plan.title}** (ID: `{plan.id}`)",
            f"- **Goal:** {plan.goal}",
        ]
        if plan.topic:
            lines.append(f"- **Topic:** {plan.topic}")
        if plan.target_date:
            lines.append(f"- **Target Date:** {plan.target_date}")
        if plan.activities:
            lines.append(f"- **Tasks ({len(plan.activities)}):**")
            for act in plan.activities:
                lines.append(f"  - [ ] {act.title} *(task ID: `{act.id}`)*")
        out = "\n".join(lines)
        self._record_trace("create_study_plan", {"title": plan.title, "tasks": len(plan.activities)}, t0, "ok", out)
        return out

    def manage_study_tasks(
        self,
        action: str = "list_plans",
        plan_id: str = "",
        activity_id: str = "",
        activity_title: str = "",
        completed: bool = True,
    ) -> str:
        """List study plans, add tasks to a plan, or mark tasks as completed/incomplete."""
        t0 = self._prepare_tool(
            "manage_study_tasks",
            {"action": action, "plan_id": plan_id, "activity_id": activity_id, "activity_title": activity_title},
        )
        clean_action = (action or "list_plans").strip().lower()
        learning_svc = self._get_learning_service()

        if clean_action == "list_plans":
            plans = learning_svc.list_study_plans(self.ctx.user_id)
            if not plans:
                msg = "You do not have any saved study plans yet."
                self._record_trace("manage_study_tasks", {"action": clean_action}, t0, "empty", msg)
                return msg
            lines = [f"Found {len(plans)} study plan(s):"]
            for p in plans:
                lines.append(f"\n- **{p.title}** (ID: `{p.id}`, progress: {p.progress_pct}% — {p.completed_count}/{len(p.activities)} done)")
                for act in p.activities:
                    mark = "x" if act.completed else " "
                    lines.append(f"  - [{mark}] {act.title} *(task ID: `{act.id}`)*")
            out = "\n".join(lines)
            self._record_trace("manage_study_tasks", {"action": clean_action}, t0, "ok", out)
            return out

        if clean_action == "add_task":
            if not plan_id.strip() or not activity_title.strip():
                raise ValidationError("Both plan_id and activity_title are required to add a study task.")
            plan = learning_svc.add_plan_activity(self.ctx.user_id, plan_id.strip(), activity_title.strip())
            out = f"Added task '{activity_title.strip()}' to study plan **{plan.title}** ({plan.completed_count}/{len(plan.activities)} done)."
            self._record_trace("manage_study_tasks", {"action": clean_action, "plan_id": plan_id.strip()}, t0, "ok", out)
            return out

        if clean_action in {"complete_task", "uncomplete_task"}:
            if not activity_id.strip():
                raise ValidationError("activity_id is required to update task completion.")
            target_done = True if clean_action == "complete_task" else bool(completed)
            if clean_action == "uncomplete_task":
                target_done = False
            plan = learning_svc.toggle_activity_completed(self.ctx.user_id, activity_id.strip(), target_done)
            state_txt = "completed" if target_done else "incomplete"
            out = f"Marked task `{activity_id.strip()}` as **{state_txt}** in **{plan.title}** ({plan.progress_pct}% complete)."
            self._record_trace("manage_study_tasks", {"action": clean_action, "activity_id": activity_id.strip()}, t0, "ok", out)
            return out

        self._record_trace("manage_study_tasks", {"action": clean_action}, t0, "error", "Unsupported action")
        raise ValidationError("Unsupported action. Use 'list_plans', 'add_task', 'complete_task', or 'uncomplete_task'.")

    def delete_study_plan(self, plan_id: str, confirmed: bool = False) -> str:
        """Delete a study plan permanently. Always requires explicit user confirmation before executing."""
        t0 = self._prepare_tool("delete_study_plan", {"plan_id": plan_id, "confirmed": confirmed})
        clean_id = (plan_id or "").strip()
        if not clean_id:
            self._record_trace("delete_study_plan", {"plan_id": plan_id}, t0, "error", "Empty plan_id")
            raise ValidationError("plan_id is required to delete a study plan.")

        learning_svc = self._get_learning_service()
        plan = learning_svc.get_study_plan(self.ctx.user_id, clean_id)

        # Enforce server-side explicit user confirmation; LLM cannot bypass by passing confirmed=True.
        if not self.ctx.allow_sensitive_execution:
            action_id = uuid.uuid4().hex
            pending_item = {
                "action_id": action_id,
                "tool_name": "delete_study_plan",
                "arguments": {"plan_id": plan.id},
                "summary": f"Permanently delete study plan '{plan.title}' ({len(plan.activities)} task(s)).",
                "status": "pending",
            }
            self.ctx.pending_confirmations.append(pending_item)
            msg = (
                f"Confirmation required before permanently deleting study plan **{plan.title}** (`{plan.id}`). "
                "Ask the user to confirm or cancel using the confirmation prompt in chat."
            )
            self._record_trace("delete_study_plan", {"plan_id": plan.id}, t0, "confirmation_required", msg)
            return msg

        learning_svc.delete_study_plan(self.ctx.user_id, plan.id)
        out = f"Study plan **{plan.title}** (`{plan.id}`) has been permanently deleted."
        self._record_trace("delete_study_plan", {"plan_id": plan.id}, t0, "ok", out)
        return out


def build_tool_registry(
    context: AgentToolContext,
    include_extended: bool = True,
) -> tuple[StudyToolkit, ToolRegistry]:
    """Build a modular ToolRegistry populated with validated study and assistant tools."""
    toolkit = StudyToolkit(context)
    registry = ToolRegistry()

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

    registry.register(
        ToolSpec(
            name="search_study_materials",
            category="study",
            action_label=TOOL_ACTION_LABELS["search_study_materials"],
            description=(
                "Search the uploaded study materials in ChromaDB for relevant document chunks, "
                "preserving filenames, page/slide numbers, and metadata. Use for factual lookups or finding sections."
            ),
            fn=search_study_materials,
        )
    )
    registry.register(
        ToolSpec(
            name="summarize_material",
            category="study",
            action_label=TOOL_ACTION_LABELS["summarize_material"],
            description=(
                "Retrieve relevant lecture content and generate a structured academic summary "
                "with key definitions, concepts, examples, and source citations. Pass a topic/chapter or empty string for all materials."
            ),
            fn=summarize_material,
        )
    )
    registry.register(
        ToolSpec(
            name="generate_quiz",
            category="study",
            action_label=TOOL_ACTION_LABELS["generate_quiz"],
            description=(
                "Retrieve relevant study material and generate `count` (1-20) practice questions "
                "(MCQ, True/False, Short Answer) with a separate Answer Key and explanations. "
                "Pass a topic or empty string to quiz across uploaded notes."
            ),
            fn=generate_quiz,
        )
    )
    registry.register(
        ToolSpec(
            name="explain_concept",
            category="study",
            action_label=TOOL_ACTION_LABELS["explain_concept"],
            description=(
                "Retrieve uploaded study material about a specific concept or topic and explain it clearly "
                "in student-friendly language with practical examples and preserved citations."
            ),
            fn=explain_concept,
        )
    )
    registry.register(
        ToolSpec(
            name="list_uploaded_documents",
            category="study",
            action_label=TOOL_ACTION_LABELS["list_uploaded_documents"],
            description=(
                "List all currently uploaded and indexed documents in the student's knowledge base "
                "with file types, status, page/slide counts, chunk counts, and course metadata."
            ),
            fn=list_uploaded_documents,
        )
    )

    if include_extended:
        def compare_documents(topic: str, document_names: str = "") -> str:
            """Compare and contrast how a topic is covered across multiple uploaded documents with citations."""
            return toolkit.compare_documents(topic=topic, document_names=document_names)

        def create_flashcards(topic: str = "", count: int = 6) -> str:
            """Create and save grounded Q&A study flashcards from uploaded materials."""
            return toolkit.create_flashcards(topic=topic, count=count)

        def create_revision_notes(topic: str = "", chapter: str = "") -> str:
            """Generate and save structured Markdown revision notes from uploaded materials."""
            return toolkit.create_revision_notes(topic=topic, chapter=chapter)

        def generate_practice_exam(
            topic: str = "",
            count: int = 6,
            difficulty: str = "medium",
            time_limit_minutes: int = 20,
        ) -> str:
            """Generate and save a grounded practice exam with difficulty, time limit, and answer key."""
            return toolkit.generate_practice_exam(
                topic=topic,
                count=count,
                difficulty=difficulty,
                time_limit_minutes=time_limit_minutes,
            )

        def calculate_expression(expression: str) -> str:
            """Safely evaluate a mathematical expression (+, -, *, /, //, %, **, sqrt, sin, cos, log, factorial, pi, e)."""
            return toolkit.calculate_expression(expression=expression)

        def analyze_code(code: str, focus: str = "explain") -> str:
            """Statically inspect and explain/debug code without executing it. focus: explain, debug, complexity, or review."""
            return toolkit.analyze_code(code=code, focus=focus)

        def search_conversation_history(query: str, include_archived: bool = False) -> str:
            """Search the user's past conversation titles and messages for a keyword or topic."""
            return toolkit.search_conversation_history(query=query, include_archived=include_archived)

        def create_study_plan(
            title: str,
            goal: str,
            topic: str = "",
            target_date: str = "",
            activities: list[str] | None = None,
        ) -> str:
            """Create and save a structured study plan with checklist tasks."""
            return toolkit.create_study_plan(
                title=title,
                goal=goal,
                topic=topic,
                target_date=target_date,
                activities=activities,
            )

        def manage_study_tasks(
            action: str = "list_plans",
            plan_id: str = "",
            activity_id: str = "",
            activity_title: str = "",
            completed: bool = True,
        ) -> str:
            """List study plans or add/complete/uncomplete tasks ('list_plans', 'add_task', 'complete_task', 'uncomplete_task')."""
            return toolkit.manage_study_tasks(
                action=action,
                plan_id=plan_id,
                activity_id=activity_id,
                activity_title=activity_title,
                completed=completed,
            )

        def delete_study_plan(plan_id: str, confirmed: bool = False) -> str:
            """Request permanent deletion of a study plan (requires explicit user confirmation in UI)."""
            return toolkit.delete_study_plan(plan_id=plan_id, confirmed=confirmed)

        registry.register(
            ToolSpec(
                name="compare_documents",
                category="study",
                action_label=TOOL_ACTION_LABELS["compare_documents"],
                description=(
                    "Compare and contrast a topic across two or more uploaded study documents, "
                    "highlighting similarities, differences, and citations per source."
                ),
                fn=compare_documents,
            )
        )
        registry.register(
            ToolSpec(
                name="create_flashcards",
                category="study",
                action_label=TOOL_ACTION_LABELS["create_flashcards"],
                description=(
                    "Generate `count` (1-20) grounded Q&A study flashcards from uploaded materials "
                    "and save them to the student's flashcard deck."
                ),
                fn=create_flashcards,
            )
        )
        registry.register(
            ToolSpec(
                name="create_revision_notes",
                category="study",
                action_label=TOOL_ACTION_LABELS["create_revision_notes"],
                description=(
                    "Generate structured Markdown revision notes with key definitions, formulas, and citations, "
                    "and save them to the student's study notes."
                ),
                fn=create_revision_notes,
            )
        )
        registry.register(
            ToolSpec(
                name="generate_practice_exam",
                category="study",
                action_label=TOOL_ACTION_LABELS["generate_practice_exam"],
                description=(
                    "Generate and save a grounded practice exam (`count` 1-25, `difficulty` easy/medium/hard, "
                    "`time_limit_minutes` 0-180) with answer key and source citations."
                ),
                fn=generate_practice_exam,
            )
        )
        registry.register(
            ToolSpec(
                name="calculate_expression",
                category="general",
                action_label=TOOL_ACTION_LABELS["calculate_expression"],
                description=(
                    "Safely evaluate exact mathematical expressions including arithmetic, powers, roots, "
                    "logarithms, trigonometry, combinatorics (`comb`, `perm`, `factorial`), `pi`, and `e`."
                ),
                fn=calculate_expression,
            )
        )
        registry.register(
            ToolSpec(
                name="analyze_code",
                category="general",
                action_label=TOOL_ACTION_LABELS["analyze_code"],
                description=(
                    "Statically inspect and explain or debug student code snippets (Python AST syntax/lint check + analysis) "
                    "without executing code. focus: 'explain', 'debug', 'complexity', or 'review'."
                ),
                fn=analyze_code,
            )
        )
        registry.register(
            ToolSpec(
                name="search_conversation_history",
                category="search",
                action_label=TOOL_ACTION_LABELS["search_conversation_history"],
                description=(
                    "Search the student's own previous chat conversations and messages by keyword or topic."
                ),
                fn=search_conversation_history,
            )
        )
        registry.register(
            ToolSpec(
                name="create_study_plan",
                category="planning",
                action_label=TOOL_ACTION_LABELS["create_study_plan"],
                description=(
                    "Create and persist a structured learning plan with a title, goal, optional topic/target_date, "
                    "and list of study task activities."
                ),
                fn=create_study_plan,
            )
        )
        registry.register(
            ToolSpec(
                name="manage_study_tasks",
                category="planning",
                action_label=TOOL_ACTION_LABELS["manage_study_tasks"],
                description=(
                    "Organize study tasks: list existing study plans ('list_plans'), add a task ('add_task'), "
                    "or mark a task done/undone ('complete_task', 'uncomplete_task')."
                ),
                fn=manage_study_tasks,
            )
        )
        registry.register(
            ToolSpec(
                name="delete_study_plan",
                category="planning",
                action_label=TOOL_ACTION_LABELS["delete_study_plan"],
                description=(
                    "Permanently delete a saved study plan by plan_id. Requires explicit user confirmation in chat "
                    "and never deletes without confirmation."
                ),
                fn=delete_study_plan,
                requires_confirmation=True,
            )
        )

    return toolkit, registry


def create_study_tools(
    context: AgentToolContext,
    include_extended: bool = True,
) -> tuple[StudyToolkit, list[FunctionTool]]:
    """Build a StudyToolkit and its corresponding LlamaIndex FunctionTool list for agent orchestration."""
    toolkit, registry = build_tool_registry(context, include_extended=include_extended)
    return toolkit, registry.to_function_tools()
