"""LlamaIndex AI Agent orchestration, tool execution tracing, and conversational memory."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from llama_index.core import Settings
from llama_index.core.agent.workflow import (
    FunctionAgent,
    ReActAgent,
    ToolCall,
    ToolCallResult,
)
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer

from agent.tools import AgentToolContext, create_study_tools
from config.prompts import (
    AGENT_SYSTEM_PROMPT,
    ANSWER_STYLES,
    DEFAULT_ANSWER_STYLE,
    FOLLOWUP_ACTION_INSTRUCTIONS,
    NOT_FOUND_MESSAGE,
    STRICT_STUDY_AGENT_SYSTEM_PROMPT,
)
from config.settings import AppConfig
from rag.models import get_agent_llm, record_token_usage
from rag.pipeline import (
    RetrievedChunk,
    SourceCitation,
    build_sources_summary,
    is_insufficient_answer,
)
from services.materials import MaterialService
from utils.error_utils import (
    StudyCompanionError,
    ValidationError,
    format_friendly_api_error,
)
from utils.logging_utils import APP_LOGGER_NAME

logger = logging.getLogger(f"{APP_LOGGER_NAME}.agent")


def _run_coro_sync(coro: Any) -> Any:
    """Execute an async coroutine synchronously, even if an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result_box: list[Any] = []
    err_box: list[BaseException] = []

    def _runner() -> None:
        try:
            result_box.append(asyncio.run(coro))
        except BaseException as exc:  # pragma: no cover - defensive bridge
            err_box.append(exc)

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if err_box:
        raise err_box[0]
    return result_box[0]


@dataclass(frozen=True)
class AgentExecutionResult:
    """Structured output returned by StudyAgentService after agent reasoning and tool calls."""

    answer: str
    sources: list[SourceCitation] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    sources_summary: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    reasoning_summary: str = ""
    used_documents: bool = False
    insufficient_context: bool = False
    latency_ms: float = 0.0
    tokens_estimated: int = 0
    agent_type: str = "FunctionAgent"


def _build_agent_system_prompt(
    strict_study_mode: bool,
    answer_style: str,
    follow_up_action: str | None = None,
    course_id: str | None = None,
    document_ids: list[str] | None = None,
    has_indexed_docs: bool = True,
) -> str:
    base = STRICT_STUDY_AGENT_SYSTEM_PROMPT if strict_study_mode else AGENT_SYSTEM_PROMPT
    _, style_desc = ANSWER_STYLES.get(answer_style, ANSWER_STYLES[DEFAULT_ANSWER_STYLE])
    lines = [base, f"\nResponse Style Preference ({answer_style}): {style_desc}"]

    if follow_up_action and follow_up_action in FOLLOWUP_ACTION_INSTRUCTIONS:
        lines.append(f"Special Focus: {FOLLOWUP_ACTION_INSTRUCTIONS[follow_up_action]}")

    if course_id or document_ids:
        scope_parts = []
        if course_id:
            scope_parts.append("a specific course")
        if document_ids:
            scope_parts.append(f"{len(document_ids)} selected/attached document(s)")
        lines.append(
            f"Active Scope: Tools are scoped to {' and '.join(scope_parts)}. "
            "Prefer using tools to inspect or search these scoped materials."
        )
    elif not has_indexed_docs and not strict_study_mode:
        lines.append(
            "Knowledge Base Status: No documents are uploaded yet. "
            "Answer general academic/coding questions directly, or call `list_uploaded_documents` if the student asks about their files."
        )

    return "\n".join(lines)


def _build_reasoning_summary(
    tool_traces: list[dict[str, Any]],
    sources: list[SourceCitation],
    used_documents: bool,
) -> str:
    """Create a concise, user-safe summary of agent tool activity without exposing hidden chain-of-thought."""
    if not tool_traces:
        return "Answered directly using conversational context and general academic reasoning (no tools needed)."

    steps = []
    for trace in tool_traces:
        name = trace.get("tool_name", "tool")
        args = trace.get("arguments") or {}
        arg_summary = ", ".join(f"{k}={repr(v)[:40]}" for k, v in args.items() if v not in (None, ""))
        label = f"{name}({arg_summary})" if arg_summary else f"{name}()"
        steps.append(label)

    chain = " -> ".join(steps)
    if used_documents and sources:
        return f"Agent executed {len(tool_traces)} tool call(s): {chain}. Grounded in {len(sources)} source reference(s)."
    return f"Agent executed {len(tool_traces)} tool call(s): {chain}."


def _history_to_chat_messages(history_turns: list[dict[str, str]] | None) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    if not history_turns:
        return messages
    for turn in history_turns:
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        role = MessageRole.USER if turn.get("role") == "user" else MessageRole.ASSISTANT
        messages.append(ChatMessage(role=role, content=content))
    return messages


class StudyAgentService:
    """Coordinates LlamaIndex FunctionAgent/ReActAgent, tool execution, and per-session ChatMemoryBuffer."""

    def __init__(
        self,
        config: AppConfig,
        materials: MaterialService,
        llm: Any = None,
        memory_token_limit: int = 3500,
        max_iterations: int = 8,
    ) -> None:
        self.config = config
        self.materials = materials
        self._explicit_llm = llm
        self.memory_token_limit = memory_token_limit
        self.max_iterations = max_iterations
        self._lock = threading.RLock()
        self._session_memories: dict[tuple[str, str], tuple[int, ChatMemoryBuffer]] = {}

    def _resolve_llm(self) -> Any:
        if self._explicit_llm is not None:
            return self._explicit_llm
        return get_agent_llm(self.config)

    def clear_session_memory(self, user_id: str, conversation_id: str | None = None) -> None:
        """Clear cached in-memory ChatMemoryBuffer for a conversation or user."""
        with self._lock:
            if conversation_id is not None:
                self._session_memories.pop((user_id, conversation_id), None)
            else:
                for key in [k for k in self._session_memories if k[0] == user_id]:
                    self._session_memories.pop(key, None)

    def get_or_build_memory(
        self,
        user_id: str,
        conversation_id: str | None,
        conversation_history: list[dict[str, str]] | None,
        llm: Any,
    ) -> ChatMemoryBuffer:
        """
        Build or reuse a session-scoped LlamaIndex ChatMemoryBuffer synced with persisted history.

        Rehydrates cleanly from SQLite history if the session was reopened, edited, or restarted.
        """
        chat_msgs = _history_to_chat_messages(conversation_history)
        history_sig = len(chat_msgs)
        if conversation_id:
            key = (user_id, conversation_id)
            with self._lock:
                cached = self._session_memories.get(key)
                if cached is not None and cached[0] == history_sig:
                    # Verify last message matches in case a message was edited.
                    existing_msgs = cached[1].get_all()
                    if len(existing_msgs) >= history_sig and (
                        history_sig == 0 or existing_msgs[history_sig - 1].content == chat_msgs[-1].content
                    ):
                        return cached[1]
                mem = ChatMemoryBuffer.from_defaults(
                    chat_history=chat_msgs,
                    llm=llm if hasattr(llm, "metadata") else None,
                    token_limit=self.memory_token_limit,
                )
                self._session_memories[key] = (history_sig, mem)
                return mem

        return ChatMemoryBuffer.from_defaults(
            chat_history=chat_msgs,
            llm=llm if hasattr(llm, "metadata") else None,
            token_limit=self.memory_token_limit,
        )

    def build_agent(
        self,
        context: AgentToolContext,
        strict_study_mode: bool = False,
        has_indexed_docs: bool = True,
        follow_up_action: str | None = None,
    ) -> tuple[FunctionAgent | ReActAgent, list[Any]]:
        """Instantiate a LlamaIndex FunctionAgent (or ReActAgent fallback) with all 5 study tools."""
        llm = self._resolve_llm()
        _, tools = create_study_tools(context)
        sys_prompt = _build_agent_system_prompt(
            strict_study_mode=strict_study_mode,
            answer_style=context.answer_style,
            follow_up_action=follow_up_action,
            course_id=context.course_id,
            document_ids=context.document_ids,
            has_indexed_docs=has_indexed_docs,
        )

        is_fc = bool(getattr(getattr(llm, "metadata", None), "is_function_calling_model", False))
        if is_fc:
            agent = FunctionAgent(
                name="ASTUStudyAgent",
                description="Tool-using academic AI agent for ASTU AI Assistant.",
                system_prompt=sys_prompt,
                tools=tools,
                llm=llm,
                streaming=False,
                early_stopping_method="generate",
            )
        else:
            agent = ReActAgent(
                name="ASTUStudyAgent",
                description="Tool-using academic AI agent for ASTU AI Assistant.",
                system_prompt=sys_prompt,
                tools=tools,
                llm=llm,
                streaming=False,
                early_stopping_method="generate",
            )
        return agent, tools

    def run(
        self,
        user_id: str,
        message: str,
        conversation_id: str | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        course_id: str | None = None,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        answer_style: str = DEFAULT_ANSWER_STYLE,
        follow_up_action: str | None = None,
        strict_study_mode: bool = False,
        has_indexed_docs: bool = True,
        on_status: Callable[[str], None] | None = None,
    ) -> AgentExecutionResult:
        """Execute one conversational turn through the LlamaIndex AI Agent and return structured results."""
        cleaned = (message or "").strip()
        if not cleaned:
            raise ValidationError("Please enter a non-empty message.")

        t0 = time.perf_counter()
        llm = self._resolve_llm()
        ctx = AgentToolContext(
            user_id=user_id,
            materials=self.materials,
            config=self.config,
            course_id=course_id,
            document_ids=document_ids,
            top_k=top_k or self.config.similarity_top_k,
            answer_style=answer_style or DEFAULT_ANSWER_STYLE,
            llm=llm,
        )

        agent, _ = self.build_agent(
            context=ctx,
            strict_study_mode=strict_study_mode,
            has_indexed_docs=has_indexed_docs,
            follow_up_action=follow_up_action,
        )
        memory = self.get_or_build_memory(
            user_id=user_id,
            conversation_id=conversation_id,
            conversation_history=conversation_history,
            llm=llm,
        )

        async def _execute() -> Any:
            handler = agent.run(
                user_msg=cleaned,
                memory=memory,
                max_iterations=self.max_iterations,
                early_stopping_method="generate",
            )
            async for event in handler.stream_events():
                if isinstance(event, ToolCall):
                    if on_status is not None:
                        on_status(f"Running `{event.tool_name}`...")
                elif isinstance(event, ToolCallResult):
                    if on_status is not None:
                        status_word = "failed" if event.tool_output.is_error else "completed"
                        on_status(f"Tool `{event.tool_name}` {status_word}.")
            return await handler

        try:
            output = _run_coro_sync(_execute())
        except StudyCompanionError:
            raise
        except Exception as exc:
            raise StudyCompanionError(format_friendly_api_error(exc, self.config.api_key)) from exc

        response_msg = getattr(output, "response", None)
        answer_text = str(getattr(response_msg, "content", "") or "").strip()
        if not answer_text:
            answer_text = NOT_FOUND_MESSAGE if strict_study_mode else "I could not generate a response. Please try rephrasing your request."

        # Sync memory cache count after run() appends user + assistant messages.
        if conversation_id:
            with self._lock:
                self._session_memories[user_id, conversation_id] = (len(memory.get_all()), memory)

        tool_traces = list(ctx.tool_traces)
        if not tool_traces:
            raw_calls = getattr(output, "tool_calls", None) or []
            for tc in raw_calls:
                tool_traces.append(
                    {
                        "tool_name": getattr(tc, "tool_name", "unknown"),
                        "arguments": getattr(tc, "tool_kwargs", {}) or {},
                        "status": "ok",
                        "duration_ms": 0.0,
                        "output_preview": "",
                    }
                )

        sources = list(ctx.collected_sources)
        chunks = list(ctx.collected_chunks)
        used_documents = bool(sources)
        if used_documents:
            sources_summary = build_sources_summary(sources)
        elif tool_traces:
            sources_summary = "AI Agent tools executed (no document excerpts cited)"
        else:
            sources_summary = "AI Agent (General Academic Reasoning — no uploaded documents used)"

        reasoning_summary = _build_reasoning_summary(tool_traces, sources, used_documents)
        history_len = sum(len((t.get("content") or "")) for t in (conversation_history or []))
        p_tok, c_tok = record_token_usage(
            prompt_text=f"{cleaned}\n{history_len}",
            completion_text=answer_text,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return AgentExecutionResult(
            answer=answer_text,
            sources=sources,
            retrieved_chunks=chunks,
            sources_summary=sources_summary,
            tool_calls=tool_traces,
            reasoning_summary=reasoning_summary,
            used_documents=used_documents,
            insufficient_context=(used_documents and is_insufficient_answer(answer_text))
            or (strict_study_mode and is_insufficient_answer(answer_text)),
            latency_ms=elapsed_ms,
            tokens_estimated=p_tok + c_tok,
            agent_type=type(agent).__name__,
        )
