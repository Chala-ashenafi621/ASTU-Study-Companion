"""Comprehensive tests for the LlamaIndex AI Agent, tools, memory, edge cases, demonstrations, and UI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pytest
import streamlit as st
from llama_index.core import Settings
from llama_index.core.agent.workflow import FunctionAgent, ReActAgent
from llama_index.core.base.llms.types import TextBlock, ToolCallBlock
from llama_index.core.llms import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.mock import MockLLM
from llama_index.core.tools import ToolSelection
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import rag.models as rag_models
from agent import AgentToolContext, StudyAgentService, create_study_tools
from auth import AuthService
from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from rag.models import get_agent_llm
from services import MaterialService, QAService
from storage import Database
from utils.error_utils import StudyCompanionError, ValidationError


class ScriptedAgentLLM(FunctionCallingLLM):
    """Deterministic FunctionCallingLLM mock simulating Gemini tool selection, multi-step calls, and memory follow-ups."""

    model_name_val: str = "gemini-3.5-flash-lite"
    fail_next_error: str | None = None
    observed_histories: list[list[tuple[str, str]]] = []

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            is_chat_model=True,
            is_function_calling_model=True,
            model_name=self.model_name_val,
            context_window=200000,
            num_output=4096,
        )

    def _extract_text(self, msg: ChatMessage) -> str:
        if msg.content:
            return str(msg.content)
        parts = [getattr(b, "text", "") for b in (msg.blocks or []) if getattr(b, "text", None)]
        return "\n".join(parts)

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        low = (prompt or "").lower()
        if "generate up to" in low and "json array" in low:
            items = [
                {
                    "question_type": "mcq",
                    "question": "Which normal form removes partial dependencies on a composite key?",
                    "options": ["1NF", "2NF", "3NF", "BCNF"],
                    "correct_answer": "2NF",
                    "explanation": "Second Normal Form (2NF) eliminates partial dependencies while preserving 1NF.",
                    "source_ref": "db_notes.md | Normalization",
                },
                {
                    "question_type": "true_false",
                    "question": "Third Normal Form (3NF) removes transitive dependencies between non-key attributes.",
                    "options": ["True", "False"],
                    "correct_answer": "True",
                    "explanation": "3NF requires no transitive dependencies of non-key attributes on candidate keys.",
                    "source_ref": "db_notes.md | Normalization",
                },
                {
                    "question_type": "short_answer",
                    "question": "What are the four ACID properties of database transactions?",
                    "options": [],
                    "correct_answer": "Atomicity, Consistency, Isolation, and Durability",
                    "explanation": "ACID guarantees reliable transaction processing even under failures.",
                    "source_ref": "db_notes.md | Transactions",
                },
                {
                    "question_type": "mcq",
                    "question": "What does 1NF require for every table column?",
                    "options": ["Atomic values", "Foreign keys", "B-Tree indexes", "Stored procedures"],
                    "correct_answer": "Atomic values",
                    "explanation": "1NF forbids repeating groups and requires atomic attribute values.",
                    "source_ref": "db_notes.md | Normalization",
                },
                {
                    "question_type": "short_answer",
                    "question": "Why is Atomicity important in a bank transfer transaction?",
                    "options": [],
                    "correct_answer": "It ensures either both debit and credit succeed or neither is applied.",
                    "explanation": "Atomicity prevents partial updates on crash or rollback.",
                    "source_ref": "db_notes.md | Transactions",
                },
            ]
            return CompletionResponse(text=json.dumps(items))

        if "structured summary" in low or "summarize the uploaded study material" in low:
            return CompletionResponse(
                text=(
                    "### Structured Summary\n"
                    "- **Key Concepts:** Normalization (1NF atomic values, 2NF no partial dependencies, 3NF no transitive dependencies) "
                    "and ACID Transactions (Atomicity, Consistency, Isolation, Durability).\n"
                    "- **Example:** A bank transfer debits Account A and credits Account B atomically.\n"
                    "- **Citation:** [db_notes.md | Normalization]"
                )
            )

        if "grounded explanation" in low or "concept to explain" in low:
            return CompletionResponse(
                text=(
                    "### Clear Explanation\n"
                    "Normalization organizes relational tables step-by-step:\n"
                    "1. **1NF:** Ensure every cell holds an atomic value.\n"
                    "2. **2NF:** Remove partial dependencies on part of a composite primary key.\n"
                    "3. **3NF:** Remove transitive dependencies between non-key columns.\n\n"
                    "**Practical Example:** Splitting an `(OrderID, ProductID, ProductName)` table into `OrderItems` and `Products` "
                    "eliminates partial dependency of `ProductName` on `ProductID` [db_notes.md | Normalization]."
                )
            )

        return CompletionResponse(text="Grounded response.")

    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        return self.complete(prompt, formatted=formatted, **kwargs)

    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        raise NotImplementedError("Use achat")

    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any):
        raise NotImplementedError

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        raise NotImplementedError

    async def astream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any):
        raise NotImplementedError

    async def astream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        raise NotImplementedError

    async def achat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        if self.fail_next_error:
            err = self.fail_next_error
            self.fail_next_error = None
            raise RuntimeError(err)

        self.observed_histories.append([(str(m.role.value), self._extract_text(m)) for m in messages])

        # Inspect latest user turn and any tool responses accumulated since that user turn.
        last_user_idx = max(i for i, m in enumerate(messages) if m.role == MessageRole.USER)
        user_text = self._extract_text(messages[last_user_idx]).lower()
        tool_msgs = [
            (m.additional_kwargs.get("name") or "", self._extract_text(m))
            for m in messages[last_user_idx + 1 :]
            if m.role == MessageRole.TOOL
        ]
        called_tools = [name for name, _ in tool_msgs]

        # Multi-step Demonstration E: find -> summarize -> create 5 practice questions
        if "find" in user_text and "summarize" in user_text and "five practice questions" in user_text:
            if len(tool_msgs) == 0:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_search",
                                tool_name="search_study_materials",
                                tool_kwargs={"query": "normalization"},
                            )
                        ],
                    )
                )
            if len(tool_msgs) == 1:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_sum",
                                tool_name="summarize_material",
                                tool_kwargs={"topic": "normalization"},
                            )
                        ],
                    )
                )
            if len(tool_msgs) == 2:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_quiz",
                                tool_name="generate_quiz",
                                tool_kwargs={"topic": "normalization", "count": 5},
                            )
                        ],
                    )
                )
            summary_out = tool_msgs[1][1]
            quiz_out = tool_msgs[2][1]
            return ChatResponse(
                message=ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=f"## Normalization Summary\n{summary_out}\n\n## Practice Questions\n{quiz_out}",
                )
            )

        # Document listing
        if "what documents" in user_text or "list" in user_text and "document" in user_text:
            if not tool_msgs:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_list",
                                tool_name="list_uploaded_documents",
                                tool_kwargs={},
                            )
                        ],
                    )
                )
            return ChatResponse(
                message=ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=f"Here are your indexed study documents:\n\n{tool_msgs[-1][1]}",
                )
            )

        # Follow-up about question three (Demonstration D) -> resolves from conversation memory
        if "question three" in user_text or "question 3" in user_text:
            prior_assistant_texts = [
                self._extract_text(m)
                for m in messages[:last_user_idx]
                if m.role == MessageRole.ASSISTANT
            ]
            combined_prior = "\n".join(prior_assistant_texts)
            if "acid" in combined_prior.lower():
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content=(
                            "Question 3 from the previous quiz asked about the **ACID properties** of database transactions "
                            "(Atomicity, Consistency, Isolation, Durability). Another example is an online seat-booking transaction: "
                            "reserving a seat and recording payment must commit together (Atomicity) and remain isolated from concurrent bookings."
                        ),
                    )
                )
            return ChatResponse(
                message=ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="I could not find a previous Question 3 in this conversation.",
                )
            )

        # Follow-up: "make five questions from that summary"
        if "from that summary" in user_text:
            if not tool_msgs:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_fq",
                                tool_name="generate_quiz",
                                tool_kwargs={"topic": "transactions", "count": 5},
                            )
                        ],
                    )
                )
            return ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=tool_msgs[-1][1])
            )

        # Demonstration A: search + explain
        if "search" in user_text and "explain" in user_text:
            if len(tool_msgs) == 0:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_s",
                                tool_name="search_study_materials",
                                tool_kwargs={"query": "normalization"},
                            )
                        ],
                    )
                )
            if len(tool_msgs) == 1:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_e",
                                tool_name="explain_concept",
                                tool_kwargs={"topic": "normalization"},
                            )
                        ],
                    )
                )
            return ChatResponse(
                message=ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=f"Based on your Database Systems notes:\n\n{tool_msgs[-1][1]}",
                )
            )

        # Demonstration B: summarize chapter
        if "summarize" in user_text:
            if not tool_msgs:
                topic = "database transactions" if "transaction" in user_text else "uploaded notes"
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_sum",
                                tool_name="summarize_material",
                                tool_kwargs={"topic": topic},
                            )
                        ],
                    )
                )
            return ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=tool_msgs[-1][1])
            )

        # Demonstration C: quiz generation
        if "practice questions" in user_text or "quiz" in user_text:
            if not tool_msgs:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_q",
                                tool_name="generate_quiz",
                                tool_kwargs={"topic": "uploaded notes", "count": 5},
                            )
                        ],
                    )
                )
            return ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=tool_msgs[-1][1])
            )

        # Quantum / missing topic search
        if "quantum" in user_text:
            if not tool_msgs:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT,
                        blocks=[
                            ToolCallBlock(
                                tool_call_id="tc_miss",
                                tool_name="search_study_materials",
                                tool_kwargs={"query": "quantum chromodynamics"},
                            )
                        ],
                    )
                )
            return ChatResponse(
                message=ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content=f"I checked your uploaded materials: {tool_msgs[-1][1]}",
                )
            )

        # Default: direct general answer or search if course-related
        if "explain" in user_text and "big-o" in user_text:
            return ChatResponse(
                message=ChatMessage(
                    role=MessageRole.ASSISTANT,
                    content="Big-O notation describes asymptotic upper-bound time and space complexity.",
                )
            )

        if not tool_msgs and ("attendance" in user_text or "normalization" in user_text):
            q = "attendance" if "attendance" in user_text else "normalization"
            return ChatResponse(
                message=ChatMessage(
                    role=MessageRole.ASSISTANT,
                    blocks=[
                        ToolCallBlock(
                            tool_call_id="tc_def",
                            tool_name="search_study_materials",
                            tool_kwargs={"query": q},
                        )
                    ],
                )
            )

        if tool_msgs:
            return ChatResponse(
                message=ChatMessage(role=MessageRole.ASSISTANT, content=tool_msgs[-1][1])
            )
        return ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content="Hello! Ask me about your study materials or any concept.")
        )

    def _prepare_chat_with_tools(
        self,
        tools: Sequence[Any],
        user_msg: str | ChatMessage | None = None,
        chat_history: list[ChatMessage] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        msgs = list(chat_history or [])
        if user_msg is not None:
            msgs.append(
                user_msg
                if isinstance(user_msg, ChatMessage)
                else ChatMessage(role=MessageRole.USER, content=user_msg)
            )
        return {"messages": msgs}

    def get_tool_calls_from_response(
        self,
        response: ChatResponse,
        error_on_no_tool_call: bool = True,
        **kwargs: Any,
    ) -> list[ToolSelection]:
        blocks = [b for b in response.message.blocks if isinstance(b, ToolCallBlock)]
        if not blocks and error_on_no_tool_call:
            raise ValueError("No tool calls in response.")
        return [
            ToolSelection(
                tool_id=b.tool_call_id or b.tool_name,
                tool_name=b.tool_name,
                tool_kwargs=dict(b.tool_kwargs or {}),
            )
            for b in blocks
        ]


@pytest.fixture
def agent_ctx(tmp_path: Path):
    scripted_llm = ScriptedAgentLLM()
    Settings.llm = scripted_llm
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="super-secret-agent-api-key-999",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_agent_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=200,
        chunk_overlap=20,
        similarity_top_k=4,
        max_upload_size_bytes=2 * 1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="WARNING",
        db_path=tmp_path / "data" / "agent.db",
        max_ai_calls_per_hour=200,
    )
    db = Database(cfg.resolved_db_path())
    auth = AuthService(db, cfg)
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    qa = QAService(db, cfg, materials, auth=auth, agent_llm=scripted_llm)
    alice = auth.register_user("Alice Agent", "alice.agent@astu.edu.et", "AgentPass123")
    bob = auth.register_user("Bob Agent", "bob.agent@astu.edu.et", "AgentPass123")

    c_db = materials.create_course(alice.id, "CSE2202 Database Systems", subject="Database Systems")
    materials.upload_documents(
        alice.id,
        [
            (
                "db_notes.md",
                (
                    "# Normalization\n"
                    "Database normalization organizes tables to minimize redundancy. "
                    "1NF requires atomic values in each column. "
                    "2NF removes partial dependencies on a composite primary key. "
                    "3NF removes transitive dependencies between non-key attributes.\n\n"
                    "# Transactions\n"
                    "A database transaction is a logical unit of work obeying ACID properties: "
                    "Atomicity, Consistency, Isolation, and Durability. "
                    "For example, a bank transfer must debit one account and credit another atomically.\n"
                ).encode("utf-8"),
                "text/markdown",
            )
        ],
        course_id=c_db.id,
    )
    yield cfg, db, auth, materials, qa, scripted_llm, alice, bob, c_db
    db.close()


def test_agent_initialization_and_tool_registration(agent_ctx):
    cfg, _, _, materials, _, scripted_llm, alice, _, _ = agent_ctx
    svc = StudyAgentService(cfg, materials, llm=scripted_llm)
    ctx = AgentToolContext(user_id=alice.id, materials=materials, config=cfg, llm=scripted_llm)

    agent, tools = svc.build_agent(ctx)
    assert isinstance(agent, FunctionAgent)
    names = [t.metadata.name for t in tools]
    assert names == [
        "search_study_materials",
        "summarize_material",
        "generate_quiz",
        "explain_concept",
        "list_uploaded_documents",
    ]
    for tool in tools:
        assert tool.metadata.description
        schema = tool.metadata.fn_schema.model_json_schema()
        assert isinstance(schema, dict) and "properties" in schema

    # Non-function-calling LLM falls back cleanly to ReActAgent
    react_svc = StudyAgentService(cfg, materials, llm=MockLLM())
    react_agent, _ = react_svc.build_agent(ctx)
    assert isinstance(react_agent, ReActAgent)


def test_individual_tools_behavior_citations_and_validation(agent_ctx):
    cfg, _, _, materials, _, scripted_llm, alice, bob, _ = agent_ctx
    ctx = AgentToolContext(user_id=alice.id, materials=materials, config=cfg, llm=scripted_llm)
    toolkit, _ = create_study_tools(ctx)

    # 1. list_uploaded_documents
    listed = toolkit.list_uploaded_documents()
    assert "db_notes.md" in listed
    assert "Database Systems" in listed

    # 2. search_study_materials preserves filename & section metadata
    found = toolkit.search_study_materials("normalization")
    assert "db_notes.md" in found
    assert "1NF" in found or "2NF" in found or "3NF" in found
    assert any(s.filename == "db_notes.md" for s in ctx.collected_sources)

    # 3. summarize_material produces structured summary with citations
    summary = toolkit.summarize_material("database transactions")
    assert "Structured Summary" in summary
    assert "db_notes.md" in summary

    # 4. generate_quiz produces separate Questions and Answer Key sections
    quiz = toolkit.generate_quiz("normalization", count=5)
    assert "Practice Questions" in quiz
    assert "Answer Key & Explanations" in quiz
    assert quiz.index("Practice Questions") < quiz.index("Answer Key & Explanations")
    assert "Question 5" in quiz

    # 5. explain_concept provides student-friendly explanation + examples + citations
    explanation = toolkit.explain_concept("normalization")
    assert "Explanation" in explanation
    assert "Example" in explanation
    assert "db_notes.md" in explanation

    # Invalid tool arguments raise ValidationError
    with pytest.raises(ValidationError):
        toolkit.search_study_materials("   ")
    with pytest.raises(ValidationError):
        toolkit.explain_concept("")
    with pytest.raises(ValidationError):
        toolkit.generate_quiz("normalization", count=0)
    with pytest.raises(ValidationError):
        toolkit.generate_quiz("normalization", count=25)
    with pytest.raises(ValidationError):
        toolkit.generate_quiz("normalization", count=True)  # type: ignore[arg-type]

    # Irrelevant query handled honestly
    irrelevant = toolkit.search_study_materials("quantum chromodynamics quarks")
    assert "No relevant excerpts" in irrelevant

    # Missing knowledge base (Bob has 0 documents) handled gracefully across all tools
    bob_ctx = AgentToolContext(user_id=bob.id, materials=materials, config=cfg, llm=scripted_llm)
    bob_kit, _ = create_study_tools(bob_ctx)
    assert "No study documents are currently uploaded" in bob_kit.list_uploaded_documents()
    assert "No indexed study materials" in bob_kit.search_study_materials("normalization")
    assert "no indexed study materials" in bob_kit.summarize_material("normalization").lower()
    assert "no indexed study materials" in bob_kit.generate_quiz("normalization", count=3).lower()
    assert "No uploaded study materials" in bob_kit.explain_concept("normalization")


def test_demonstrations_a_b_c_d_e_and_memory_isolation(agent_ctx):
    cfg, db, auth, materials, qa, scripted_llm, alice, bob, _ = agent_ctx

    # Demonstration A — Retrieval & Explanation
    conv, res_a, _ = qa.ask_question(
        alice.id,
        "Search my Database Systems notes and explain normalization.",
    )
    assert [t["tool_name"] for t in res_a.tool_calls] == ["search_study_materials", "explain_concept"]
    assert res_a.sources and res_a.sources[0].filename == "db_notes.md"
    assert "Normalization" in res_a.answer

    # Demonstration B — Summary
    _, res_b, _ = qa.ask_question(
        alice.id,
        "Summarize the chapter about database transactions.",
        conversation_id=conv.id,
    )
    assert [t["tool_name"] for t in res_b.tool_calls] == ["summarize_material"]
    assert "ACID" in res_b.answer
    assert res_b.sources

    # Follow-up referencing summary
    _, res_b2, _ = qa.ask_question(
        alice.id,
        "Make five questions from that summary.",
        conversation_id=conv.id,
    )
    assert [t["tool_name"] for t in res_b2.tool_calls] == ["generate_quiz"]
    assert "Question 3" in res_b2.answer

    # Demonstration C — Quiz Generation
    conv_quiz, res_c, _ = qa.ask_question(
        alice.id,
        "Create five practice questions from my uploaded notes.",
    )
    assert [t["tool_name"] for t in res_c.tool_calls] == ["generate_quiz"]
    assert "Practice Questions" in res_c.answer
    assert "Answer Key & Explanations" in res_c.answer

    # Demonstration D — Conversational Memory Follow-up
    _, res_d, _ = qa.ask_question(
        alice.id,
        "Explain question three with another example.",
        conversation_id=conv_quiz.id,
    )
    assert "ACID" in res_d.answer
    assert "seat-booking" in res_d.answer

    # Simulated restart: new QAService instance hydrates memory cleanly from SQLite
    restarted_qa = QAService(db, cfg, materials, auth=auth, agent_llm=scripted_llm)
    _, res_d_restarted, _ = restarted_qa.ask_question(
        alice.id,
        "Explain question three with another example.",
        conversation_id=conv_quiz.id,
    )
    assert "ACID" in res_d_restarted.answer

    # Unrelated conversation does NOT leak conv_quiz's Question 3
    other_conv, res_other, _ = qa.ask_question(
        alice.id,
        "Explain question three with another example.",
    )
    assert other_conv.id != conv_quiz.id
    assert "could not find a previous Question 3" in res_other.answer

    # Demonstration E — Multi-Step Agent Task
    _, res_e, _ = qa.ask_question(
        alice.id,
        "Find the section about normalization, summarize it, and create five practice questions.",
    )
    assert [t["tool_name"] for t in res_e.tool_calls] == [
        "search_study_materials",
        "summarize_material",
        "generate_quiz",
    ]
    assert "Normalization Summary" in res_e.answer
    assert "Practice Questions" in res_e.answer
    assert "Answer Key & Explanations" in res_e.answer
    assert res_e.sources and res_e.sources[0].filename == "db_notes.md"
    assert "3 tool call(s)" in res_e.reasoning_summary

    # Bob has empty KB; his agent session is completely isolated from Alice's notes
    _, res_bob, _ = qa.ask_question(bob.id, "What documents do I have uploaded?")
    assert [t["tool_name"] for t in res_bob.tool_calls] == ["list_uploaded_documents"]
    assert "No study documents are currently uploaded" in res_bob.answer


def test_agent_api_failure_redaction_and_empty_or_irrelevant_handling(agent_ctx):
    cfg, _, _, _, qa, scripted_llm, alice, _ = agent_ctx[:8]

    # Irrelevant query returns honest answer without fabricated citations
    _, res_irr, _ = qa.ask_question(alice.id, "Search my notes for quantum chromodynamics.")
    assert [t["tool_name"] for t in res_irr.tool_calls] == ["search_study_materials"]
    assert "No relevant excerpts" in res_irr.answer
    assert res_irr.sources == []

    # Simulated API failure redacts API key and persists failed turn cleanly
    scripted_llm.fail_next_error = f"429 RESOURCE_EXHAUSTED with key={cfg.api_key}"
    with pytest.raises(StudyCompanionError) as exc_info:
        qa.ask_question(alice.id, "Explain Big-O notation")
    assert cfg.api_key not in str(exc_info.value)
    assert "rate limit" in str(exc_info.value).lower()


def test_get_agent_llm_respects_mock_and_google_genai(monkeypatch, tmp_path: Path):
    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_llm_cfg",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=4,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="INFO",
    )
    Settings.llm = MockLLM()
    assert isinstance(get_agent_llm(cfg), MockLLM)

    created: dict[str, Any] = {}

    class FakeGoogleGenAI:
        def __init__(self, **kwargs):
            created.update(kwargs)

    Settings._llm = None
    monkeypatch.setattr(rag_models, "GoogleGenAI", FakeGoogleGenAI)
    monkeypatch.setattr(rag_models, "_CACHED_AGENT_LLM", None)
    client = get_agent_llm(cfg)
    assert isinstance(client, FakeGoogleGenAI)
    assert created["model"] == "gemini-3.5-flash-lite"
    Settings.llm = MockLLM()


def test_streamlit_ui_displays_agent_activity_and_citations(monkeypatch, tmp_path: Path):
    st.cache_resource.clear()
    st.cache_data.clear()

    scripted = ScriptedAgentLLM()
    fake_cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_agent_ui",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=200,
        chunk_overlap=20,
        similarity_top_k=4,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="INFO",
        db_path=tmp_path / "data" / "ui.db",
        reset_outbox_dir=tmp_path / "outbox",
    )

    def fake_configure_models(_cfg):
        Settings.llm = scripted
        Settings.embed_model = LocalHashingEmbedding()

    monkeypatch.setattr(config, "load_settings", lambda: fake_cfg)
    monkeypatch.setattr(rag_models, "configure_models", fake_configure_models)

    Settings.llm = scripted
    Settings.embed_model = LocalHashingEmbedding()
    db = Database(fake_cfg.resolved_db_path())
    auth_svc = AuthService(db, fake_cfg)
    user = auth_svc.register_user("UI Agent Student", "ui.agent@astu.edu.et", "UiAgentPass123")
    mat_svc = MaterialService(db, fake_cfg)
    mat_svc.upload_documents(
        user.id,
        [("db_notes.md", b"# Normalization\n1NF requires atomic values. 2NF removes partial dependencies.", "text/markdown")],
    )

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=25).run()
    [ti for ti in at.text_input if ti.label == "Email address"][0].set_value("ui.agent@astu.edu.et")
    [ti for ti in at.text_input if ti.label == "Password"][0].set_value("UiAgentPass123")
    at = [b for b in at.button if b.label == "Sign In"][0].click().run()
    assert not at.exception

    # Send a multi-step prompt in Study Chat
    at = at.chat_input[0].set_value(
        "Find the section about normalization, summarize it, and create five practice questions."
    ).run()
    assert not at.exception
    expander_labels = [e.label for e in at.expander]
    assert any("AI Agent Activity (3 tool call(s))" in lbl for lbl in expander_labels)
    assert any("Source References & Retrieved Text" in lbl for lbl in expander_labels)
    db.close()
