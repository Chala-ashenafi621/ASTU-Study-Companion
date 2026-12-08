"""Tests for intelligent Q&A: grounded citations, insufficient context, follow-ups, filtering, styles, and errors."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from auth import AuthService
from config.prompts import ANSWER_STYLES, NOT_FOUND_MESSAGE, build_qa_template
from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from rag.pipeline import QueryOptions, rerank_retrieved_nodes
from services import MaterialService, QAService
from storage import Database
from utils.error_utils import StudyCompanionError


@pytest.fixture
def qa_ctx(tmp_path: Path):
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="super-secret-api-key-123",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_qa_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=4,
        max_upload_size_bytes=2 * 1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="INFO",
        db_path=tmp_path / "data" / "app.db",
    )
    db = Database(cfg.resolved_db_path())
    auth = AuthService(db, cfg)
    user = auth.register_user("Hana Girma", "hana@astu.edu.et", "HanaPass123")
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    qa = QAService(db, cfg, materials)

    c_algo = materials.create_course(user.id, "CSE2101 Algorithms")
    c_db = materials.create_course(user.id, "CSE2202 Databases")

    materials.upload_documents(
        user.id,
        [
            (
                "sorting.md",
                b"# Merge Sort\nMerge Sort uses divide and conquer and runs in O(n log n) worst-case time with O(n) auxiliary space.\n"
                b"# Quick Sort\nQuick Sort has O(n log n) average time and O(n^2) worst-case time.",
                "text/markdown",
            ),
        ],
        course_id=c_algo.id,
    )
    materials.upload_documents(
        user.id,
        [
            (
                "normalization.txt",
                b"Database Normalization: 1NF requires atomic values. 2NF removes partial dependencies. 3NF removes transitive dependencies.",
                "text/plain",
            ),
        ],
        course_id=c_db.id,
    )
    algo_doc = materials.list_documents(user.id, course_id=c_algo.id)[0]
    db_doc = materials.list_documents(user.id, course_id=c_db.id)[0]
    return cfg, user, materials, qa, c_algo, c_db, algo_doc, db_doc


def test_source_filtering_by_course_and_document_and_citations(qa_ctx):
    _, user, _, qa, c_algo, c_db, algo_doc, db_doc = qa_ctx

    # Filter to Algorithms course only
    conv, res_algo, _ = qa.ask_question(
        user.id,
        "What is Merge Sort worst-case time complexity?",
        options=QueryOptions(course_id=c_algo.id, top_k=3),
    )
    assert res_algo.sources
    assert all(s.filename == "sorting.md" for s in res_algo.sources)
    assert all(s.document_id == algo_doc.id for s in res_algo.sources)
    assert "sorting.md" in res_algo.sources_summary
    assert res_algo.sources[0].page == "Merge Sort"

    # Filter to Databases document only
    _, res_db, _ = qa.ask_question(
        user.id,
        "What does 3NF remove?",
        conversation_id=conv.id,
        options=QueryOptions(document_ids=[db_doc.id], top_k=3),
    )
    assert res_db.sources
    assert all(s.filename == "normalization.txt" for s in res_db.sources)
    assert all(s.document_id == db_doc.id for s in res_db.sources)


def test_multi_document_comparison_balances_both_sources(qa_ctx):
    _, user, _, qa, _, _, algo_doc, db_doc = qa_ctx

    _, res, _ = qa.ask_question(
        user.id,
        "Compare Merge Sort space complexity and Database 3NF.",
        options=QueryOptions(
            document_ids=[algo_doc.id, db_doc.id],
            compare_documents=True,
            top_k=4,
        ),
    )
    cited_files = {s.filename for s in res.sources}
    assert cited_files == {"sorting.md", "normalization.txt"}
    assert "Consulted 2 document(s)" in res.sources_summary


def test_followup_questions_and_conversation_persistence(qa_ctx):
    _, user, _, qa, c_algo, _, _, _ = qa_ctx

    conv, _, _ = qa.ask_question(
        user.id,
        "Explain Merge Sort complexity.",
        options=QueryOptions(course_id=c_algo.id),
    )
    _, follow_res, _ = qa.ask_question(
        user.id,
        "Can you clarify how it works?",
        conversation_id=conv.id,
        options=QueryOptions(course_id=c_algo.id, answer_style="simple", follow_up_action="clarify"),
    )
    assert follow_res.condensed_query is not None
    assert "Merge Sort" in follow_res.condensed_query
    assert follow_res.answer_style == "simple"

    msgs = qa.get_messages(user.id, conv.id)
    assert [m.role for m in msgs] == ["user", "assistant", "user", "assistant"]


def test_answer_styles_templates_and_insufficient_context(qa_ctx):
    _, user, _, qa, _, _, _, _ = qa_ctx

    for style_key in ANSWER_STYLES:
        tpl = build_qa_template(answer_style=style_key, compare_documents=True, follow_up_action="example")
        assert NOT_FOUND_MESSAGE in tpl.template
        assert ANSWER_STYLES[style_key][1] in tpl.template
        assert "Comparison Mode" in tpl.template

    # Simulate an LLM returning NOT_FOUND_MESSAGE -> insufficient_context marked True
    class NotFoundLLM(MockLLM):
        def complete(self, prompt, formatted=False, **kwargs):
            return SimpleNamespace(text=NOT_FOUND_MESSAGE, additional_kwargs={}, raw=None)

        def predict(self, prompt, **prompt_args):
            return NOT_FOUND_MESSAGE

    Settings.llm = NotFoundLLM()
    _, res, _ = qa.ask_question(user.id, "What is the campus cafeteria lunch menu?")
    assert res.insufficient_context is True
    assert NOT_FOUND_MESSAGE in res.answer


def test_hybrid_reranker_prioritizes_lexical_and_metadata_match():
    n1 = SimpleNamespace(
        node=SimpleNamespace(
            text="General introduction to campus clubs and sports.",
            metadata={"file_name": "handbook.pdf", "page_label": "1", "document_id": "d1"},
            get_content=lambda: "General introduction to campus clubs and sports.",
        ),
        score=0.72,
    )
    n2 = SimpleNamespace(
        node=SimpleNamespace(
            text="Merge Sort has O(n log n) worst-case time complexity.",
            metadata={"file_name": "algorithms.pdf", "page_label": "2", "document_id": "d2"},
            get_content=lambda: "Merge Sort has O(n log n) worst-case time complexity.",
        ),
        score=0.68,
    )
    ranked = rerank_retrieved_nodes("Merge Sort worst-case time complexity", [n1, n2], top_k=2)
    assert ranked[0].node.metadata["file_name"] == "algorithms.pdf"


def test_api_error_redaction_and_graceful_handling(monkeypatch, qa_ctx):
    cfg, user, _, qa, _, _, _, _ = qa_ctx

    def raise_rate_limit(*args, **kwargs):
        raise RuntimeError(f"429 RESOURCE_EXHAUSTED for key={cfg.api_key}")

    monkeypatch.setattr("services.qa.query_index_with_options", raise_rate_limit)
    with pytest.raises(StudyCompanionError, match="rate limit") as exc_info:
        qa.ask_question(user.id, "What is Merge Sort?")
    assert cfg.api_key not in str(exc_info.value)
