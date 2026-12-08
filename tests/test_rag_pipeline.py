"""Tests for modular LlamaIndex + ChromaDB RAG pipeline inside rag/."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from llama_index.core.llms.mock import MockLLM
from llama_index.core.node_parser import SentenceSplitter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import rag.models as rag_models
import rag.store as rag_store
from config.prompts import GROUNDED_QA_TEMPLATE, GROUNDED_SYSTEM_PROMPT, NOT_FOUND_MESSAGE
from config.settings import AppConfig
from evaluate import LocalHashingEmbedding
from rag.pipeline import (
    RagPipeline,
    SourceCitation,
    answer_question,
    create_query_engine,
    extract_sources,
)
from utils.error_utils import StudyCompanionError


def _make_pdf_bytes(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        (
            f"4 0 obj << /Length {len(stream_body)} >> stream\n".encode("ascii")
            + stream_body
            + b"endstream endobj\n"
        ),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf)


@pytest.fixture
def rag_config(tmp_path: Path) -> AppConfig:
    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "chroma_db"
    data_dir.mkdir()
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    return AppConfig(
        api_key="test-key",
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        collection_name="astu_test_col",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=128,
        chunk_overlap=16,
        similarity_top_k=3,
        max_upload_size_bytes=1024 * 1024,
        allowed_extensions=(".pdf",),
        log_level="INFO",
    )


def test_configure_models_sets_sentence_splitter_and_grounded_prompt(monkeypatch, rag_config: AppConfig):
    captured: dict[str, object] = {}

    def fake_llm(**kwargs):
        captured["llm_kwargs"] = kwargs
        return MockLLM()

    def fake_embed(**kwargs):
        captured["embed_kwargs"] = kwargs
        return MockEmbedding(embed_dim=8)

    monkeypatch.setattr(rag_models, "GoogleGenAI", fake_llm)
    monkeypatch.setattr(rag_models, "GoogleGenAIEmbedding", fake_embed)

    splitter = rag_models.configure_models(rag_config)
    assert isinstance(splitter, SentenceSplitter)
    assert splitter.chunk_size == 128
    assert splitter.chunk_overlap == 16
    assert captured["llm_kwargs"]["model"] == "gemini-3.5-flash-lite"
    assert NOT_FOUND_MESSAGE in captured["llm_kwargs"]["generation_config"].system_instruction
    assert captured["embed_kwargs"]["model_name"] == "gemini-embedding-001"


def test_pipeline_upload_persistence_restart_and_rollback(monkeypatch, rag_config: AppConfig):
    pipeline = RagPipeline(rag_config, configure_models_on_init=False)
    assert pipeline.initialize() is False
    assert pipeline.index_ready is False

    # Blank/scanned PDF fails and rolls back cleanly
    with pytest.raises(StudyCompanionError, match="No readable text"):
        pipeline.add_pdf_and_refresh("scanned.pdf", _make_pdf_bytes(""))
    assert not (rag_config.data_dir / "scanned.pdf").exists()

    # Valid PDF uploads, builds ChromaDB index, and answers questions with citations
    pdf_bytes = _make_pdf_bytes(
        "Adama Science and Technology University Central Library opens at 8:00 AM."
    )
    saved_name, rebuilt, chunk_count = pipeline.add_pdf_and_refresh("guide.pdf", pdf_bytes)
    assert saved_name == "guide.pdf"
    assert rebuilt is True
    assert chunk_count >= 1

    result, used_k = pipeline.query("When does the library open?", top_k=2)
    assert used_k == 2
    assert result.answer
    assert result.sources[0].filename == "guide.pdf"
    assert result.sources[0].page == "1"
    assert len(result.retrieved_chunks) >= 1

    # Simulated restart reuses persisted ChromaDB without calling load_documents_for_file
    def fail_loader(*args, **kwargs):
        raise AssertionError("load_documents_for_file should not run when reusing persisted index")

    monkeypatch.setattr(rag_store, "load_documents_for_file", fail_loader)
    restarted = RagPipeline(rag_config, configure_models_on_init=False)
    assert restarted.initialize() is True
    assert restarted.reused_last_index is True


def test_debug_callback_order_and_grounding_fallback():
    call_order: list[str] = []

    class OrderLLM(MockLLM):
        def predict(self, prompt, **prompt_args):
            call_order.append("llm_predict")
            return super().predict(prompt, **prompt_args)

        def complete(self, prompt, formatted=False, **kwargs):
            call_order.append("llm_complete")
            return super().complete(prompt, formatted=formatted, **kwargs)

    Settings.llm = OrderLLM()
    Settings.embed_model = MockEmbedding(embed_dim=8)
    idx = VectorStoreIndex.from_documents(
        [Document(text="Merge Sort has O(n log n) complexity.", metadata={"file_name": "algo.pdf", "page_label": "2"})]
    )
    qe = create_query_engine(idx, similarity_top_k=1)

    res = answer_question(
        qe,
        "What is Merge Sort complexity?",
        on_retrieved=lambda chunks: call_order.append(f"retrieved:{len(chunks)}"),
    )
    assert call_order[0] == "retrieved:1"
    assert len(res.retrieved_chunks) == 1

    # Grounded prompt and empty retrieval fallback
    assert NOT_FOUND_MESSAGE in GROUNDED_QA_TEMPLATE.template
    assert NOT_FOUND_MESSAGE in GROUNDED_SYSTEM_PROMPT

    class EmptyEngine:
        def query(self, question: str):
            return SimpleNamespace(source_nodes=[], response="")

    empty_res = answer_question(EmptyEngine(), "Unknown topic?")
    assert empty_res.answer == NOT_FOUND_MESSAGE
    assert empty_res.sources == []


def test_extract_sources_deduplicates_and_handles_missing_page():
    nodes = [
        SimpleNamespace(node=SimpleNamespace(metadata={"file_name": "a.pdf", "page_label": "3"}), score=0.7),
        SimpleNamespace(node=SimpleNamespace(metadata={"file_name": "a.pdf", "page_label": "3"}), score=0.9),
        SimpleNamespace(node=SimpleNamespace(metadata={"file_path": "/tmp/b.pdf"}), score=0.6),
    ]
    assert extract_sources(nodes) == [
        SourceCitation(filename="a.pdf", page="3", score=0.9, file_type=".pdf"),
        SourceCitation(filename="b.pdf", page=None, score=0.6, file_type=".pdf"),
    ]
