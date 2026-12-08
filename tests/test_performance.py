"""Performance, caching, concurrency, large-document, streaming, and cache-invalidation tests."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from llama_index.core import Settings
from llama_index.core.llms.mock import MockLLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import rag.loaders as loaders_mod
from auth import AuthService
from config.settings import SUPPORTED_EXTENSIONS, AppConfig
from evaluate import LocalHashingEmbedding
from rag.models import get_token_usage_stats, reset_token_usage_stats
from rag.pipeline import QueryOptions, compress_context_nodes, rerank_retrieved_nodes
from services import MaterialService, QAService, StudyToolsService
from storage import Database
from utils.error_utils import retry_with_backoff


@pytest.fixture
def perf_ctx(tmp_path: Path):
    reset_token_usage_stats()
    Settings.llm = MockLLM()
    Settings.embed_model = LocalHashingEmbedding()
    cfg = AppConfig(
        api_key="test-key",
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma_db",
        collection_name="astu_perf_test",
        llm_model="gemini-3.5-flash-lite",
        embed_model="gemini-embedding-001",
        chunk_size=512,
        chunk_overlap=50,
        similarity_top_k=4,
        max_upload_size_bytes=5 * 1024 * 1024,
        allowed_extensions=SUPPORTED_EXTENSIONS,
        log_level="WARNING",
        db_path=tmp_path / "data" / "perf.db",
        max_ai_calls_per_hour=500,
        max_context_chars=4000,
        enable_response_cache=True,
    )
    db = Database(cfg.resolved_db_path())
    auth = AuthService(db, cfg)
    materials = MaterialService(db, cfg, configure_models_on_init=False)
    qa = QAService(db, cfg, materials, auth=auth)
    tools = StudyToolsService(db, cfg, auth, materials)
    alice = auth.register_user("Alice Perf", "alice.perf@astu.edu.et", "PerfPass123")
    bob = auth.register_user("Bob Perf", "bob.perf@astu.edu.et", "PerfPass123")
    return cfg, db, auth, materials, qa, tools, alice, bob


def test_extraction_cache_avoids_reparsing_and_invalidates_on_delete(monkeypatch, perf_ctx):
    _, _, _, materials, _, _, alice, _ = perf_ctx
    payload = b"Software Engineering unit testing uses pytest fixtures and mocks."

    parse_calls = 0
    orig_loader = loaders_mod.load_documents_for_file

    def counting_loader(file_path, original_filename=None, extra_metadata=None):
        nonlocal parse_calls
        parse_calls += 1
        return orig_loader(file_path, original_filename=original_filename, extra_metadata=extra_metadata)

    monkeypatch.setattr("services.materials.load_documents_for_file", counting_loader)

    materials.upload_documents(alice.id, [("se.txt", payload, "text/plain")])
    doc = materials.list_documents(alice.id)[0]
    assert parse_calls == 1

    # Preview and reprocess hit ExtractedDocumentCache without calling load_documents_for_file again
    preview = materials.preview_document(alice.id, doc.id)
    assert "pytest fixtures" in preview.preview_text
    materials.reprocess_document(alice.id, doc.id)
    assert parse_calls == 1

    # Deleting document invalidates the extraction cache cleanly
    materials.delete_document(alice.id, doc.id)
    assert materials._extract_cache.get(doc.sha256_hash, "se.txt") is None


def test_response_cache_hit_invalidation_and_user_isolation(perf_ctx):
    _, _, _, materials, qa, _, alice, bob = perf_ctx
    materials.upload_documents(
        alice.id,
        [("algo.txt", b"Merge Sort runs in O(n log n) worst-case time.", "text/plain")],
    )
    materials.upload_documents(
        bob.id,
        [("physics.txt", b"Newton second law states F = m * a.", "text/plain")],
    )

    _, res1, _ = qa.ask_question(alice.id, "What is Merge Sort worst-case time?")
    assert res1.cache_hit is False

    # Second identical standalone query hits response cache without calling LLM
    _, res2, _ = qa.ask_question(alice.id, "What is Merge Sort worst-case time?")
    assert res2.cache_hit is True
    assert res2.answer == res1.answer
    assert get_token_usage_stats().cache_hits >= 1

    # Bob must never receive Alice's cached response
    _, bob_res, _ = qa.ask_question(bob.id, "What is Merge Sort worst-case time?")
    assert bob_res.cache_hit is False
    assert all(s.filename != "algo.txt" for s in bob_res.sources)

    # Uploading a new file for Alice bumps her data version and invalidates her cache
    materials.upload_documents(
        alice.id,
        [("algo2.txt", b"Quick Sort has O(n^2) worst-case time.", "text/plain")],
    )
    _, res3, _ = qa.ask_question(alice.id, "What is Merge Sort worst-case time?")
    assert res3.cache_hit is False


def test_large_document_async_ingestion_and_concurrent_queries(perf_ctx):
    _, _, _, materials, qa, _, alice, _ = perf_ctx

    big_payload = (
        "\n".join(
            f"Paragraph {i}: ASTU Computer Science algorithms cover Merge Sort O(n log n) and BFS queue traversal."
            for i in range(1500)
        )
    ).encode("utf-8")

    job_id = materials.upload_documents_async(
        alice.id,
        [("large_handbook.txt", big_payload, "text/plain")],
    )
    deadline = time.monotonic() + 20.0
    job = materials.get_background_job_status(alice.id, job_id)
    while job["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
        job = materials.get_background_job_status(alice.id, job_id)

    assert job["status"] == "completed"
    assert job["results"][0].status == "indexed"

    # Concurrent queries across threads execute safely with cached DB + ChromaDB clients
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(qa.ask_question, alice.id, f"What complexity does Merge Sort have? ({idx})")
            for idx in range(6)
        ]
        outcomes = [f.result() for f in futures]
    assert all(res.sources for _, res, _ in outcomes)


def test_context_compression_rerank_pruning_streaming_and_retry(perf_ctx):
    _, _, _, materials, qa, _, alice, _ = perf_ctx
    materials.upload_documents(
        alice.id,
        [("notes.txt", b"ACID stands for Atomicity Consistency Isolation Durability.", "text/plain")],
    )

    # Irrelevant chunk pruning + context compression budget
    good_node = SimpleNamespace(
        node=SimpleNamespace(
            text="ACID stands for Atomicity, Consistency, Isolation, and Durability.",
            metadata={"file_name": "notes.txt", "page_label": "1", "study_doc_id": "d1"},
            get_content=lambda: "ACID stands for Atomicity, Consistency, Isolation, and Durability.",
        ),
        score=0.90,
    )
    noise_node = SimpleNamespace(
        node=SimpleNamespace(
            text="Unrelated cafeteria menu announcement for Friday afternoon.",
            metadata={"file_name": "menu.txt", "page_label": "2", "study_doc_id": "d2"},
            get_content=lambda: "Unrelated cafeteria menu announcement for Friday afternoon.",
        ),
        score=0.05,
    )
    ranked = rerank_retrieved_nodes("What does ACID stand for?", [good_node, noise_node], top_k=4)
    assert len(ranked) == 1
    assert ranked[0].node.metadata["file_name"] == "notes.txt"

    compressed = compress_context_nodes([good_node, noise_node], max_context_chars=80)
    assert len(compressed) == 1

    # Streaming Q&A persists both user and assistant messages
    conv, stream_iter, sources, _, _, _ = qa.ask_question_stream(alice.id, "What does ACID stand for?")
    streamed_text = "".join(stream_iter)
    assert streamed_text
    assert sources
    msgs = qa.get_messages(alice.id, conv.id)
    assert [m.role for m in msgs] == ["user", "assistant"]

    # Retry helper recovers from transient 429 error
    attempts = 0

    def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "ok"

    assert retry_with_backoff(flaky, retries=2, base_delay_seconds=0.01) == "ok"
    assert attempts == 2
