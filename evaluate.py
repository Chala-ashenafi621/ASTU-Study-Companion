"""
ASTU Study Companion — Phase 3: Retrieval Inspection & Evaluation Runner.

Evaluates whether retrieved chunks from ChromaDB contain the expected evidence
across answerable, multi-evidence, and unanswerable questions in eval/eval_dataset.json,
and generates a transparent test report (eval/report.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from dotenv import load_dotenv
from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from config.prompts import GROUNDED_SYSTEM_PROMPT, NOT_FOUND_MESSAGE
from config.settings import BASE_DIR, DEFAULT_EMBED_MODEL, DEFAULT_LLM_MODEL
from rag.pipeline import (
    RetrievedChunk,
    answer_question,
    create_query_engine,
    extract_retrieved_chunks,
)
from utils.error_utils import StudyCompanionError
from utils.logging_utils import setup_logging

DEFAULT_PDF_PATH = BASE_DIR / "eval" / "astu_course_guide.pdf"
DEFAULT_DATASET_PATH = BASE_DIR / "eval" / "eval_dataset.json"
DEFAULT_REPORT_PATH = BASE_DIR / "eval" / "report.md"

REFUSAL_PHRASES = (
    "could not find this information in the uploaded materials",
    "cannot be found in the uploaded materials",
    "not found in the uploaded materials",
    "not mentioned in the",
    "does not contain",
    "no information",
)


class LocalHashingEmbedding(BaseEmbedding):
    """
    Deterministic offline embedding using token & bigram feature hashing.

    Used ONLY when --offline is selected (no network/API key) so VectorStoreIndex
    and ChromaVectorStore can be exercised deterministically in tests/CI.
    """

    dim: int = 256

    @classmethod
    def class_name(cls) -> str:
        return "LocalHashingEmbedding"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9%]+", text.lower())
        features = list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        else:
            vec[0] = 1.0
        return vec

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)


@dataclass(frozen=True)
class EvalQuestion:
    """Single evaluation case loaded from eval_dataset.json."""

    id: str
    category: str
    question: str
    expected_pages: list[str]
    required_evidence: list[list[str]]
    ground_truth_note: str


@dataclass(frozen=True)
class QuestionEvalResult:
    """Objective retrieval (and optional LLM) evaluation result for one question."""

    item: EvalQuestion
    retrieved_chunks: list[RetrievedChunk]
    evidence_hit: bool | None
    page_hit: bool | None
    missing_evidence_groups: list[list[str]]
    llm_answer: str | None = None
    llm_refused_unanswerable: bool | None = None

    @property
    def retrieved_pages(self) -> list[str]:
        pages: list[str] = []
        for chunk in self.retrieved_chunks:
            p = chunk.page if chunk.page is not None else "N/A"
            if p not in pages:
                pages.append(p)
        return pages

    @property
    def top_score(self) -> float | None:
        scores = [c.score for c in self.retrieved_chunks if c.score is not None]
        return max(scores) if scores else None


def load_eval_dataset(dataset_path: Path) -> list[EvalQuestion]:
    """Load and validate evaluation questions from JSON."""
    if not dataset_path.exists():
        raise StudyCompanionError(f"Evaluation dataset not found: '{dataset_path}'")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if len(raw) < 10:
        raise StudyCompanionError(
            f"Evaluation dataset must contain at least 10 questions (found {len(raw)})."
        )

    return [
        EvalQuestion(
            id=entry["id"],
            category=entry["category"],
            question=entry["question"],
            expected_pages=[str(p) for p in entry.get("expected_pages", [])],
            required_evidence=entry.get("required_evidence", []),
            ground_truth_note=entry.get("ground_truth_note", ""),
        )
        for entry in raw
    ]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def evaluate_evidence(
    chunks: list[RetrievedChunk],
    expected_pages: list[str],
    required_evidence: list[list[str]],
) -> tuple[bool | None, bool | None, list[list[str]]]:
    """
    Check whether retrieved chunks contain all required evidence groups and expected pages.

    Returns (evidence_hit, page_hit, missing_evidence_groups).
    For unanswerable questions (required_evidence is empty), returns (None, None, []).
    """
    if not required_evidence:
        return None, None, []

    combined_text = _normalize(" ".join(chunk.text for chunk in chunks))
    retrieved_pages = {chunk.page for chunk in chunks if chunk.page is not None}

    missing_groups: list[list[str]] = []
    for group in required_evidence:
        if not all(_normalize(term) in combined_text for term in group):
            missing_groups.append(group)

    evidence_hit = len(missing_groups) == 0
    page_hit = all(page in retrieved_pages for page in expected_pages) if expected_pages else True
    return evidence_hit, page_hit, missing_groups


def is_refusal_answer(answer_text: str) -> bool:
    """Return True if the LLM answer clearly states the information is missing."""
    lower = _normalize(answer_text)
    return any(phrase in lower for phrase in REFUSAL_PHRASES)


def run_evaluation(
    pdf_path: Path = DEFAULT_PDF_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    top_k: int = 4,
    chunk_size: int = 200,
    chunk_overlap: int = 30,
    offline: bool = False,
    with_llm: bool = False,
) -> tuple[list[QuestionEvalResult], dict[str, Any]]:
    """Build a fresh ChromaDB index over the test PDF and evaluate all dataset questions."""
    if not pdf_path.exists():
        raise StudyCompanionError(f"Test PDF not found: '{pdf_path}'")
    if top_k <= 0:
        raise StudyCompanionError(f"top_k must be greater than 0 (got {top_k}).")
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise StudyCompanionError(
            f"Invalid chunk parameters (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})."
        )

    dataset = load_eval_dataset(dataset_path)
    load_dotenv()

    if offline:
        embed_mode = "offline (LocalHashingEmbedding — lexical similarity proxy)"
        Settings.embed_model = LocalHashingEmbedding()
        llm_mode = "disabled (retrieval-only offline evaluation)"
    else:
        api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key or api_key == "your_google_api_key_here":
            raise StudyCompanionError(
                "Missing GOOGLE_API_KEY for live evaluation. Set it in .env or pass --offline."
            )
        embed_model_name = os.getenv("GEMINI_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        embed_mode = f"live ({embed_model_name})"
        Settings.embed_model = GoogleGenAIEmbedding(model_name=embed_model_name, api_key=api_key)

        if with_llm:
            from google.genai import types
            from llama_index.llms.google_genai import GoogleGenAI

            llm_model_name = os.getenv("GEMINI_MODEL", DEFAULT_LLM_MODEL)
            Settings.llm = GoogleGenAI(
                model=llm_model_name,
                api_key=api_key,
                generation_config=types.GenerateContentConfig(
                    system_instruction=GROUNDED_SYSTEM_PROMPT,
                ),
            )
            llm_mode = f"live ({llm_model_name})"
        else:
            llm_mode = "disabled (retrieval-only evaluation)"

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = SimpleDirectoryReader(input_files=[str(pdf_path)]).load_data()
    nodes = splitter.get_nodes_from_documents(documents)

    with tempfile.TemporaryDirectory() as tmp_chroma:
        chroma_client = chromadb.PersistentClient(
            path=tmp_chroma,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        collection = chroma_client.get_or_create_collection("astu_eval_collection")
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex(nodes, storage_context=storage_context)

        retriever = index.as_retriever(similarity_top_k=top_k)
        query_engine = create_query_engine(index, similarity_top_k=top_k) if (with_llm and not offline) else None

        results: list[QuestionEvalResult] = []
        for item in dataset:
            if query_engine is not None:
                q_res = answer_question(query_engine, item.question)
                chunks = q_res.retrieved_chunks
                llm_answer = q_res.answer
            else:
                retrieved_nodes = retriever.retrieve(item.question)
                chunks = extract_retrieved_chunks(retrieved_nodes)
                llm_answer = None

            evidence_hit, page_hit, missing_groups = evaluate_evidence(
                chunks=chunks,
                expected_pages=item.expected_pages,
                required_evidence=item.required_evidence,
            )
            llm_refused = (
                is_refusal_answer(llm_answer)
                if (llm_answer is not None and item.category == "unanswerable")
                else None
            )
            results.append(
                QuestionEvalResult(
                    item=item,
                    retrieved_chunks=chunks,
                    evidence_hit=evidence_hit,
                    page_hit=page_hit,
                    missing_evidence_groups=missing_groups,
                    llm_answer=llm_answer,
                    llm_refused_unanswerable=llm_refused,
                )
            )

    answerable_results = [r for r in results if r.item.category == "answerable"]
    multi_results = [r for r in results if r.item.category == "multi_evidence"]
    unanswerable_results = [r for r in results if r.item.category == "unanswerable"]
    with_evidence = answerable_results + multi_results

    summary = {
        "pdf": pdf_path.name,
        "total_pages": len(documents),
        "total_chunks": len(nodes),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "embed_mode": embed_mode,
        "llm_mode": llm_mode,
        "total_questions": len(results),
        "answerable_hits": sum(1 for r in answerable_results if r.evidence_hit),
        "answerable_total": len(answerable_results),
        "multi_hits": sum(1 for r in multi_results if r.evidence_hit),
        "multi_total": len(multi_results),
        "overall_evidence_hits": sum(1 for r in with_evidence if r.evidence_hit),
        "overall_evidence_total": len(with_evidence),
        "page_hits": sum(1 for r in with_evidence if r.page_hit),
        "unanswerable_total": len(unanswerable_results),
        "unanswerable_refusals": (
            sum(1 for r in unanswerable_results if r.llm_refused_unanswerable)
            if (with_llm and not offline)
            else None
        ),
    }
    return results, summary


def render_markdown_report(results: list[QuestionEvalResult], summary: dict[str, Any]) -> str:
    """Format evaluation metrics and per-question outcomes as Markdown."""
    overall_pct = (
        (summary["overall_evidence_hits"] / summary["overall_evidence_total"] * 100.0)
        if summary["overall_evidence_total"]
        else 0.0
    )
    ans_pct = (
        (summary["answerable_hits"] / summary["answerable_total"] * 100.0)
        if summary["answerable_total"]
        else 0.0
    )
    multi_pct = (
        (summary["multi_hits"] / summary["multi_total"] * 100.0)
        if summary["multi_total"]
        else 0.0
    )

    lines = [
        "# ASTU Study Companion — Phase 3 Retrieval Evaluation Report",
        "",
        "## Configuration",
        f"- **Test PDF:** `{summary['pdf']}` ({summary['total_pages']} pages, {summary['total_chunks']} chunks)",
        f"- **Chunking:** `SentenceSplitter(chunk_size={summary['chunk_size']}, chunk_overlap={summary['chunk_overlap']})`",
        f"- **Retrieval:** `similarity_top_k={summary['top_k']}`",
        f"- **Embedding mode:** {summary['embed_mode']}",
        f"- **LLM generation:** {summary['llm_mode']}",
        "",
        "## Summary Metrics",
        f"- **Answerable evidence hit rate:** {summary['answerable_hits']}/{summary['answerable_total']} ({ans_pct:.1f}%)",
        f"- **Multi-evidence hit rate:** {summary['multi_hits']}/{summary['multi_total']} ({multi_pct:.1f}%)",
        f"- **Combined expected-evidence retrieval rate:** {summary['overall_evidence_hits']}/{summary['overall_evidence_total']} ({overall_pct:.1f}%)",
        f"- **Expected page coverage:** {summary['page_hits']}/{summary['overall_evidence_total']}",
    ]

    if summary["unanswerable_refusals"] is not None:
        lines.append(
            f"- **Unanswerable refusal rate (LLM verified):** {summary['unanswerable_refusals']}/{summary['unanswerable_total']}"
        )
    else:
        lines.append(
            f"- **Unanswerable questions ({summary['unanswerable_total']}):** Retrieval ran without LLM generation; "
            "ground-truth refusal cannot be claimed without `--with-llm`."
        )

    lines.extend(
        [
            "",
            "> **Evaluation integrity note:** A fluent or convincing-sounding LLM answer is **not** evidence of correctness. "
            "Questions with missing evidence are marked `FAIL` even if an LLM could guess plausibly.",
            "",
            "## Per-Question Breakdown",
            "",
            "| ID | Category | Evidence Hit | Page Hit | Retrieved Pages | Top Score | Notes |",
            "|---|---|---|---|---|---|---|",
        ]
    )

    for res in results:
        pages_str = ", ".join(res.retrieved_pages) if res.retrieved_pages else "None"
        score_str = f"{res.top_score:.3f}" if res.top_score is not None else "N/A"
        if res.item.category == "unanswerable":
            if res.llm_refused_unanswerable is True:
                ev_str = "N/A (Refused)"
            elif res.llm_refused_unanswerable is False:
                ev_str = "FAIL (Hallucinated)"
            else:
                ev_str = "N/A (Needs LLM check)"
            page_str = "N/A"
            note = "No evidence in PDF; check refusal."
        else:
            ev_str = "PASS" if res.evidence_hit else "FAIL"
            page_str = "PASS" if res.page_hit else "MISS"
            if res.missing_evidence_groups:
                note = f"Missing: {res.missing_evidence_groups}"
            else:
                note = f"Expected pages: {res.item.expected_pages}"

        lines.append(
            f"| {res.item.id} | {res.item.category} | {ev_str} | {page_str} | {pages_str} | {score_str} | {note} |"
        )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ASTU Study Companion retrieval quality.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH, help="Path to test PDF.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Path to eval JSON dataset.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve per question.")
    parser.add_argument("--chunk-size", type=int, default=200, help="SentenceSplitter chunk_size.")
    parser.add_argument("--chunk-overlap", type=int, default=30, help="SentenceSplitter chunk_overlap.")
    parser.add_argument("--offline", action="store_true", help="Use deterministic LocalHashingEmbedding instead of Gemini.")
    parser.add_argument("--with-llm", action="store_true", help="Also run Gemini answer generation (live mode only).")
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH, help="Output Markdown report path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    setup_logging(os.getenv("LOG_LEVEL", "INFO"))
    args = parse_args(argv)
    try:
        results, summary = run_evaluation(
            pdf_path=args.pdf,
            dataset_path=args.dataset,
            top_k=args.top_k,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            offline=args.offline,
            with_llm=args.with_llm,
        )
    except StudyCompanionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    report_md = render_markdown_report(results, summary)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(report_md, encoding="utf-8")
    print(report_md)
    print(f"Report saved to: {args.report_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
