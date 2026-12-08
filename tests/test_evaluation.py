"""Tests for Phase 3 retrieval evaluation dataset, runner, and Markdown report."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate
from config.prompts import NOT_FOUND_MESSAGE
from rag.pipeline import RetrievedChunk


def test_eval_dataset_coverage_and_partial_evidence_failure():
    dataset = evaluate.load_eval_dataset(evaluate.DEFAULT_DATASET_PATH)
    assert len(dataset) >= 10
    assert {q.category for q in dataset} == {"answerable", "multi_evidence", "unanswerable"}

    partial_chunks = [
        RetrievedChunk(
            rank=1,
            filename="astu_course_guide.pdf",
            page="1",
            score=0.5,
            text="Continuous assessment accounts for 50% of the final grade.",
        )
    ]
    ev_hit, page_hit, missing = evaluate.evaluate_evidence(
        chunks=partial_chunks,
        expected_pages=["1", "4"],
        required_evidence=[["50%", "Continuous assessment"], ["Friday", "5:00 PM", "10%"]],
    )
    assert ev_hit is False
    assert page_hit is False
    assert missing == [["Friday", "5:00 PM", "10%"]]


def test_convincing_hallucination_rejected_and_offline_eval_runs(tmp_path: Path):
    assert evaluate.is_refusal_answer("The tuition fee is 1,200 ETB per credit hour.") is False
    assert evaluate.is_refusal_answer(NOT_FOUND_MESSAGE) is True

    report_path = tmp_path / "report.md"
    code = evaluate.main(
        ["--offline", "--top-k", "4", "--chunk-size", "80", "--chunk-overlap", "15", "--report-out", str(report_path)]
    )
    assert code == 0
    report_text = report_path.read_text(encoding="utf-8")
    assert "Phase 3 Retrieval Evaluation Report" in report_text
    assert "| Q01 |" in report_text
    assert "| Q12 |" in report_text
