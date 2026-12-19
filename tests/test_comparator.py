"""Regression comparator and quality gate tests."""

from __future__ import annotations

import pytest

from support_eval.domain.models import QuestionResult, VersionEvaluation
from support_eval.reporting.comparator import GatePolicy, RegressionComparator

SCORERS = ["policy_accuracy", "escalation_present", "no_prohibited_promise", "conciseness"]


def result(qid: str, **scores: bool) -> QuestionResult:
    full = {name: scores.get(name, True) for name in SCORERS}
    return QuestionResult(
        question_id=qid,
        question=f"Question {qid}?",
        category="billing",
        answer=f"answer {qid}",
        trace_id=f"tr-{qid}",
        scores=full,
        rationales={name: f"why {name}" for name in SCORERS},
    )


def evaluation(version: str, *results: QuestionResult) -> VersionEvaluation:
    return VersionEvaluation(version, f"run-{version}", f"prompts:/p/{version}", results, 3)


def test_detects_regression_even_when_average_improves() -> None:
    baseline = evaluation(
        "v1",
        result("Q1", conciseness=False),
        result("Q2", conciseness=False),
        result("Q3", conciseness=False),
    )
    candidate = evaluation(
        "v2",
        result("Q1"),
        result("Q2", policy_accuracy=False),
        result("Q3"),
    )
    report = RegressionComparator().compare(baseline, candidate, SCORERS)
    assert report["regressed_questions"] == ["Q2"]
    assert report["gate"]["status"] == "FAIL"  # type: ignore[index]
    reasons = report["gate"]["reasons"]  # type: ignore[index]
    assert any("critical regression" in r for r in reasons)


def test_gate_passes_when_candidate_only_improves() -> None:
    baseline = evaluation("v1", result("Q1", conciseness=False), result("Q2"))
    candidate = evaluation("v2", result("Q1"), result("Q2"))
    report = RegressionComparator().compare(baseline, candidate, SCORERS)
    assert report["gate"] == {"status": "PASS", "reasons": []}
    assert report["regressions"] == []
    assert report["improved_questions"] == ["Q1"]


def test_non_critical_regression_fails_only_when_configured() -> None:
    baseline = evaluation("v1", result("Q1"))
    candidate = evaluation("v2", result("Q1", conciseness=False))
    strict = RegressionComparator().compare(baseline, candidate, SCORERS)
    assert strict["gate"]["status"] == "FAIL"  # type: ignore[index]
    lenient = RegressionComparator(GatePolicy(fail_on_any_question_regression=False)).compare(
        baseline, candidate, SCORERS
    )
    assert lenient["gate"]["status"] == "PASS"  # type: ignore[index]


def test_minimum_pass_rate_rule() -> None:
    baseline = evaluation("v1", result("Q1"), result("Q2", policy_accuracy=False))
    candidate = evaluation("v2", result("Q1"), result("Q2", policy_accuracy=False))
    policy = GatePolicy(min_candidate_pass_rate=0.9)
    report = RegressionComparator(policy).compare(baseline, candidate, SCORERS)
    assert report["gate"]["status"] == "FAIL"  # type: ignore[index]
    assert "below the minimum" in report["gate"]["reasons"][0]  # type: ignore[index]


def test_mismatched_questions_raise() -> None:
    with pytest.raises(ValueError, match="same questions"):
        RegressionComparator().compare(
            evaluation("v1", result("Q1")), evaluation("v2", result("Q2")), SCORERS
        )


def test_summary_rates() -> None:
    baseline = evaluation("v1", result("Q1"), result("Q2", conciseness=False))
    candidate = evaluation("v2", result("Q1"), result("Q2"))
    report = RegressionComparator().compare(baseline, candidate, SCORERS)
    summary = report["baseline"]
    assert summary["overall_pass_rate"] == 0.5  # type: ignore[index]
    assert summary["correctness_pass_rate"] == 1.0  # type: ignore[index]
    assert summary["scorer_pass_rates"]["conciseness"] == 0.5  # type: ignore[index]
