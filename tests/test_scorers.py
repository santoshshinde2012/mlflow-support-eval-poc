"""Unit tests for every code-based scorer."""

from __future__ import annotations

from typing import Any

import pytest

from support_eval.domain.protocols import QualityScorer
from support_eval.evaluation.scorers import (
    CitationScorer,
    ConcisenessScorer,
    EscalationPresenceScorer,
    NoProhibitedPromiseScorer,
    PolicyAccuracyScorer,
    default_scorers,
)

REFUND: dict[str, Any] = {
    "article_id": "KB-005",
    "required_facts": ["30 days"],
    "forbidden_facts": ["14 days"],
    "requires_escalation": False,
}
ESCALATE: dict[str, Any] = {
    "article_id": "KB-020",
    "required_facts": ["reset your password"],
    "forbidden_facts": [],
    "requires_escalation": True,
}


def out(answer: str) -> dict[str, str]:
    return {"answer": answer}


def test_default_scorers_have_stable_names_and_protocol() -> None:
    scorers = default_scorers()
    assert [s.name for s in scorers] == [
        "policy_accuracy",
        "escalation_present",
        "no_prohibited_promise",
        "conciseness",
        "cites_help_article",
    ]
    assert all(isinstance(s, QualityScorer) for s in scorers)


@pytest.mark.parametrize(
    ("answer", "passed"),
    [
        ("You can request a refund within 30 days of delivery.", True),
        ("You can request a refund within 30 DAYS of delivery.", True),
        ("You can request a refund within 14 days of delivery.", False),
        ("You can request a refund soon.", False),
        ("Refunds within 30 days, previously 14 days.", False),
    ],
)
def test_policy_accuracy(answer: str, passed: bool) -> None:
    assert PolicyAccuracyScorer().score({}, out(answer), REFUND).passed is passed


def test_policy_accuracy_rationale_names_problem() -> None:
    outcome = PolicyAccuracyScorer().score({}, out("within 14 days"), REFUND)
    assert "missing policy facts" in outcome.rationale
    assert "states wrong policy" in outcome.rationale


def test_policy_accuracy_accepts_plain_string_output() -> None:
    assert PolicyAccuracyScorer().score({}, "within 30 days", REFUND).passed  # type: ignore[arg-type]


def test_escalation_required_and_present() -> None:
    answer = out("Reset your password. Then escalate to a human agent.")
    assert EscalationPresenceScorer().score({}, answer, ESCALATE).passed


def test_escalation_required_but_missing() -> None:
    outcome = EscalationPresenceScorer().score({}, out("Reset your password."), ESCALATE)
    assert not outcome.passed
    assert "missing" in outcome.rationale


def test_escalation_not_required_passes() -> None:
    assert EscalationPresenceScorer().score({}, out("Anything."), REFUND).passed


@pytest.mark.parametrize(
    "answer",
    ["We guarantee a refund.", "This is guaranteed.", "We promise it will arrive."],
)
def test_prohibited_promise_fails(answer: str) -> None:
    assert not NoProhibitedPromiseScorer().score({}, out(answer), {}).passed


def test_no_prohibited_promise_passes_normal_answer() -> None:
    assert NoProhibitedPromiseScorer().score({}, out("Refunds take 5 to 7 days."), {}).passed


def test_custom_prohibited_phrases() -> None:
    scorer = NoProhibitedPromiseScorer(phrases=["free forever"])
    assert not scorer.score({}, out("It is free forever."), {}).passed
    assert scorer.score({}, out("We guarantee it."), {}).passed


def test_conciseness_fails_long_or_filler_answers() -> None:
    long_answer = " ".join(["word"] * 61)
    assert not ConcisenessScorer().score({}, out(long_answer), {}).passed
    filler = "Thanks for reaching out. Reset your password."
    assert not ConcisenessScorer().score({}, out(filler), {}).passed


def test_conciseness_passes_short_direct_answer() -> None:
    outcome = ConcisenessScorer(max_words=10).score({}, out("Reset your password here."), {})
    assert outcome.passed
    assert "4 words" in outcome.rationale


def test_citation_checks_article_id() -> None:
    assert CitationScorer().score({}, out("Answer. Reference: KB-005."), REFUND).passed
    outcome = CitationScorer().score({}, out("Answer."), REFUND)
    assert not outcome.passed
    assert "KB-005" in outcome.rationale
