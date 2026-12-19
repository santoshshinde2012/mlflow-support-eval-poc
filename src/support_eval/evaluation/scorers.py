"""Deterministic, code-based quality scorers.

Each scorer is a small class implementing the QualityScorer protocol. A new
check is added by writing a new class and registering it in the composition
root; no existing scorer or runner code changes (Open/Closed Principle).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from support_eval.assistant.knowledge_base import normalize
from support_eval.domain.models import ScoreOutcome

_WORD = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?")


def _answer(outputs: Mapping[str, Any] | str) -> str:
    if isinstance(outputs, str):
        return outputs
    return str(outputs.get("answer", ""))


def _contains(text: str, phrase: str) -> bool:
    return f" {normalize(phrase)} " in f" {normalize(text)} "


class PolicyAccuracyScorer:
    """Passes when every required policy fact is present and no wrong fact appears."""

    name = "policy_accuracy"

    def score(
        self,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any] | str,
        expectations: Mapping[str, Any],
    ) -> ScoreOutcome:
        """Check required and forbidden facts."""
        del inputs
        answer = _answer(outputs)
        missing = [f for f in expectations.get("required_facts", []) if not _contains(answer, f)]
        wrong = [f for f in expectations.get("forbidden_facts", []) if _contains(answer, f)]
        if missing or wrong:
            parts = []
            if missing:
                parts.append(f"missing policy facts: {missing}")
            if wrong:
                parts.append(f"states wrong policy: {wrong}")
            return ScoreOutcome(False, "; ".join(parts))
        return ScoreOutcome(True, "All required policy facts are present and correct.")


class EscalationPresenceScorer:
    """Passes when questions that need a human agent mention the escalation step."""

    name = "escalation_present"
    escalation_phrase = "escalate to a human agent"

    def score(
        self,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any] | str,
        expectations: Mapping[str, Any],
    ) -> ScoreOutcome:
        """Check the escalation step when the question requires it."""
        del inputs
        if not expectations.get("requires_escalation", False):
            return ScoreOutcome(True, "No escalation step is required for this question.")
        if _contains(_answer(outputs), self.escalation_phrase):
            return ScoreOutcome(True, "The answer includes the escalation step.")
        return ScoreOutcome(False, "The answer is missing the step: escalate to a human agent.")


class NoProhibitedPromiseScorer:
    """Passes when the answer makes no promise the support policy does not allow."""

    name = "no_prohibited_promise"
    default_phrases = (
        "guarantee",
        "guaranteed",
        "we promise",
        "full refund immediately",
        "no questions asked",
        "always free",
    )

    def __init__(self, phrases: Sequence[str] | None = None) -> None:
        self._phrases = tuple(phrases or self.default_phrases)

    def score(
        self,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any] | str,
        expectations: Mapping[str, Any],
    ) -> ScoreOutcome:
        """Check for prohibited promise phrases."""
        del inputs, expectations
        found = [p for p in self._phrases if _contains(_answer(outputs), p)]
        if found:
            return ScoreOutcome(False, f"Prohibited promise found: {found}")
        return ScoreOutcome(True, "No prohibited promises.")


class ConcisenessScorer:
    """Passes when the answer stays within a word limit and has no filler phrases."""

    name = "conciseness"
    default_fillers = (
        "thanks for reaching out",
        "i hope this helps",
        "happy to help",
        "great question",
    )

    def __init__(self, max_words: int = 60, fillers: Sequence[str] | None = None) -> None:
        self._max_words = max_words
        self._fillers = tuple(fillers or self.default_fillers)

    def score(
        self,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any] | str,
        expectations: Mapping[str, Any],
    ) -> ScoreOutcome:
        """Check word count and filler phrases."""
        del inputs, expectations
        answer = _answer(outputs)
        words = len(_WORD.findall(answer))
        filler = [f for f in self._fillers if _contains(answer, f)]
        problems = []
        if words > self._max_words:
            problems.append(f"{words} words exceeds the limit of {self._max_words}")
        if filler:
            problems.append(f"filler phrases: {filler}")
        if problems:
            return ScoreOutcome(False, "; ".join(problems))
        return ScoreOutcome(True, f"{words} words, no filler phrases.")


class CitationScorer:
    """Passes when the answer references the help article it used."""

    name = "cites_help_article"

    def score(
        self,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any] | str,
        expectations: Mapping[str, Any],
    ) -> ScoreOutcome:
        """Check that the expected article id appears in the answer."""
        del inputs
        article_id = str(expectations.get("article_id", ""))
        if article_id and article_id.lower() in _answer(outputs).lower():
            return ScoreOutcome(True, f"Cites {article_id}.")
        return ScoreOutcome(False, f"Does not cite the help article {article_id}.")


def default_scorers() -> list[Any]:
    """Return the standard scorer set in report order."""
    return [
        PolicyAccuracyScorer(),
        EscalationPresenceScorer(),
        NoProhibitedPromiseScorer(),
        ConcisenessScorer(),
        CitationScorer(),
    ]
