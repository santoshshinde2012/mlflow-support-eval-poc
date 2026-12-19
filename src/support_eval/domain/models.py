"""Immutable domain models shared by every layer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class HelpArticle:
    """A help-desk article the assistant looks up before answering."""

    article_id: str
    title: str
    keywords: tuple[str, ...]
    content: str
    answers: Mapping[str, str] = field(default_factory=dict)
    defects: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "answers", MappingProxyType(dict(self.answers)))
        object.__setattr__(self, "defects", MappingProxyType(dict(self.defects)))


@dataclass(frozen=True)
class SupportQuestion:
    """One evaluation question with the facts a correct answer must contain."""

    question_id: str
    category: str
    article_id: str
    question: str
    required_facts: tuple[str, ...]
    forbidden_facts: tuple[str, ...] = ()
    requires_escalation: bool = False

    def expectations(self) -> dict[str, object]:
        """Return the ground truth in the shape MLflow passes to scorers."""
        return {
            "question_id": self.question_id,
            "category": self.category,
            "article_id": self.article_id,
            "required_facts": list(self.required_facts),
            "forbidden_facts": list(self.forbidden_facts),
            "requires_escalation": self.requires_escalation,
        }


@dataclass(frozen=True)
class Dataset:
    """The help articles and the evaluation questions."""

    articles: tuple[HelpArticle, ...]
    questions: tuple[SupportQuestion, ...]


@dataclass(frozen=True)
class AssistantAnswer:
    """The assistant output for one question."""

    answer: str
    article_id: str
    article_title: str
    prompt_version: str

    def as_dict(self) -> dict[str, str]:
        """Return a JSON-serialisable view used as the trace output."""
        return {
            "answer": self.answer,
            "article_id": self.article_id,
            "article_title": self.article_title,
            "prompt_version": self.prompt_version,
        }


@dataclass(frozen=True)
class ScoreOutcome:
    """The result of one scorer on one answer."""

    passed: bool
    rationale: str


@dataclass(frozen=True)
class QuestionResult:
    """All scorer outcomes for one question under one prompt version."""

    question_id: str
    question: str
    category: str
    answer: str
    trace_id: str
    scores: Mapping[str, bool]
    rationales: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "scores", MappingProxyType(dict(self.scores)))
        object.__setattr__(self, "rationales", MappingProxyType(dict(self.rationales)))

    @property
    def passed(self) -> bool:
        """True when every scorer passed."""
        return all(self.scores.values())


@dataclass(frozen=True)
class VersionEvaluation:
    """Evaluation results for one prompt version."""

    version: str
    run_id: str
    prompt_uri: str
    results: tuple[QuestionResult, ...]
    trace_count: int


@dataclass(frozen=True)
class ScoreChange:
    """A scorer outcome that changed between baseline and candidate."""

    question_id: str
    question: str
    scorer: str
    baseline_passed: bool
    candidate_passed: bool
    candidate_rationale: str
    baseline_answer: str
    candidate_answer: str


@dataclass(frozen=True)
class GateDecision:
    """Outcome of the release quality gate."""

    passed: bool
    reasons: tuple[str, ...]

    @property
    def status(self) -> str:
        """Return PASS or FAIL."""
        return "PASS" if self.passed else "FAIL"
