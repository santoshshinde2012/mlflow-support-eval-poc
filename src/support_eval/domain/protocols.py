"""Small, focused interfaces (Interface Segregation Principle).

High-level code depends only on these abstractions (Dependency Inversion
Principle). Any implementation that satisfies a protocol can be swapped in
without changing its callers (Liskov Substitution Principle).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from support_eval.domain.models import (
    AssistantAnswer,
    Dataset,
    HelpArticle,
    ScoreOutcome,
    SupportQuestion,
    VersionEvaluation,
)


@runtime_checkable
class PolicyRetriever(Protocol):
    """Finds the help article that best matches a question."""

    def retrieve(self, question: str) -> HelpArticle:
        """Return the best matching help article."""
        ...


@runtime_checkable
class ResponseGenerator(Protocol):
    """Writes an answer from a question, an article and a prompt version."""

    def generate(
        self, question: str, article: HelpArticle, prompt_template: str, prompt_version: str
    ) -> str:
        """Return the answer text."""
        ...


@runtime_checkable
class AssistantBackend(Protocol):
    """Answers one support question end to end."""

    @property
    def name(self) -> str:
        """Backend name used in logs and reports."""
        ...

    def answer(self, question: str, prompt_version: str) -> AssistantAnswer:
        """Return the assistant answer for the question."""
        ...


@runtime_checkable
class QualityScorer(Protocol):
    """A deterministic, code-based quality check for one answer."""

    @property
    def name(self) -> str:
        """Scorer name used as the MLflow assessment name."""
        ...

    def score(
        self,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, Any],
        expectations: Mapping[str, Any],
    ) -> ScoreOutcome:
        """Score one answer against its expectations."""
        ...


@runtime_checkable
class DatasetLoader(Protocol):
    """Loads the evaluation dataset."""

    def load(self) -> Dataset:
        """Return the dataset."""
        ...


@runtime_checkable
class PromptCatalog(Protocol):
    """Provides the prompt templates under test."""

    def versions(self) -> Sequence[str]:
        """Return the prompt version labels in comparison order."""
        ...

    def template(self, version: str) -> str:
        """Return the prompt template for a version."""
        ...


@runtime_checkable
class ScorerFactory(Protocol):
    """Builds the native MLflow scorers used by evaluation."""

    def build(self) -> list[Any]:
        """Return MLflow scorer objects."""
        ...

    def names(self) -> list[str]:
        """Return scorer names in a stable order."""
        ...


@runtime_checkable
class Evaluator(Protocol):
    """Evaluates one assistant version with MLflow."""

    def evaluate(
        self,
        version: str,
        predict_fn: Callable[..., Any],
        questions: Sequence[SupportQuestion],
        prompt_uri: str,
    ) -> VersionEvaluation:
        """Run evaluation and return per-question results."""
        ...


@runtime_checkable
class ExperimentTracker(Protocol):
    """Records prompts, runs and traces in an experiment store."""

    def setup(self) -> str:
        """Configure tracking and return the experiment id."""
        ...

    def register_prompts(self, templates: Mapping[str, str]) -> dict[str, str]:
        """Register prompt versions and return a mapping of version to prompt URI."""
        ...

    def start_run(self, version: str, params: Mapping[str, str]) -> Any:
        """Return a context manager that opens a run for one prompt version."""
        ...

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log metrics on the active run."""
        ...

    def log_artifact(self, path: Path) -> None:
        """Log a file as an artifact of the active run."""
        ...

    def count_traces(self, run_id: str) -> int:
        """Count traces logged by a run."""
        ...


@runtime_checkable
class EvaluationComparator(Protocol):
    """Runs MLflow's paired comparison of two evaluation runs."""

    def compare(self, candidate_run_id: str, baseline_run_id: str) -> dict[str, Any]:
        """Return per-scorer comparison statistics."""
        ...


@runtime_checkable
class ReportWriter(Protocol):
    """Writes one kind of report file."""

    def write(self, report: Mapping[str, Any], output_dir: Path) -> Path:
        """Write the report and return the file path."""
        ...
