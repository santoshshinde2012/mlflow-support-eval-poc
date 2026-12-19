"""Adapt QualityScorer classes into native MLflow GenAI scorers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from mlflow.entities import Feedback
from mlflow.genai.scorers import scorer

from support_eval.domain.protocols import QualityScorer


def to_mlflow_scorer(quality_scorer: QualityScorer) -> Any:
    """Wrap a QualityScorer as an MLflow scorer that records a Feedback assessment."""

    @scorer(name=quality_scorer.name)
    def _adapted(
        inputs: dict[str, Any],
        outputs: Any,
        expectations: dict[str, Any] | None = None,
    ) -> Feedback:
        outcome = quality_scorer.score(inputs or {}, outputs, expectations or {})
        return Feedback(value=outcome.passed, rationale=outcome.rationale)

    return _adapted


class MlflowScorerFactory:
    """Builds MLflow scorers from a list of QualityScorer objects."""

    def __init__(self, scorers: Sequence[QualityScorer]) -> None:
        self._scorers = tuple(scorers)

    def build(self) -> list[Any]:
        """Return MLflow scorer objects."""
        return [to_mlflow_scorer(s) for s in self._scorers]

    def names(self) -> list[str]:
        """Return scorer names in a stable order."""
        return [s.name for s in self._scorers]
