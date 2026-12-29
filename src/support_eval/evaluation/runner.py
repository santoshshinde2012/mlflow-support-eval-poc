"""Run mlflow.genai.evaluate for one prompt version and collect per-question results."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from typing import Any

import mlflow
from mlflow.genai import evaluate

from support_eval.domain.models import QuestionResult, SupportQuestion, VersionEvaluation
from support_eval.domain.protocols import ExperimentTracker, ScorerFactory


class MlflowGenAIEvaluator:
    """Evaluates one prompt version with mlflow.genai.evaluate inside its own run."""

    def __init__(
        self,
        tracker: ExperimentTracker,
        scorer_factory: ScorerFactory,
        backend_name: str,
    ) -> None:
        self._tracker = tracker
        self._scorers = scorer_factory
        self._backend_name = backend_name

    def evaluate(
        self,
        version: str,
        predict_fn: Callable[..., Any],
        questions: Sequence[SupportQuestion],
        prompt_uri: str,
    ) -> VersionEvaluation:
        """Evaluate every question and return per-question scorer outcomes."""
        # Bound concurrent writes to the local SQLite store, including direct CLI runs.
        os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "2")
        data = [
            {"inputs": {"question": q.question}, "expectations": q.expectations()}
            for q in questions
        ]
        params = {
            "prompt_version": version,
            "prompt_uri": prompt_uri,
            "backend": self._backend_name,
            "question_count": str(len(questions)),
        }
        with self._tracker.start_run(version, params) as run_id:
            if prompt_uri.startswith("prompts:/"):
                mlflow.log_param("mlflow.prompt.uri", prompt_uri)
            result = evaluate(data=data, predict_fn=predict_fn, scorers=self._scorers.build())
            rows = result.tables["eval_results"].to_dict("records")
            results = tuple(self._to_result(row) for row in rows)
            results = tuple(sorted(results, key=lambda r: r.question_id))
        trace_count = self._tracker.count_traces(run_id)
        return VersionEvaluation(
            version=version,
            run_id=run_id,
            prompt_uri=prompt_uri,
            results=results,
            trace_count=trace_count,
        )

    def _to_result(self, row: dict[str, Any]) -> QuestionResult:
        request = _as_dict(row.get("request"))
        response = _as_dict(row.get("response"))
        expectations = _expectations_from_row(row)
        names = self._scorers.names()
        scores = {name: bool(row.get(f"{name}/value")) for name in names}
        rationales = _rationales(row.get("assessments"))
        question = str(request.get("question", ""))
        return QuestionResult(
            question_id=str(expectations.get("question_id") or question),
            question=question,
            category=str(expectations.get("category", "")),
            answer=str(response.get("answer", response if isinstance(response, str) else "")),
            trace_id=str(row.get("trace_id", "")),
            scores=scores,
            rationales={name: rationales.get(name, "") for name in names},
        )


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {"answer": value}
        return parsed if isinstance(parsed, dict) else {"answer": value}
    return {}


def _assessment_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return list(value) if isinstance(value, list | tuple) else []


def _field(item: Any, key: str) -> Any:
    if isinstance(item, dict):
        return item.get(key)
    return getattr(item, key, None)


def _rationales(assessments: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in _assessment_list(assessments):
        name = _field(item, "assessment_name") or _field(item, "name")
        rationale = _field(item, "rationale")
        if name:
            out[str(name)] = str(rationale or "")
    return out


def _expectations_from_row(row: dict[str, Any]) -> dict[str, Any]:
    """Recover expectations: MLflow stores them as expectation assessments on the trace."""
    direct = row.get("expectations")
    if isinstance(direct, dict) and direct:
        return direct
    out: dict[str, Any] = {}
    for item in _assessment_list(row.get("assessments")):
        expectation = _field(item, "expectation")
        if expectation is None:
            continue
        name = _field(item, "assessment_name") or _field(item, "name")
        value = _field(expectation, "value")
        if value is None and isinstance(expectation, dict):
            value = expectation.get("value")
        if name:
            out[str(name)] = value
    return out
