"""MLflow implementation of the ExperimentTracker and EvaluationComparator interfaces."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

PROMPT_NAME = "support-assistant-prompt"


class MlflowExperimentTracker:
    """Stores runs, traces and prompt versions in a local MLflow tracking store."""

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        artifact_root: Path | None = None,
        prompt_name: str = PROMPT_NAME,
    ) -> None:
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._artifact_root = artifact_root
        self._prompt_name = prompt_name
        self._experiment_id: str | None = None

    @property
    def experiment_id(self) -> str:
        """Experiment id, available after setup."""
        if self._experiment_id is None:
            raise RuntimeError("Call setup() first")
        return self._experiment_id

    def setup(self) -> str:
        """Point MLflow at the tracking store and create the experiment if needed."""
        mlflow.set_tracking_uri(self._tracking_uri)
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name(self._experiment_name)
        if experiment is None:
            artifact_location = (
                self._artifact_root.resolve().as_uri() if self._artifact_root else None
            )
            self._experiment_id = client.create_experiment(
                self._experiment_name, artifact_location=artifact_location
            )
        else:
            self._experiment_id = experiment.experiment_id
        mlflow.set_experiment(experiment_id=self._experiment_id)
        mlflow.tracing.enable()
        return self._experiment_id

    def register_prompts(self, templates: Mapping[str, str]) -> dict[str, str]:
        """Register each prompt version in order and return its prompt URI."""
        uris: dict[str, str] = {}
        for version, template in templates.items():
            prompt = mlflow.genai.register_prompt(
                name=self._prompt_name,
                template=template,
                commit_message=f"Support assistant prompt {version}",
                tags={"assistant_version": version},
            )
            mlflow.genai.set_prompt_version_tag(
                name=self._prompt_name,
                version=prompt.version,
                key="assistant_version",
                value=version,
            )
            uris[version] = f"prompts:/{self._prompt_name}/{prompt.version}"
        return uris

    @contextmanager
    def start_run(self, version: str, params: Mapping[str, str]) -> Iterator[str]:
        """Open a run for one prompt version and yield its run id."""
        with mlflow.start_run(run_name=f"prompt-{version}") as run:
            mlflow.set_tag("prompt_version", version)
            mlflow.log_params(dict(params))
            yield run.info.run_id

    def log_metrics(self, metrics: Mapping[str, float]) -> None:
        """Log metrics on the active run."""
        mlflow.log_metrics(dict(metrics))

    def log_artifact(self, path: Path) -> None:
        """Log a file on the active run."""
        mlflow.log_artifact(str(path))

    def count_traces(self, run_id: str) -> int:
        """Count traces produced by a run."""
        mlflow.flush_trace_async_logging()
        traces = mlflow.search_traces(
            locations=[self.experiment_id], run_id=run_id, return_type="list"
        )
        return len(traces)


class MlflowEvaluationComparator:
    """Runs mlflow.genai.compare_evaluations on two evaluation runs."""

    def compare(self, candidate_run_id: str, baseline_run_id: str) -> dict[str, Any]:
        """Return per-scorer paired comparison statistics as plain data."""
        result = mlflow.genai.compare_evaluations(candidate_run_id, baseline_run_id)
        scorers: dict[str, Any] = {}
        for name, item in result.scorers.items():
            scorers[name] = {
                "status": item.status,
                "paired_count": item.n_paired,
                "baseline_mean": _round(item.baseline_mean),
                "candidate_mean": _round(item.candidate_mean),
                "mean_difference": _round(item.diff),
                "test_name": item.method,
                "p_value": _round(item.p_value),
            }
        return {
            "paired_row_count": len(result.paired_rows),
            "scorers": scorers,
        }


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 4)
