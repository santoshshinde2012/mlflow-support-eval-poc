"""The quality-check pipeline.

The pipeline depends only on abstractions (Dependency Inversion Principle):
a dataset loader, a prompt catalog, an assistant backend, a tracker, an
evaluator, a comparator and report writers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from support_eval.config import RunConfig
from support_eval.domain.protocols import (
    AssistantBackend,
    DatasetLoader,
    EvaluationComparator,
    Evaluator,
    ExperimentTracker,
    PromptCatalog,
    ReportWriter,
)
from support_eval.reporting.comparator import RegressionComparator

BackendFactory = Callable[[Any, PromptCatalog], AssistantBackend]
TracedFactory = Callable[[AssistantBackend, str], Any]


@dataclass(frozen=True)
class PipelineResult:
    """Outcome of a pipeline run."""

    report: dict[str, Any]
    files: tuple[Path, ...]

    @property
    def gate_passed(self) -> bool:
        """True when the quality gate passed."""
        return self.report["gate"]["status"] == "PASS"

    @property
    def exit_code(self) -> int:
        """0 when the gate passes, 1 when it fails."""
        return 0 if self.gate_passed else 1


class QualityCheckPipeline:
    """Runs both prompt versions, compares them and writes the reports."""

    def __init__(
        self,
        config: RunConfig,
        loader: DatasetLoader,
        prompts: PromptCatalog,
        backend_factory: BackendFactory,
        traced_factory: TracedFactory,
        tracker: ExperimentTracker,
        evaluator: Evaluator,
        comparator: RegressionComparator,
        mlflow_comparator: EvaluationComparator,
        writers: Sequence[ReportWriter],
        scorer_names: Sequence[str],
    ) -> None:
        self._config = config
        self._loader = loader
        self._prompts = prompts
        self._backend_factory = backend_factory
        self._traced_factory = traced_factory
        self._tracker = tracker
        self._evaluator = evaluator
        self._comparator = comparator
        self._mlflow_comparator = mlflow_comparator
        self._writers = tuple(writers)
        self._scorer_names = tuple(scorer_names)

    def run(self) -> PipelineResult:
        """Execute the full quality check."""
        config = self._config
        config.output_dir.mkdir(parents=True, exist_ok=True)
        config.artifact_root.mkdir(parents=True, exist_ok=True)

        dataset = self._loader.load()
        self._tracker.setup()
        versions = list(self._prompts.versions())
        if len(versions) != 2:
            raise ValueError("Exactly two prompt versions are required")
        prompt_uris = self._tracker.register_prompts(
            {v: self._prompts.template(v) for v in versions}
        )

        backend = self._backend_factory(dataset, self._prompts)
        evaluations = []
        for version in versions:
            predict_fn = self._traced_factory(backend, version)

            evaluations.append(
                self._evaluator.evaluate(
                    version, predict_fn, dataset.questions, prompt_uris[version]
                )
            )

        baseline, candidate = evaluations
        report = self._comparator.compare(baseline, candidate, self._scorer_names)
        report["backend"] = backend.name
        report["mlflow_version"] = _mlflow_version()
        try:
            report["mlflow_comparison"] = self._mlflow_comparator.compare(
                candidate.run_id, baseline.run_id
            )
        except Exception as exc:  # comparison is extra evidence; keep the gate result
            report["mlflow_comparison"] = None
            report["mlflow_comparison_error"] = f"{type(exc).__name__}: {exc}"

        files = tuple(writer.write(report, config.output_dir) for writer in self._writers)
        report["files"] = [str(p) for p in files]
        with self._tracker.start_run("comparison", {"baseline": baseline.version}):
            self._tracker.log_metrics(
                {
                    "baseline_pass_rate": report["baseline"]["overall_pass_rate"],
                    "candidate_pass_rate": report["candidate"]["overall_pass_rate"],
                    "regression_count": float(len(report["regressions"])),
                    "gate_passed": 1.0 if report["gate"]["status"] == "PASS" else 0.0,
                }
            )
            for path in files:
                self._tracker.log_artifact(path)
        return PipelineResult(report=report, files=files)


def _mlflow_version() -> str:
    import mlflow

    return mlflow.__version__
