"""Zero-friction end-to-end orchestrator for MLflow Support Assistant Evaluation POC."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from support_eval.experiments.lifecycle_gate import (
    BudgetGatePolicy,
    PromptLifecycleExperiment,
)


@dataclass(frozen=True)
class SupportEvalEndToEndSummary:
    """Consolidated end-to-end verification summary across the 3-version lifecycle."""

    versions_evaluated: list[str]
    total_traces_logged: int
    traces_passing_span_validation: int
    v1_to_v2_exit_code: int
    v1_to_v2_regressions: int
    v1_to_v3_exit_code: int
    v1_to_v3_regressions: int
    v1_to_v3_improvements: int
    v1_mean_output_tokens: float
    v3_mean_output_tokens: float
    token_reduction_pct: float
    all_passed: bool
    elapsed_seconds: float
    lifecycle_report_path: str
    mlflow_db_path: str

    def format_report(self) -> str:
        """Render a concise human-readable end-to-end summary."""
        status = "PASS" if self.all_passed else "FAIL"
        lines = [
            "================================================================",
            f"MLflow Support Assistant Eval — End-to-End Summary [{status}]",
            "================================================================",
            f"  Prompt versions      : {', '.join(self.versions_evaluated)}",
            f"  Local gate v1 -> v2  : Exit {self.v1_to_v2_exit_code} "
            f"(caught {self.v1_to_v2_regressions} regressions — expected fail)",
            f"  Local gate v1 -> v3  : Exit {self.v1_to_v3_exit_code} "
            f"({self.v1_to_v3_regressions} regressions, "
            f"{self.v1_to_v3_improvements} improvements — expected pass)",
            f"  Token budget v1 -> v3: {self.v1_mean_output_tokens:.2f} -> "
            f"{self.v3_mean_output_tokens:.2f} mean output tokens "
            f"(-{self.token_reduction_pct:.1f}%)",
            f"  Trace span validation: {self.traces_passing_span_validation}/"
            f"{self.total_traces_logged} AGENT/RETRIEVER/LLM traces valid",
            f"  Elapsed time         : {self.elapsed_seconds:.2f}s",
            f"  Lifecycle JSON       : {self.lifecycle_report_path}",
            f"  Inspect in MLflow UI : mlflow ui --backend-store-uri "
            f"sqlite:///{self.mlflow_db_path} --port 5000",
            "================================================================",
        ]
        return "\n".join(lines)


class SupportEvalEndToEndOrchestrator:
    """Runs 3-version prompt registration, 90-trace evaluation, quality gate, and span checks."""

    def __init__(
        self,
        work_dir: Path,
        output_dir: Path,
        budget_policy: BudgetGatePolicy | None = None,
    ) -> None:
        self._work_dir = work_dir
        self._output_dir = output_dir
        self._budget_policy = budget_policy or BudgetGatePolicy()

    def run(self, summary_out: Path | None = None) -> SupportEvalEndToEndSummary:
        """Execute full 3-version prompt lifecycle and return a typed summary."""
        started = time.perf_counter()
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        db_path = self._work_dir / "mlflow.db"
        lifecycle_json = self._output_dir / "lifecycle_report.json"

        report = PromptLifecycleExperiment(
            work_dir=self._work_dir,
            output_dir=self._output_dir,
            budget_policy=self._budget_policy,
        ).run(json_out=lifecycle_json)

        v1_tokens = report.budgets["v1"].mean_output_tokens
        v3_tokens = report.budgets["v3"].mean_output_tokens
        token_reduction = (
            round(((v1_tokens - v3_tokens) / v1_tokens) * 100.0, 1) if v1_tokens > 0 else 0.0
        )

        gate_v2_blocked = (
            report.v1_to_v2.combined_exit_code == 1 and report.v1_to_v2.regression_count > 0
        )
        gate_v3_passed = (
            report.v1_to_v3.combined_exit_code == 0 and report.v1_to_v3.regression_count == 0
        )
        tv = report.trace_validation
        valid_traces = (
            tv.total_traces_checked
            if tv.all_traces_valid
            else max(0, tv.total_traces_checked - tv.missing_or_invalid_args)
        )
        traces_ok = (
            tv.all_traces_valid
            and tv.total_traces_checked >= 90
            and tv.missing_or_invalid_args == 0
        )
        all_passed = gate_v2_blocked and gate_v3_passed and traces_ok and token_reduction > 0

        summary = SupportEvalEndToEndSummary(
            versions_evaluated=report.versions_evaluated,
            total_traces_logged=tv.total_traces_checked,
            traces_passing_span_validation=valid_traces,
            v1_to_v2_exit_code=report.v1_to_v2.combined_exit_code,
            v1_to_v2_regressions=report.v1_to_v2.regression_count,
            v1_to_v3_exit_code=report.v1_to_v3.combined_exit_code,
            v1_to_v3_regressions=report.v1_to_v3.regression_count,
            v1_to_v3_improvements=report.v1_to_v3.improvement_count,
            v1_mean_output_tokens=v1_tokens,
            v3_mean_output_tokens=v3_tokens,
            token_reduction_pct=token_reduction,
            all_passed=all_passed,
            elapsed_seconds=round(time.perf_counter() - started, 2),
            lifecycle_report_path=str(lifecycle_json),
            mlflow_db_path=str(db_path),
        )

        if summary_out is not None:
            summary_out.parent.mkdir(parents=True, exist_ok=True)
            summary_out.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")
        return summary
