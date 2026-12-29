from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from support_eval.experiments.lifecycle_gate import (
    BudgetGatePolicy,
    BudgetMeasuringPredictWrapper,
    PromptLifecycleExperiment,
    TraceSpanValidator,
)


@pytest.fixture
def fixed_clock(monkeypatch):
    # Keep the functional gate test independent of SQLite contention on busy CI.
    # make all still measures wall time against the unchanged release budget.
    monkeypatch.setattr("support_eval.experiments.lifecycle_gate.perf_counter", lambda: 1.0)


@pytest.mark.parametrize(("p95", "passes"), [(2000.0, True), (2000.1, False)])
def test_budget_uses_nearest_rank_and_includes_limit(p95, passes):
    wrapper = BudgetMeasuringPredictWrapper(Mock())
    wrapper.latencies_ms = [1.0] * 18 + [4000.0, p95]
    wrapper.output_tokens = [10] * 20
    result = wrapper.summarize("v3", BudgetGatePolicy())
    assert result.p95_latency_ms == p95
    assert result.budget_passed is passes


def test_trace_check_rejects_incomplete_run_even_when_total_matches(monkeypatch):
    from types import SimpleNamespace

    def trace(version):
        spans = [
            SimpleNamespace(name="support_assistant", attributes={"prompt_version": version}),
            SimpleNamespace(name="policy_lookup", inputs={"question": "q"}, outputs={"id": 1}),
            SimpleNamespace(name="generate_response", inputs={"id": 1}, outputs="answer"),
        ]
        return SimpleNamespace(data=SimpleNamespace(spans=spans))

    batches = {"a": [trace("v1")] * 2, "b": [], "c": [trace("v3")]}
    monkeypatch.setattr("mlflow.search_traces", lambda **kw: batches[kw["run_id"]])
    result = TraceSpanValidator().validate("123", {"v1": "a", "v2": "b", "v3": "c"}, 1)
    assert result.total_traces_checked == 3
    assert not result.all_traces_valid


@pytest.mark.usefixtures("fixed_clock")
def test_three_version_lifecycle_blocks_v2_and_approves_v3(tmp_path: Path) -> None:
    json_out = tmp_path / "lifecycle.json"
    report = PromptLifecycleExperiment(
        work_dir=tmp_path / "work",
        output_dir=tmp_path / "out",
        budget_policy=BudgetGatePolicy(
            max_p95_latency_ms=2000.0,
            max_mean_output_tokens=85.0,
            max_single_output_tokens=120,
        ),
    ).run(json_out=json_out)

    assert json_out.exists()
    assert report.versions_evaluated == ["v1", "v2", "v3"]

    # v2 regresses and must be blocked (Exit 1 / FAIL)
    assert report.v1_to_v2.quality_gate_status == "FAIL"
    assert report.v1_to_v2.combined_exit_code == 1
    assert report.v1_to_v2.regression_count == 6
    assert report.v1_to_v2.regressed_questions == ["Q07", "Q08", "Q09", "Q28", "Q29", "Q30"]

    # v3 fixes regressions, improves conciseness & citation, and passes all gates (Exit 0)
    assert report.v1_to_v3.quality_gate_status == "PASS"
    assert report.v1_to_v3.budget_gate_passed is True
    assert report.v1_to_v3.combined_exit_code == 0
    assert report.v1_to_v3.regression_count == 0
    assert report.v1_to_v3.improvement_count == 60

    # v3 uses significantly fewer tokens than v1 baseline
    assert report.budgets["v3"].mean_output_tokens < report.budgets["v1"].mean_output_tokens

    # Real MLflow 3 trace spans & tool arguments are 100% valid across all 3 versions
    assert report.trace_validation.all_traces_valid is True
    assert report.trace_validation.total_traces_checked == 90
    assert report.trace_validation.missing_or_invalid_args == 0


@pytest.mark.usefixtures("fixed_clock")
def test_end_to_end_orchestrator_verifies_full_lifecycle(tmp_path: Path) -> None:
    from support_eval.e2e import SupportEvalEndToEndOrchestrator

    summary_out = tmp_path / "output" / "e2e_summary.json"
    summary = SupportEvalEndToEndOrchestrator(
        work_dir=tmp_path,
        output_dir=tmp_path / "output",
    ).run(summary_out=summary_out)

    assert summary.all_passed is True
    assert summary.v1_to_v2_exit_code == 1
    assert summary.v1_to_v3_exit_code == 0
    assert summary.v1_to_v3_regressions == 0
    assert summary.total_traces_logged == 90
    assert summary.traces_passing_span_validation == summary.total_traces_logged
    assert summary.token_reduction_pct > 0
    assert summary_out.exists()
