"""End-to-end test: real MLflow tracking, tracing, prompt registry and evaluation."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

from support_eval.bootstrap import build_pipeline
from support_eval.cli import main
from support_eval.config import RunConfig
from support_eval.pipeline.quality_check import PipelineResult


@pytest.fixture(scope="module")
def e2e(tmp_path_factory: pytest.TempPathFactory) -> tuple[PipelineResult, Path, Path]:
    work = tmp_path_factory.mktemp("e2e")
    output = work / "output"
    result = build_pipeline(RunConfig(work_dir=work, output_dir=output)).run()
    return result, work, output


def test_gate_fails_and_names_regressed_questions(
    e2e: tuple[PipelineResult, Path, Path],
) -> None:
    result, _, _ = e2e
    report = result.report
    assert report["gate"]["status"] == "FAIL"
    assert result.exit_code == 1
    assert report["regressed_questions"] == ["Q07", "Q08", "Q09", "Q28", "Q29", "Q30"]
    by_question = {(r["question_id"], r["scorer"]) for r in report["regressions"]}
    assert ("Q07", "policy_accuracy") in by_question
    assert ("Q30", "escalation_present") in by_question


def test_v2_improves_style_and_some_policy(e2e: tuple[PipelineResult, Path, Path]) -> None:
    report = e2e[0].report
    v1 = report["baseline"]["scorer_pass_rates"]
    v2 = report["candidate"]["scorer_pass_rates"]
    assert v1["conciseness"] == 0.0 and v2["conciseness"] == 1.0
    assert v1["cites_help_article"] == 0.0 and v2["cites_help_article"] == 1.0
    improved = {(r["question_id"], r["scorer"]) for r in report["improvements"]}
    assert {("Q14", "policy_accuracy"), ("Q15", "policy_accuracy"), ("Q26", "policy_accuracy")} <= (
        improved
    )
    assert v1["policy_accuracy"] == v2["policy_accuracy"] == 0.9


def test_traces_prompts_and_runs_are_stored_in_sqlite(
    e2e: tuple[PipelineResult, Path, Path],
) -> None:
    result, work, _ = e2e
    report = result.report
    assert (work / "mlflow.db").exists()
    assert report["baseline"]["traces"] == 30
    assert report["candidate"]["traces"] == 30
    mlflow.set_tracking_uri(f"sqlite:///{(work / 'mlflow.db').resolve()}")
    assert report["baseline"]["prompt_uri"].startswith("prompts:/support-assistant-prompt/")
    for version in ("baseline", "candidate"):
        prompt = mlflow.genai.load_prompt(report[version]["prompt_uri"])
        assert "{{question}}" in prompt.template
    experiment = mlflow.get_experiment_by_name("support-assistant-quality-check")
    assert experiment is not None
    traces = mlflow.search_traces(locations=[experiment.experiment_id], return_type="list")
    assert len(traces) == 60
    span_types = {span.span_type for span in traces[0].data.spans}
    assert {"AGENT", "RETRIEVER", "LLM"} <= span_types
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    assert set(runs["tags.mlflow.runName"]) == {"prompt-v1", "prompt-v2", "prompt-comparison"}


def test_q07_lookup_already_contains_scripted_v2_deadline(e2e):
    _, work, _ = e2e
    mlflow.set_tracking_uri(f"sqlite:///{(work / 'mlflow.db').resolve()}")
    experiment = mlflow.get_experiment_by_name("support-assistant-quality-check")
    traces = mlflow.search_traces(locations=[experiment.experiment_id], return_type="list")
    matches = []
    for trace in traces:
        spans = {s.name: s for s in trace.data.spans}
        if (
            spans["support_assistant"].attributes["prompt_version"] == "v2"
            and spans["policy_lookup"].inputs["question"] == "How do I request a refund?"
        ):
            matches.append(spans)
    (refund,) = matches
    article = refund["policy_lookup"].outputs
    assert article["article_id"] == "KB-005"
    assert "30 days" in article["content"]
    answers = article["answers"]
    if isinstance(answers, str):
        answers = ast.literal_eval(answers)
    assert "14 days" in answers["v2"]
    assert refund["generate_response"].outputs.startswith(answers["v2"])


def test_mlflow_paired_comparison_pairs_all_rows(
    e2e: tuple[PipelineResult, Path, Path],
) -> None:
    comparison = e2e[0].report["mlflow_comparison"]
    assert comparison is not None
    assert comparison["paired_row_count"] == 30
    assert comparison["scorers"]["policy_accuracy"]["mean_difference"] == 0.0


def test_report_files_written(e2e: tuple[PipelineResult, Path, Path]) -> None:
    _, _, output = e2e
    for name in (
        "regression_report.json",
        "regression_report.md",
        "question_scores.csv",
    ):
        assert (output / name).exists()
    saved = json.loads((output / "regression_report.json").read_text())
    assert len(saved["per_question"]) == 30


def test_cli_returns_gate_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--work-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")])
    assert code == 1
    assert "Quality gate        : FAIL" in capsys.readouterr().out
