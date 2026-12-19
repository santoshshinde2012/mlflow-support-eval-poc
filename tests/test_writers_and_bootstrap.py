"""Report writer, CLI summary and composition root tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from support_eval.bootstrap import BACKENDS, build_backend, build_pipeline
from support_eval.cli import build_parser, format_summary
from support_eval.config import RunConfig
from support_eval.data.loader import JsonDatasetLoader
from support_eval.domain.models import Dataset
from support_eval.domain.protocols import ReportWriter
from support_eval.reporting.writers import (
    CsvResultsWriter,
    JsonReportWriter,
    MarkdownReportWriter,
    PassRateChartWriter,
)


@pytest.fixture
def report() -> dict[str, object]:
    def summary(version: str, rate: float) -> dict[str, object]:
        return {
            "version": version,
            "run_id": f"run-{version}",
            "prompt_uri": f"prompts:/p/{version}",
            "questions": 2,
            "traces": 2,
            "passed": int(rate * 2),
            "overall_pass_rate": rate,
            "correctness_pass_rate": rate,
            "scorer_pass_rates": {"policy_accuracy": rate},
        }

    return {
        "baseline": summary("v1", 1.0),
        "candidate": summary("v2", 0.5),
        "regressions": [
            {
                "question_id": "Q2",
                "question": "Refund?",
                "scorer": "policy_accuracy",
                "candidate_rationale": "states wrong policy",
            }
        ],
        "improvements": [],
        "regressed_questions": ["Q2"],
        "improved_questions": [],
        "per_question": [
            {
                "question_id": "Q1",
                "category": "billing",
                "question": "Invoice?",
                "baseline_passed": True,
                "candidate_passed": True,
                "status": "unchanged_pass",
                "baseline_scores": {"policy_accuracy": True},
                "candidate_scores": {"policy_accuracy": True},
            },
            {
                "question_id": "Q2",
                "category": "billing",
                "question": "Refund?",
                "baseline_passed": True,
                "candidate_passed": False,
                "status": "regressed",
                "baseline_scores": {"policy_accuracy": True},
                "candidate_scores": {"policy_accuracy": False},
            },
        ],
        "gate": {"status": "FAIL", "reasons": ["1 critical regression(s)"]},
        "mlflow_comparison": None,
        "mlflow_version": "3.x",
        "backend": "rule-based",
    }


def test_writers_produce_all_report_files(report: dict[str, object], tmp_path: Path) -> None:
    writers: list[ReportWriter] = [
        JsonReportWriter(),
        MarkdownReportWriter(),
        CsvResultsWriter(),
        PassRateChartWriter(),
    ]
    paths = [w.write(report, tmp_path) for w in writers]
    assert [p.name for p in paths] == [
        "regression_report.json",
        "regression_report.md",
        "question_scores.csv",
        "pass_rate_chart.png",
    ]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert json.loads(paths[0].read_text())["gate"]["status"] == "FAIL"
    markdown = paths[1].read_text()
    assert "Quality gate: **FAIL**" in markdown
    assert "Q2: Refund?" in markdown
    rows = list(csv.DictReader(paths[2].open()))
    assert len(rows) == 2
    assert rows[1]["change"] == "regressed"
    assert paths[3].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_console_summary_lists_gate_and_regressions(report: dict[str, object]) -> None:
    text = format_summary(report)
    assert "Quality gate        : FAIL" in text
    assert "Q2 [policy_accuracy] Refund?" in text


def test_cli_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.backend == "rule-based"
    assert args.output_dir == Path("output")


def test_config_paths(tmp_path: Path) -> None:
    config = RunConfig(work_dir=tmp_path, output_dir=tmp_path / "out")
    assert config.tracking_uri.startswith("sqlite:///")
    assert config.tracking_uri.endswith("mlflow.db")
    assert config.artifact_root == tmp_path / "mlruns"


def test_build_backend_by_name(dataset: Dataset) -> None:
    from support_eval.assistant.prompts import StaticPromptCatalog

    assert BACKENDS == ("rule-based", "openai-compatible")
    backend = build_backend("rule-based", dataset, StaticPromptCatalog())
    assert backend.name == "rule-based"
    with pytest.raises(ValueError, match="Unknown backend"):
        build_backend("other", dataset, StaticPromptCatalog())


def test_build_pipeline(tmp_path: Path) -> None:
    pipeline = build_pipeline(RunConfig(work_dir=tmp_path, output_dir=tmp_path / "out"))
    assert pipeline is not None
    assert JsonDatasetLoader().load().questions
