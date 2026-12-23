"""Report writers: JSON evidence, Markdown summary, and CSV table."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


class JsonReportWriter:
    """Writes the full evidence as JSON."""

    def write(self, report: Mapping[str, Any], output_dir: Path) -> Path:
        """Write regression_report.json."""
        path = output_dir / "regression_report.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


class CsvResultsWriter:
    """Writes one row per question and scorer for both versions."""

    def write(self, report: Mapping[str, Any], output_dir: Path) -> Path:
        """Write question_scores.csv."""
        path = output_dir / "question_scores.csv"
        base = report["baseline"]["version"]
        cand = report["candidate"]["version"]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["question_id", "category", "question", "scorer", base, cand, "change"])
            for row in report["per_question"]:
                for scorer, b in row["baseline_scores"].items():
                    c = row["candidate_scores"][scorer]
                    change = "regressed" if b and not c else "improved" if c and not b else "same"
                    writer.writerow(
                        [
                            row["question_id"],
                            row["category"],
                            row["question"],
                            scorer,
                            "pass" if b else "fail",
                            "pass" if c else "fail",
                            change,
                        ]
                    )
        return path


class MarkdownReportWriter:
    """Writes a readable Markdown comparison report."""

    def write(self, report: Mapping[str, Any], output_dir: Path) -> Path:
        """Write regression_report.md."""
        b, c = report["baseline"], report["candidate"]
        gate = report["gate"]
        lines = [
            "# Support assistant quality check: prompt comparison",
            "",
            f"Quality gate: **{gate['status']}**",
            "",
        ]
        lines += [f"- {reason}" for reason in gate["reasons"]] or ["- No regressions found."]
        lines += [
            "",
            "## Summary",
            "",
            f"| Metric | {b['version']} (baseline) | {c['version']} (candidate) |",
            "| --- | --- | --- |",
            f"| Prompt | {b['prompt_uri']} | {c['prompt_uri']} |",
            f"| Questions | {b['questions']} | {c['questions']} |",
            f"| Traces logged | {b['traces']} | {c['traces']} |",
            f"| Questions passing every check | {b['passed']} | {c['passed']} |",
            f"| Overall pass rate | {_pct(b['overall_pass_rate'])} "
            f"| {_pct(c['overall_pass_rate'])} |",
            f"| Correctness pass rate (policy, escalation, promises) "
            f"| {_pct(b['correctness_pass_rate'])} | {_pct(c['correctness_pass_rate'])} |",
        ]
        for scorer, rate in b["scorer_pass_rates"].items():
            lines.append(f"| {scorer} | {_pct(rate)} | {_pct(c['scorer_pass_rates'][scorer])} |")
        lines += ["", "## Regressions (passed on baseline, failed on candidate)", ""]
        if report["regressions"]:
            lines += [
                "| Question | Scorer | Why the candidate failed |",
                "| --- | --- | --- |",
            ]
            for r in report["regressions"]:
                lines.append(
                    f"| {r['question_id']}: {r['question']} | {r['scorer']} "
                    f"| {r['candidate_rationale']} |"
                )
        else:
            lines.append("None.")
        lines += ["", "## Improvements (failed on baseline, passed on candidate)", ""]
        if report["improvements"]:
            lines += ["| Question | Scorer |", "| --- | --- |"]
            for r in report["improvements"]:
                lines.append(f"| {r['question_id']}: {r['question']} | {r['scorer']} |")
        else:
            lines.append("None.")
        lines += [
            "",
            "## Question by question",
            "",
            f"| Question | Category | {b['version']} | {c['version']} | Status |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in report["per_question"]:
            lines.append(
                f"| {row['question_id']}: {row['question']} | {row['category']} "
                f"| {'pass' if row['baseline_passed'] else 'fail'} "
                f"| {'pass' if row['candidate_passed'] else 'fail'} | {row['status']} |"
            )
        comparison = report.get("mlflow_comparison")
        if comparison:
            lines += [
                "",
                "## MLflow paired comparison",
                "",
                f"Paired rows: {comparison['paired_row_count']}",
                "",
                "| Scorer | Baseline mean | Candidate mean | Difference | Test | p-value |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            for name, item in comparison["scorers"].items():
                lines.append(
                    f"| {name} | {item['baseline_mean']} | {item['candidate_mean']} "
                    f"| {item['mean_difference']} | {item['test_name']} | {item['p_value']} |"
                )
        path = output_dir / "regression_report.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path
