"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from support_eval.bootstrap import BACKENDS, build_pipeline
from support_eval.config import RunConfig


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="support-eval",
        description="Trace and evaluate a support assistant across two prompt versions.",
    )
    parser.add_argument("--work-dir", type=Path, default=Path("."), help="Where mlflow.db lives.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Report folder.")
    parser.add_argument("--backend", choices=BACKENDS, default="rule-based")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional dataset JSON.")
    parser.add_argument(
        "--experiment", default="support-assistant-quality-check", help="MLflow experiment name."
    )
    return parser


def format_summary(report: dict[str, Any]) -> str:
    """Render the console summary."""
    b, c = report["baseline"], report["candidate"]
    lines = [
        "Support assistant quality check",
        f"  MLflow version      : {report.get('mlflow_version')}",
        f"  Backend             : {report.get('backend')}",
        f"  Questions           : {b['questions']}",
        f"  Traces logged       : {b['version']}={b['traces']}, {c['version']}={c['traces']}",
        f"  Prompts             : {b['version']}={b['prompt_uri']}, "
        f"{c['version']}={c['prompt_uri']}",
        "",
        f"  {'Check':<24}{b['version']:>10}{c['version']:>10}",
    ]
    for name, rate in b["scorer_pass_rates"].items():
        lines.append(f"  {name:<24}{rate:>10.1%}{c['scorer_pass_rates'][name]:>10.1%}")
    lines.append(
        f"  {'all checks':<24}{b['overall_pass_rate']:>10.1%}{c['overall_pass_rate']:>10.1%}"
    )
    lines.append(
        f"  {'correctness checks':<24}{b['correctness_pass_rate']:>10.1%}"
        f"{c['correctness_pass_rate']:>10.1%}"
    )
    lines += ["", f"  Regressed questions : {', '.join(report['regressed_questions']) or 'none'}"]
    for r in report["regressions"]:
        lines.append(f"    - {r['question_id']} [{r['scorer']}] {r['question']}")
        lines.append(f"        {r['candidate_rationale']}")
    lines.append(f"  Improved questions  : {', '.join(report['improved_questions']) or 'none'}")
    lines += ["", f"  Quality gate        : {report['gate']['status']}"]
    lines += [f"    - {reason}" for reason in report["gate"]["reasons"]]
    lines += ["", "  Reports:"] + [f"    - {p}" for p in report.get("files", [])]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the quality check and return the gate exit code."""
    args = build_parser().parse_args(argv)
    config = RunConfig(
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        backend=args.backend,
        experiment_name=args.experiment,
        dataset_path=args.dataset,
    )
    result = build_pipeline(config).run()
    print(format_summary(result.report))
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
