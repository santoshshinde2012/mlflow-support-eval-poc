#!/usr/bin/env python3
"""Single-command end-to-end runner for the MLflow Support Assistant Evaluation POC."""

from __future__ import annotations

import argparse
from pathlib import Path

from support_eval.e2e import SupportEvalEndToEndOrchestrator


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 3-version MLflow prompt lifecycle, quality gates, and trace validation."
    )
    parser.add_argument("--work-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    orchestrator = SupportEvalEndToEndOrchestrator(
        work_dir=args.work_dir,
        output_dir=args.output_dir,
    )
    summary = orchestrator.run(summary_out=args.output_dir / "e2e_summary.json")
    print(summary.format_report())
    return 0 if summary.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
