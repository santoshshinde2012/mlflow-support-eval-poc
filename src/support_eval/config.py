"""Run configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    """Settings for one quality-check run."""

    work_dir: Path
    output_dir: Path
    backend: str = "rule-based"
    experiment_name: str = "support-assistant-quality-check"
    dataset_path: Path | None = None

    @property
    def tracking_uri(self) -> str:
        """SQLite tracking store URI."""
        return f"sqlite:///{(self.work_dir / 'mlflow.db').resolve()}"

    @property
    def artifact_root(self) -> Path:
        """Directory for MLflow artifacts and trace data."""
        return self.work_dir / "mlruns"
