"""Composition root: builds the object graph from configuration.

This is the only place that knows concrete classes. Everything else depends on
the protocols in support_eval.domain.protocols.
"""

from __future__ import annotations

from support_eval.assistant.backends import OpenAICompatibleBackend, RuleBasedSupportAssistant
from support_eval.assistant.knowledge_base import KeywordPolicyRetriever
from support_eval.assistant.prompts import StaticPromptCatalog
from support_eval.config import RunConfig
from support_eval.data.loader import JsonDatasetLoader
from support_eval.domain.models import Dataset
from support_eval.domain.protocols import AssistantBackend, PromptCatalog
from support_eval.evaluation.mlflow_scorers import MlflowScorerFactory
from support_eval.evaluation.runner import MlflowGenAIEvaluator
from support_eval.evaluation.scorers import default_scorers
from support_eval.pipeline.quality_check import QualityCheckPipeline
from support_eval.reporting.comparator import GatePolicy, RegressionComparator
from support_eval.reporting.writers import (
    CsvResultsWriter,
    JsonReportWriter,
    MarkdownReportWriter,
    PassRateChartWriter,
)
from support_eval.tracking.mlflow_tracker import (
    MlflowEvaluationComparator,
    MlflowExperimentTracker,
)
from support_eval.tracking.traced_assistant import TracedAssistant

BACKENDS = ("rule-based", "openai-compatible")


def build_backend(name: str, dataset: Dataset, prompts: PromptCatalog) -> AssistantBackend:
    """Create the assistant backend by name."""
    retriever = KeywordPolicyRetriever(dataset.articles)
    if name == "rule-based":
        return RuleBasedSupportAssistant(retriever, prompts)
    if name == "openai-compatible":
        return OpenAICompatibleBackend.from_env(retriever, prompts)
    raise ValueError(f"Unknown backend {name!r}. Choose one of {BACKENDS}.")


def build_pipeline(config: RunConfig) -> QualityCheckPipeline:
    """Wire all components for a quality-check run."""
    prompts = StaticPromptCatalog()
    scorer_factory = MlflowScorerFactory(default_scorers())
    tracker = MlflowExperimentTracker(
        tracking_uri=config.tracking_uri,
        experiment_name=config.experiment_name,
        artifact_root=config.artifact_root,
    )
    evaluator = MlflowGenAIEvaluator(tracker, scorer_factory, config.backend)
    return QualityCheckPipeline(
        config=config,
        loader=JsonDatasetLoader(config.dataset_path),
        prompts=prompts,
        backend_factory=lambda dataset, catalog: build_backend(config.backend, dataset, catalog),
        traced_factory=TracedAssistant,
        tracker=tracker,
        evaluator=evaluator,
        comparator=RegressionComparator(GatePolicy()),
        mlflow_comparator=MlflowEvaluationComparator(),
        writers=[
            JsonReportWriter(),
            MarkdownReportWriter(),
            CsvResultsWriter(),
            PassRateChartWriter(),
        ],
        scorer_names=scorer_factory.names(),
    )
