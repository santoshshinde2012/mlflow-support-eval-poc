"""Three-version prompt lifecycle (v1 -> v2 regressed -> v3 fixed), budget & trace validation.

Follows SOLID principles:
- Single Responsibility: BudgetTracker, TraceSpanValidator, and PromptLifecycleExperiment
  each own one cohesive concern.
- Open/Closed & Liskov: LifecycleResponseGenerator extends the assistant pipeline without
  modifying v1/v2 core behavior.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import mlflow

from support_eval.assistant.backends import (
    CITATION_PREFIX,
    CLOSING,
    GREETING,
    SupportAssistant,
)
from support_eval.assistant.knowledge_base import KeywordPolicyRetriever
from support_eval.assistant.prompts import (
    BASELINE_VERSION,
    CANDIDATE_VERSION,
    PROMPT_TEMPLATES,
    StaticPromptCatalog,
)
from support_eval.config import RunConfig
from support_eval.data.loader import JsonDatasetLoader
from support_eval.domain.models import HelpArticle
from support_eval.evaluation.mlflow_scorers import MlflowScorerFactory
from support_eval.evaluation.runner import MlflowGenAIEvaluator
from support_eval.evaluation.scorers import default_scorers
from support_eval.reporting.comparator import GatePolicy, RegressionComparator
from support_eval.tracking.mlflow_tracker import MlflowExperimentTracker
from support_eval.tracking.traced_assistant import TracedAssistant

FIXED_VERSION = "v3"

V3_PROMPT_TEMPLATE = (
    "You are a concise, policy-strict customer support assistant for an online shop.\n"
    "Answer the customer's question using only the help article below.\n"
    "Be direct (no greeting or closing filler), preserve every policy number and "
    "escalation step verbatim, never make unauthorized promises, and end with "
    "'Reference: {{article_id}}.'\n\n"
    "Help article ({{article_id}}): {{article}}\n\n"
    "Customer question: {{question}}\n"
    "Answer:"
)


@dataclass(frozen=True)
class BudgetGatePolicy:
    """Latency and output-token budget thresholds for local pre-merge release gating."""

    max_p95_latency_ms: float = 2000.0
    max_mean_output_tokens: float = 85.0
    max_single_output_tokens: int = 120


@dataclass(frozen=True)
class BudgetMetrics:
    """Measured wall-clock latency and token-budget stats for one prompt version."""

    prompt_version: str
    question_count: int
    p50_latency_ms: float
    p95_latency_ms: float
    mean_latency_ms: float
    mean_output_tokens: float
    max_output_tokens: int
    total_output_tokens: int
    budget_passed: bool
    budget_violations: list[str]


@dataclass(frozen=True)
class TraceValidationSummary:
    """Result of inspecting real MLflow 3 trace spans and child tool arguments."""

    total_traces_checked: int
    valid_agent_root_spans: int
    valid_retriever_spans: int
    valid_llm_spans: int
    missing_or_invalid_args: int
    all_traces_valid: bool


@dataclass(frozen=True)
class VersionGateOutcome:
    """Combined quality + budget gate outcome comparing a candidate against v1 baseline."""

    baseline_version: str
    candidate_version: str
    quality_gate_status: str
    budget_gate_passed: bool
    combined_exit_code: int
    regression_count: int
    improvement_count: int
    regressed_questions: list[str]
    scorer_pass_rates: dict[str, float]


@dataclass(frozen=True)
class LifecycleExperimentReport:
    """Complete 3-version MLflow 3 lifecycle experiment report."""

    versions_evaluated: list[str]
    v1_to_v2: VersionGateOutcome
    v1_to_v3: VersionGateOutcome
    budgets: dict[str, BudgetMetrics]
    trace_validation: TraceValidationSummary

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


class LifecycleResponseGenerator:
    """Response generator supporting v1 (baseline), v2 (regressed), and v3 (fixed)."""

    def generate(
        self,
        question: str,
        article: HelpArticle,
        prompt_template: str,
        prompt_version: str,
    ) -> str:
        del question, prompt_template
        if prompt_version == BASELINE_VERSION:
            body = article.answers[BASELINE_VERSION]
            return f"{GREETING} {body} {CLOSING}"
        if prompt_version == CANDIDATE_VERSION:
            body = article.answers[CANDIDATE_VERSION]
            return f"{body} {CITATION_PREFIX} {article.article_id}."
        if prompt_version == FIXED_VERSION:
            # v3 preserves v1 policy & escalation fidelity, removes filler, and adds citation
            body = article.answers[BASELINE_VERSION]
            return f"{body} {CITATION_PREFIX} {article.article_id}."
        raise ValueError(f"Unsupported prompt version: {prompt_version}")


def _estimate_tokens(text: str) -> int:
    """Deterministic word-to-token estimate (~1.3 tokens/word) for offline budget gating."""
    words = len(text.split())
    return max(1, int(math.ceil(words * 1.3)))


class BudgetMeasuringPredictWrapper:
    """Wraps a TracedAssistant to record real per-question latency and output token counts."""

    def __init__(self, traced: TracedAssistant) -> None:
        self._traced = traced
        self.latencies_ms: list[float] = []
        self.output_tokens: list[int] = []

    def __call__(self, question: str) -> dict[str, str]:
        t0 = perf_counter()
        result = self._traced(question)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        self.latencies_ms.append(elapsed_ms)
        self.output_tokens.append(_estimate_tokens(str(result.get("answer", ""))))
        return result

    def summarize(self, version: str, policy: BudgetGatePolicy) -> BudgetMetrics:
        sorted_lat = sorted(self.latencies_ms)
        p50 = round(statistics.median(sorted_lat), 3) if sorted_lat else 0.0
        p95_idx = max(0, int(math.ceil(0.95 * len(sorted_lat))) - 1) if sorted_lat else 0
        p95 = round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0
        mean_lat = round(statistics.mean(sorted_lat), 3) if sorted_lat else 0.0
        mean_tok = round(statistics.mean(self.output_tokens), 2) if self.output_tokens else 0.0
        max_tok = max(self.output_tokens) if self.output_tokens else 0
        tot_tok = sum(self.output_tokens)

        violations: list[str] = []
        if p95 > policy.max_p95_latency_ms:
            violations.append(f"p95_latency_ms={p95} > {policy.max_p95_latency_ms}")
        if mean_tok > policy.max_mean_output_tokens:
            violations.append(f"mean_output_tokens={mean_tok} > {policy.max_mean_output_tokens}")
        if max_tok > policy.max_single_output_tokens:
            violations.append(f"max_output_tokens={max_tok} > {policy.max_single_output_tokens}")

        return BudgetMetrics(
            prompt_version=version,
            question_count=len(self.latencies_ms),
            p50_latency_ms=p50,
            p95_latency_ms=p95,
            mean_latency_ms=mean_lat,
            mean_output_tokens=mean_tok,
            max_output_tokens=max_tok,
            total_output_tokens=tot_tok,
            budget_passed=(len(violations) == 0),
            budget_violations=violations,
        )


class TraceSpanValidator:
    """Validates real MLflow 3 trace spans and child tool arguments in the tracking store."""

    def validate(
        self, experiment_id: str, run_ids: Mapping[str, str], questions_per_run: int
    ) -> TraceValidationSummary:
        """Check exactly one batch per version, excluding previous evaluations."""
        mlflow.flush_trace_async_logging()
        traces = []
        complete = questions_per_run > 0 and len(set(run_ids.values())) == len(run_ids) == 3
        for version, run_id in run_ids.items():
            batch = mlflow.search_traces(
                locations=[experiment_id],
                run_id=run_id,
                max_results=questions_per_run + 1,
                return_type="list",
            )
            complete = complete and len(batch) == questions_per_run
            traces.extend((version, trace) for trace in batch)
        valid_roots = 0
        valid_retrievers = 0
        valid_llms = 0
        invalid_args = 0

        for expected_version, trace in traces:
            spans = getattr(trace.data, "spans", []) or []
            root_version: str | None = None
            has_root = False
            has_ret = False
            has_llm = False

            for span in spans:
                name = getattr(span, "name", "")
                attrs = getattr(span, "attributes", {}) or {}
                inputs = getattr(span, "inputs", None)
                outputs = getattr(span, "outputs", None)

                if name == "support_assistant":
                    pv = attrs.get("prompt_version")
                    if pv == expected_version:
                        has_root = True
                        root_version = str(pv)
                    else:
                        invalid_args += 1
                elif name == "policy_lookup":
                    has_q = isinstance(inputs, Mapping) and bool(
                        str(inputs.get("question", "")).strip()
                    )
                    if has_q and outputs is not None:
                        has_ret = True
                    else:
                        invalid_args += 1
                elif name == "generate_response":
                    if inputs is not None and bool(str(outputs or "").strip()):
                        has_llm = True
                    else:
                        invalid_args += 1

            if has_root and root_version is not None:
                valid_roots += 1
            if has_ret:
                valid_retrievers += 1
            if has_llm:
                valid_llms += 1

        total = len(traces)
        all_ok = (
            complete
            and valid_roots == total
            and valid_retrievers == total
            and valid_llms == total
            and invalid_args == 0
        )
        return TraceValidationSummary(
            total_traces_checked=total,
            valid_agent_root_spans=valid_roots,
            valid_retriever_spans=valid_retrievers,
            valid_llm_spans=valid_llms,
            missing_or_invalid_args=invalid_args,
            all_traces_valid=all_ok,
        )


class PromptLifecycleExperiment:
    """Runs v1 -> v2 (blocked) -> v3 (approved) end to end with MLflow 3 + budget + trace checks."""

    def __init__(
        self,
        work_dir: Path,
        output_dir: Path,
        budget_policy: BudgetGatePolicy | None = None,
        gate_policy: GatePolicy | None = None,
    ) -> None:
        self._work_dir = work_dir
        self._output_dir = output_dir
        self._budget_policy = budget_policy or BudgetGatePolicy()
        self._gate_policy = gate_policy or GatePolicy()

    def run(self, json_out: Path | None = None) -> LifecycleExperimentReport:
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        config = RunConfig(
            work_dir=self._work_dir,
            output_dir=self._output_dir,
            experiment_name="support-assistant-lifecycle-v1-v2-v3",
        )
        dataset = JsonDatasetLoader().load()
        articles, questions = dataset.articles, dataset.questions
        templates = dict(PROMPT_TEMPLATES)
        templates[FIXED_VERSION] = V3_PROMPT_TEMPLATE
        prompts = StaticPromptCatalog(templates)

        tracker = MlflowExperimentTracker(
            tracking_uri=config.tracking_uri,
            artifact_root=config.artifact_root,
            experiment_name=config.experiment_name,
        )
        experiment_id = tracker.setup()

        scorers = default_scorers()
        scorer_names = tuple(s.name for s in scorers)
        evaluator = MlflowGenAIEvaluator(
            tracker=tracker,
            scorer_factory=MlflowScorerFactory(scorers),
            backend_name="lifecycle-rule-based",
        )
        assistant = SupportAssistant(
            retriever=KeywordPolicyRetriever(articles),
            generator=LifecycleResponseGenerator(),
            prompts=prompts,
            name="lifecycle-rule-based",
        )

        evaluations: dict[str, Any] = {}
        budgets: dict[str, BudgetMetrics] = {}

        prompt_uris = tracker.register_prompts(templates)
        for version in (BASELINE_VERSION, CANDIDATE_VERSION, FIXED_VERSION):
            prompt_uri = prompt_uris[version]
            traced = TracedAssistant(assistant, version)
            measured = BudgetMeasuringPredictWrapper(traced)
            ev = evaluator.evaluate(version, measured, questions, prompt_uri)
            evaluations[version] = ev
            bm = measured.summarize(version, self._budget_policy)
            budgets[version] = bm
            # Log latency & token budget metrics to the actual MLflow run
            with mlflow.start_run(run_id=ev.run_id):
                mlflow.log_metrics(
                    {
                        "latency_p50_ms": bm.p50_latency_ms,
                        "latency_p95_ms": bm.p95_latency_ms,
                        "mean_output_tokens": bm.mean_output_tokens,
                        "max_output_tokens": float(bm.max_output_tokens),
                    }
                )

        comparator = RegressionComparator(self._gate_policy)
        v1_v2_raw = comparator.compare(evaluations["v1"], evaluations["v2"], scorer_names)
        v1_v3_raw = comparator.compare(evaluations["v1"], evaluations["v3"], scorer_names)

        v1_to_v2 = self._to_outcome(
            "v1", "v2", v1_v2_raw, evaluations["v2"], budgets["v2"], scorer_names
        )
        v1_to_v3 = self._to_outcome(
            "v1", "v3", v1_v3_raw, evaluations["v3"], budgets["v3"], scorer_names
        )

        trace_summary = TraceSpanValidator().validate(
            experiment_id=experiment_id,
            run_ids={v: ev.run_id for v, ev in evaluations.items()},
            questions_per_run=len(questions),
        )

        report = LifecycleExperimentReport(
            versions_evaluated=[BASELINE_VERSION, CANDIDATE_VERSION, FIXED_VERSION],
            v1_to_v2=v1_to_v2,
            v1_to_v3=v1_to_v3,
            budgets=budgets,
            trace_validation=trace_summary,
        )
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(report.to_json(), encoding="utf-8")
        return report

    @staticmethod
    def _to_outcome(
        baseline: str,
        candidate: str,
        comp_report: dict[str, Any],
        cand_eval: Any,
        budget: BudgetMetrics,
        scorer_names: Sequence[str],
    ) -> VersionGateOutcome:
        gate_status = str(comp_report["gate"]["status"])
        regressions = comp_report.get("regressions", [])
        improvements = comp_report.get("improvements", [])
        regressed_qids = sorted({str(r["question_id"]) for r in regressions})
        total_q = max(1, len(cand_eval.results))
        pass_rates = {
            name: round(sum(1 for r in cand_eval.results if bool(r.scores.get(name))) / total_q, 4)
            for name in scorer_names
        }
        combined_ok = (gate_status == "PASS") and budget.budget_passed
        return VersionGateOutcome(
            baseline_version=baseline,
            candidate_version=candidate,
            quality_gate_status=gate_status,
            budget_gate_passed=budget.budget_passed,
            combined_exit_code=0 if combined_ok else 1,
            regression_count=len(regressions),
            improvement_count=len(improvements),
            regressed_questions=regressed_qids,
            scorer_pass_rates=pass_rates,
        )
