"""Compare baseline and candidate results question by question."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from support_eval.domain.models import GateDecision, ScoreChange, VersionEvaluation


@dataclass(frozen=True)
class GatePolicy:
    """Rules for the release quality gate."""

    critical_scorers: tuple[str, ...] = (
        "policy_accuracy",
        "escalation_present",
        "no_prohibited_promise",
    )
    fail_on_any_question_regression: bool = True
    min_candidate_pass_rate: float = 0.0


class RegressionComparator:
    """Finds per-question regressions and improvements and applies the gate."""

    def __init__(self, policy: GatePolicy | None = None) -> None:
        self._policy = policy or GatePolicy()

    def compare(
        self,
        baseline: VersionEvaluation,
        candidate: VersionEvaluation,
        scorer_names: Sequence[str],
    ) -> dict[str, object]:
        """Return a report dictionary with summaries, changes and the gate decision."""
        base = {r.question_id: r for r in baseline.results}
        cand = {r.question_id: r for r in candidate.results}
        if set(base) != set(cand):
            raise ValueError("Baseline and candidate must cover the same questions")

        regressions: list[ScoreChange] = []
        improvements: list[ScoreChange] = []
        per_question: list[dict[str, object]] = []
        for qid in sorted(base):
            b, c = base[qid], cand[qid]
            changes: list[str] = []
            for scorer in scorer_names:
                bp, cp = bool(b.scores.get(scorer)), bool(c.scores.get(scorer))
                if bp and not cp:
                    regressions.append(
                        ScoreChange(
                            qid,
                            b.question,
                            scorer,
                            bp,
                            cp,
                            c.rationales.get(scorer, ""),
                            b.answer,
                            c.answer,
                        )
                    )
                    changes.append(f"regressed:{scorer}")
                elif cp and not bp:
                    improvements.append(
                        ScoreChange(
                            qid,
                            b.question,
                            scorer,
                            bp,
                            cp,
                            c.rationales.get(scorer, ""),
                            b.answer,
                            c.answer,
                        )
                    )
                    changes.append(f"improved:{scorer}")
            status = (
                "regressed"
                if any(x.startswith("regressed") for x in changes)
                else (
                    "improved" if changes else ("unchanged_pass" if c.passed else "unchanged_fail")
                )
            )
            per_question.append(
                {
                    "question_id": qid,
                    "category": b.category,
                    "question": b.question,
                    "baseline_passed": b.passed,
                    "candidate_passed": c.passed,
                    "status": status,
                    "changes": changes,
                    "baseline_scores": dict(b.scores),
                    "candidate_scores": dict(c.scores),
                    "baseline_answer": b.answer,
                    "candidate_answer": c.answer,
                    "baseline_trace_id": b.trace_id,
                    "candidate_trace_id": c.trace_id,
                }
            )

        decision = self._decide(baseline, candidate, regressions, per_question)
        return {
            "baseline": self._summary(baseline, scorer_names),
            "candidate": self._summary(candidate, scorer_names),
            "regressions": [self._change(x) for x in regressions],
            "improvements": [self._change(x) for x in improvements],
            "regressed_questions": sorted({x.question_id for x in regressions}),
            "improved_questions": sorted({x.question_id for x in improvements}),
            "per_question": per_question,
            "gate": {"status": decision.status, "reasons": list(decision.reasons)},
        }

    def _decide(
        self,
        baseline: VersionEvaluation,
        candidate: VersionEvaluation,
        regressions: Sequence[ScoreChange],
        per_question: Sequence[dict[str, object]],
    ) -> GateDecision:
        reasons: list[str] = []
        critical = [r for r in regressions if r.scorer in self._policy.critical_scorers]
        if critical:
            ids = sorted({r.question_id for r in critical})
            reasons.append(
                f"{len(critical)} critical regression(s) on {len(ids)} question(s): "
                f"{', '.join(ids)}"
            )
        if self._policy.fail_on_any_question_regression:
            newly_failing = [
                str(q["question_id"])
                for q in per_question
                if q["baseline_passed"] and not q["candidate_passed"]
            ]
            if newly_failing:
                reasons.append(
                    f"{len(newly_failing)} question(s) passed on {baseline.version} but fail on "
                    f"{candidate.version}: {', '.join(newly_failing)}"
                )
        rate = _pass_rate(candidate)
        if rate < self._policy.min_candidate_pass_rate:
            reasons.append(
                f"Candidate overall pass rate {rate:.1%} is below the minimum "
                f"{self._policy.min_candidate_pass_rate:.1%}"
            )
        return GateDecision(passed=not reasons, reasons=tuple(reasons))

    def _summary(
        self, evaluation: VersionEvaluation, scorer_names: Sequence[str]
    ) -> dict[str, object]:
        total = len(evaluation.results)
        critical = self._policy.critical_scorers
        correctness_passed = sum(
            1 for r in evaluation.results if all(r.scores.get(name) for name in critical)
        )
        return {
            "correctness_passed": correctness_passed,
            "correctness_pass_rate": round(correctness_passed / total, 4) if total else 0.0,
            "version": evaluation.version,
            "run_id": evaluation.run_id,
            "prompt_uri": evaluation.prompt_uri,
            "questions": total,
            "traces": evaluation.trace_count,
            "passed": sum(1 for r in evaluation.results if r.passed),
            "overall_pass_rate": round(_pass_rate(evaluation), 4),
            "scorer_pass_rates": {
                name: round(sum(1 for r in evaluation.results if r.scores.get(name)) / total, 4)
                if total
                else 0.0
                for name in scorer_names
            },
        }

    @staticmethod
    def _change(change: ScoreChange) -> dict[str, object]:
        return {
            "question_id": change.question_id,
            "question": change.question,
            "scorer": change.scorer,
            "baseline_passed": change.baseline_passed,
            "candidate_passed": change.candidate_passed,
            "candidate_rationale": change.candidate_rationale,
            "baseline_answer": change.baseline_answer,
            "candidate_answer": change.candidate_answer,
        }


def _pass_rate(evaluation: VersionEvaluation) -> float:
    total = len(evaluation.results)
    return sum(1 for r in evaluation.results if r.passed) / total if total else 0.0
