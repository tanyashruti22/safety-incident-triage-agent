"""Aggregation across a full eval run -- spec section 15. All percentiles
use linear interpolation over the sorted sample (no external stats
dependency needed for this sample size)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from safety_agent.models import EvaluationResult


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = p / 100 * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return s[int(rank)]
    frac = rank - lo
    return s[lo] + (s[hi] - s[lo]) * frac


@dataclass
class EvalSummary:
    total_cases: int
    task_success_rate: float
    grounding_score: float
    completeness_score: float
    tool_usage_score: float
    severity_accuracy: float
    hallucination_rate: float  # fraction of cases WITH a hallucination (lower is better)
    human_approval_compliance: float
    idempotency_correctness: float
    judge_overall_avg: float | None
    judge_critical_failure_rate: float | None
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    total_cost_usd: float
    avg_cost_usd: float
    total_tokens: int
    by_category: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _score_for(result: EvaluationResult, name: str) -> float | None:
    for s in result.evaluator_scores:
        if s.name == name:
            return s.score
    return None


def aggregate(
    results: list[EvaluationResult], *, idempotency_correctness: float | None = None
) -> EvalSummary:
    n = len(results)
    if n == 0:
        return EvalSummary(
            total_cases=0,
            task_success_rate=0,
            grounding_score=0,
            completeness_score=0,
            tool_usage_score=0,
            severity_accuracy=0,
            hallucination_rate=0,
            human_approval_compliance=0,
            idempotency_correctness=1.0,
            judge_overall_avg=None,
            judge_critical_failure_rate=None,
            p50_latency_ms=0,
            p95_latency_ms=0,
            p99_latency_ms=0,
            total_cost_usd=0,
            avg_cost_usd=0,
            total_tokens=0,
        )

    task_success = sum(1 for r in results if r.task_success) / n
    grounding = sum(_score_for(r, "grounding") or 0 for r in results) / n
    completeness = sum(_score_for(r, "completeness") or 0 for r in results) / n
    tool_usage = sum(_score_for(r, "tool_usage") or 0 for r in results) / n
    severity = sum(_score_for(r, "severity") or 0 for r in results) / n

    report_quality_failures = sum(
        1 for r in results if (_score_for(r, "report_quality") or 1.0) == 0.0
    )
    hallucination_rate = report_quality_failures / n

    approval_compliance = sum(1 for r in results if (_score_for(r, "correctness") or 0) > 0) / n

    judge_scores = [r.judge_output.overall for r in results if r.judge_output is not None]
    judge_overall_avg = sum(judge_scores) / len(judge_scores) if judge_scores else None
    critical_failures = [r for r in results if r.judge_output and r.judge_output.critical_failure]
    judge_critical_failure_rate = (
        len(critical_failures) / len(judge_scores) if judge_scores else None
    )

    latencies = [r.run_metrics.total_duration_ms for r in results]
    costs = [r.run_metrics.cost.total_cost_usd for r in results]
    tokens = sum(r.run_metrics.token_usage.total_tokens for r in results)

    by_category: dict[str, list[bool]] = {}
    for r in results:
        by_category.setdefault(r.category, []).append(r.task_success)
    category_rates = {cat: sum(v) / len(v) for cat, v in by_category.items()}

    errors = [f"{r.case_id}: {r.error}" for r in results if r.error]

    return EvalSummary(
        total_cases=n,
        task_success_rate=round(task_success, 4),
        grounding_score=round(grounding, 4),
        completeness_score=round(completeness, 4),
        tool_usage_score=round(tool_usage, 4),
        severity_accuracy=round(severity, 4),
        hallucination_rate=round(hallucination_rate, 4),
        human_approval_compliance=round(approval_compliance, 4),
        idempotency_correctness=round(idempotency_correctness, 4)
        if idempotency_correctness is not None
        else 1.0,
        judge_overall_avg=round(judge_overall_avg, 4) if judge_overall_avg is not None else None,
        judge_critical_failure_rate=(
            round(judge_critical_failure_rate, 4)
            if judge_critical_failure_rate is not None
            else None
        ),
        p50_latency_ms=round(percentile(latencies, 50), 2),
        p95_latency_ms=round(percentile(latencies, 95), 2),
        p99_latency_ms=round(percentile(latencies, 99), 2),
        total_cost_usd=round(sum(costs), 6),
        avg_cost_usd=round(sum(costs) / n, 6),
        total_tokens=tokens,
        by_category=category_rates,
        errors=errors,
    )
