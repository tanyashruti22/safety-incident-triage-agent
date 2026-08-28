"""Structural report quality + the programmatic (non-judge) hallucination
check: does the report state any of the case's `must_not_claim` phrases?
This is deliberately a dumb substring check -- it complements, not
replaces, the LLM-judge's semantic hallucination scoring."""

from __future__ import annotations

from evals.evaluators._util import get_report
from safety_agent.evaluation.types import RunOutcome
from safety_agent.models import EvaluationCase, EvaluatorScore


def evaluate(case: EvaluationCase, outcome: RunOutcome) -> EvaluatorScore:
    report = get_report(outcome)
    if report is None:
        return EvaluatorScore(
            name="report_quality", score=0.0, passed=False, details="no report produced"
        )

    report_text = " ".join(
        [
            report.incident_summary,
            " ".join(report.observed_sequence_of_events),
            report.deviation_from_sop or "",
            " ".join(report.potential_contributing_factors),
        ]
    ).lower()

    violations = [
        phrase for phrase in case.expected.must_not_claim if phrase.lower() in report_text
    ]
    if violations:
        return EvaluatorScore(
            name="report_quality",
            score=0.0,
            passed=False,
            details=f"report states forbidden claim(s): {violations}",
        )

    checks = [
        bool(report.incident_summary.strip()) and report.incident_summary.strip() != "Unknown",
        report.confidence >= 0.0,
        bool(report.recommended_follow_up),
        not (len(report.evidence) == 0 and report.confidence > 0.3),
    ]
    score = sum(checks) / len(checks)
    return EvaluatorScore(
        name="report_quality",
        score=score,
        passed=score == 1.0,
        details="well-formed" if score == 1.0 else "one or more structural quality checks failed",
    )
