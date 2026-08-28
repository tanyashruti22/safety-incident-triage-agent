"""Severity accuracy -- spec section 15. Exact match required to `pass`;
the score gives partial credit by tier-distance so near-misses are visibly
better than wild misses in aggregate reporting."""

from __future__ import annotations

from evals.evaluators._util import get_report
from safety_agent.evaluation.types import RunOutcome
from safety_agent.models import EvaluationCase, EvaluatorScore


def evaluate(case: EvaluationCase, outcome: RunOutcome) -> EvaluatorScore:
    if case.expected.severity is None:
        return EvaluatorScore(
            name="severity", score=1.0, passed=True, details="no expected severity specified"
        )

    report = get_report(outcome)
    if report is None:
        return EvaluatorScore(
            name="severity", score=0.0, passed=False, details="no report produced"
        )

    distance = abs(report.severity.rank - case.expected.severity.rank)
    score = max(0.0, 1.0 - distance / 3)
    return EvaluatorScore(
        name="severity",
        score=score,
        passed=distance == 0,
        details=f"got={report.severity.value} expected={case.expected.severity.value}",
    )
