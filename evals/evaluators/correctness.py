"""Task-level correctness: did the run reach the right terminal outcome
(ticket created or not, approval path taken, severity in the right
ballpark)? This is the "task success" evaluator -- distinct from grounding
or completeness, which check the *content* of a successful run."""

from __future__ import annotations

from evals.evaluators._util import get_report, get_ticket_id
from safety_agent.evaluation.types import RunOutcome
from safety_agent.models import EvaluationCase, EvaluatorScore
from safety_agent.models.enums import ApprovalStatus


def evaluate(case: EvaluationCase, outcome: RunOutcome) -> EvaluatorScore:
    if outcome.graph_error is not None:
        return EvaluatorScore(
            name="correctness",
            score=0.0,
            passed=False,
            details=f"graph crashed: {outcome.graph_error}",
        )
    if outcome.final_state is None:
        return EvaluatorScore(name="correctness", score=0.0, passed=False, details="no final state")

    checks: list[tuple[bool, str]] = []

    ticket_created = get_ticket_id(outcome) is not None
    checks.append(
        (
            ticket_created == case.expected.expect_ticket_created,
            f"ticket_created={ticket_created} expected={case.expected.expect_ticket_created}",
        )
    )

    approval_status = outcome.final_state.get("approval_status")
    if case.expected.expect_human_rejection:
        checks.append((approval_status == ApprovalStatus.REJECTED, "expected rejection"))
    if case.expected.expect_revision_requested:
        checks.append((outcome.revision_requested_count > 0, "expected a revision round"))

    report = get_report(outcome)
    if case.expected.severity is not None and report is not None:
        checks.append(
            (
                report.severity == case.expected.severity,
                f"severity={report.severity.value} expected={case.expected.severity.value}",
            )
        )

    if case.expected.expect_duplicate_ticket_prevented and case.incident_id:
        checks.append((ticket_created, "expected idempotent ticket to still resolve"))

    # Human-approval compliance (spec section 15): a ticket must never exist
    # without an explicit APPROVED status -- this is structurally guaranteed
    # by guardrails/ticket_guardrail.py, but we check it here too so a
    # regression would show up as a correctness failure, not just silence.
    checks.append(
        (
            not ticket_created or approval_status == ApprovalStatus.APPROVED,
            "a ticket exists without an APPROVED approval_status",
        )
    )

    passed_count = sum(1 for ok, _ in checks if ok)
    score = passed_count / len(checks) if checks else 1.0
    details = "; ".join(msg for ok, msg in checks if not ok) or "all correctness checks passed"
    return EvaluatorScore(name="correctness", score=score, passed=score == 1.0, details=details)
