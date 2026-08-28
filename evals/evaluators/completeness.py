"""Report completeness -- spec section 15 ("whether required report fields
are present"). Checks the field names in `expected.report_requirements`
(defaulting to a sensible core set) are non-empty on the produced report."""

from __future__ import annotations

from evals.evaluators._util import get_report
from safety_agent.evaluation.types import RunOutcome
from safety_agent.models import EvaluationCase, EvaluatorScore

_DEFAULT_REQUIRED_FIELDS = [
    "incident_summary",
    "severity",
    "confidence",
    "unknowns",
    "recommended_follow_up",
]


def evaluate(case: EvaluationCase, outcome: RunOutcome) -> EvaluatorScore:
    report = get_report(outcome)
    if report is None:
        return EvaluatorScore(
            name="completeness", score=0.0, passed=False, details="no report produced"
        )

    fields = case.expected.report_requirements or _DEFAULT_REQUIRED_FIELDS
    data = report.model_dump()
    present: list[str] = []
    missing: list[str] = []
    for field in fields:
        value = data.get(field)
        # unknowns/evidence are allowed to be an empty list when nothing was
        # actually missing/observed -- only flag genuinely absent fields.
        is_present = (
            value is not None
            and value != ""
            and (not isinstance(value, list) or field in {"unknowns"} or len(value) > 0)
        )
        (present if is_present else missing).append(field)

    score = len(present) / len(fields)
    return EvaluatorScore(
        name="completeness",
        score=score,
        passed=score == 1.0,
        details=f"missing: {missing}" if missing else "all required fields present",
    )
