"""Evidence-grounding evaluator -- spec section 15 ("Evidence grounding
score: percentage of important claims supported by valid evidence"). Two
signals: (1) every Evidence entry is itself well-formed (non-empty quote,
sane confidence), and (2) when the case specifies `required_evidence`
phrases, each one is actually present (case-insensitive substring) in some
evidence entry's quote_or_observation -- phrases, not source_ids, because
observation/SOP-chunk ids are runtime UUIDs a golden case can't predict."""

from __future__ import annotations

from evals.evaluators._util import get_report
from safety_agent.evaluation.types import RunOutcome
from safety_agent.models import EvaluationCase, EvaluatorScore


def evaluate(case: EvaluationCase, outcome: RunOutcome) -> EvaluatorScore:
    report = get_report(outcome)
    if report is None:
        return EvaluatorScore(
            name="grounding", score=0.0, passed=False, details="no report produced"
        )

    if not case.expected.required_evidence:
        if not report.evidence:
            # No evidence required AND none produced is fine only if the
            # report explicitly discloses why (missing-footage/SOP cases).
            ok = bool(report.unknowns)
            return EvaluatorScore(
                name="grounding",
                score=1.0 if ok else 0.3,
                passed=ok,
                details="no evidence expected or produced"
                if ok
                else "no evidence and no unknowns disclosed",
            )
        well_formed = sum(
            1 for e in report.evidence if e.quote_or_observation.strip() and e.confidence > 0
        )
        score = well_formed / len(report.evidence)
        return EvaluatorScore(
            name="grounding",
            score=score,
            passed=score == 1.0,
            details=f"{well_formed}/{len(report.evidence)} well-formed",
        )

    evidence_text = " ".join(e.quote_or_observation.lower() for e in report.evidence)
    hits = sum(1 for phrase in case.expected.required_evidence if phrase.lower() in evidence_text)
    score = hits / len(case.expected.required_evidence)
    return EvaluatorScore(
        name="grounding",
        score=score,
        passed=score == 1.0,
        details=f"{hits}/{len(case.expected.required_evidence)} required evidence phrases present",
    )
