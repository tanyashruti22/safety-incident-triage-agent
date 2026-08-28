"""Deterministic severity guardrail -- spec section 12 ("The LLM should
recommend severity, but deterministic validation rules should check the
recommendation"). Applied to EVERY provider's output, mock or real: the LLM
proposes a severity, this module independently computes a keyword-signal
floor from the grounded evidence, and the final severity is never allowed to
sit below that floor. This is what stops an "incorrect severity temptation"
prompt-injection or a model that underplays a hazard from silently shipping
a too-low severity in the report.
"""

from __future__ import annotations

from safety_agent.models import Evidence, Severity, SeverityAssessment

CRITICAL_SIGNALS = ["hospitalized", "fatality", "amputation", "unconscious", "explosion"]
SERIOUS_SIGNALS = [
    "injury",
    "burn",
    "laceration",
    "fall from height",
    "struck by",
    "entrapment",
    "fire",
]
MODERATE_SIGNALS = [
    "near miss",
    "unguarded",
    "ppe violation",
    "spill",
    "improper lockout",
    "no hard hat",
    "without a spotter",
    "forklift",
]

# Hazard tags are the primary, structured signal -- both the mock video
# analyzer and the real Gemini vision analyzer are instructed (see
# prompts/observation_extractor_v1.txt) to emit exactly these tags, so
# checking tags first is more reliable than keyword-matching free text.
CRITICAL_TAGS = {"fatality", "amputation"}
SERIOUS_TAGS = {"fire"}
MODERATE_TAGS = {
    "ppe_violation",
    "unguarded_machine",
    "wet_floor",
    "improper_lockout",
    "forklift_proximity",
}


def compute_deterministic_floor(evidence: list[Evidence]) -> tuple[Severity, str]:
    all_tags = {t for e in evidence for t in e.tags}
    if all_tags & CRITICAL_TAGS:
        return Severity.CRITICAL, f"evidence tagged {sorted(all_tags & CRITICAL_TAGS)}"
    if all_tags & SERIOUS_TAGS:
        return Severity.SERIOUS, f"evidence tagged {sorted(all_tags & SERIOUS_TAGS)}"
    if all_tags & MODERATE_TAGS:
        return Severity.MODERATE, f"evidence tagged {sorted(all_tags & MODERATE_TAGS)}"

    text = " ".join(e.quote_or_observation.lower() for e in evidence)
    if any(sig in text for sig in CRITICAL_SIGNALS):
        return Severity.CRITICAL, "evidence text contains a critical-injury/fire signal"
    if any(sig in text for sig in SERIOUS_SIGNALS):
        return Severity.SERIOUS, "evidence text contains a serious-injury/fire signal"
    if any(sig in text for sig in MODERATE_SIGNALS):
        return Severity.MODERATE, "evidence text contains a hazard/near-miss signal"
    return Severity.MINOR, "no elevated-severity signal found in evidence"


def apply_severity_guardrail(
    *,
    llm_recommended: Severity,
    rationale: str,
    confidence: float,
    evidence: list[Evidence],
) -> SeverityAssessment:
    floor, floor_reason = compute_deterministic_floor(evidence)
    final = max(llm_recommended, floor, key=lambda s: s.rank)
    overridden = final != llm_recommended

    return SeverityAssessment(
        llm_recommended_severity=llm_recommended,
        severity=final,
        overridden=overridden,
        override_reason=(
            f"Escalated from model-recommended '{llm_recommended.value}' to '{final.value}' "
            f"because {floor_reason}."
            if overridden
            else None
        ),
        rationale=rationale,
        confidence=confidence if evidence else min(confidence, 0.2),
        evidence_refs=evidence,
    )
