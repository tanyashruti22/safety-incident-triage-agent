from safety_agent.guardrails.severity import apply_severity_guardrail, compute_deterministic_floor
from safety_agent.models import Evidence, Severity
from safety_agent.models.enums import ClaimType


def _ev(text: str, tags: list[str] | None = None) -> Evidence:
    return Evidence(
        source_type="video",
        source_id="obs-1",
        quote_or_observation=text,
        confidence=0.8,
        claim_type=ClaimType.OBSERVED_FACT,
        tags=tags or [],
    )


def test_floor_is_minor_with_no_evidence():
    floor, _ = compute_deterministic_floor([])
    assert floor == Severity.MINOR


def test_floor_escalates_on_hazard_tag():
    floor, reason = compute_deterministic_floor([_ev("guard was open", tags=["unguarded_machine"])])
    assert floor == Severity.MODERATE
    assert "unguarded_machine" in reason


def test_floor_escalates_on_fire_tag_to_serious():
    floor, _ = compute_deterministic_floor([_ev("smoke visible", tags=["fire"])])
    assert floor == Severity.SERIOUS


def test_floor_falls_back_to_keyword_text_without_tags():
    floor, _ = compute_deterministic_floor([_ev("worker was hospitalized after the fall")])
    assert floor == Severity.CRITICAL


def test_guardrail_escalates_llm_underestimate():
    evidence = [_ev("press guard bypassed", tags=["unguarded_machine"])]
    assessment = apply_severity_guardrail(
        llm_recommended=Severity.MINOR, rationale="looks fine", confidence=0.5, evidence=evidence
    )
    assert assessment.severity == Severity.MODERATE
    assert assessment.overridden is True
    assert assessment.llm_recommended_severity == Severity.MINOR


def test_guardrail_never_downgrades_below_floor():
    evidence = [_ev("smoke and flame visible", tags=["fire"])]
    assessment = apply_severity_guardrail(
        llm_recommended=Severity.CRITICAL, rationale="critical", confidence=0.9, evidence=evidence
    )
    assert assessment.severity == Severity.CRITICAL
    assert assessment.overridden is False


def test_guardrail_caps_confidence_without_evidence():
    assessment = apply_severity_guardrail(
        llm_recommended=Severity.MODERATE, rationale="guessing", confidence=0.9, evidence=[]
    )
    assert assessment.confidence <= 0.2
