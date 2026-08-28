from safety_agent.guardrails.report_validation import validate_report
from safety_agent.models import Evidence, IncidentReport, Severity
from safety_agent.models.enums import ClaimType
from safety_agent.utils.time import utcnow


def _report(**overrides) -> IncidentReport:
    defaults = dict(
        incident_id="INC-1",
        date_time=utcnow(),
        location="Line 4",
        camera_id="CAM-1",
        incident_summary="A forklift passed close to a pedestrian.",
        observed_sequence_of_events=["A forklift passed close to a pedestrian."],
        relevant_sop="SOP-104",
        sop_requirements=["keep 3m separation"],
        deviation_from_sop="Forklift violated separation distance per SOP-104.",
        potential_contributing_factors=[],
        severity=Severity.MODERATE,
        evidence=[
            Evidence(
                source_type="video",
                source_id="obs-1",
                quote_or_observation="forklift close call",
                confidence=0.8,
                claim_type=ClaimType.OBSERVED_FACT,
            ),
            Evidence(
                source_type="sop",
                source_id="sop-1",
                quote_or_observation="keep 3m separation",
                confidence=0.6,
                claim_type=ClaimType.SOP_FACT,
            ),
        ],
        confidence=0.7,
        unknowns=[],
        recommended_follow_up=["retrain operator"],
        prompt_version="v1",
    )
    defaults.update(overrides)
    return IncidentReport(**defaults)


def test_well_grounded_report_passes():
    results = validate_report(_report(), video_available=True, sop_available=True)
    assert results.passed


def test_events_without_video_evidence_fails():
    report = _report(evidence=[])
    results = validate_report(report, video_available=True, sop_available=True)
    assert not results.passed
    assert any(r.check_name == "events_are_grounded" for r in results.blocking_failures)


def test_missing_video_must_be_disclosed():
    report = _report(observed_sequence_of_events=[], evidence=[], unknowns=[])
    results = validate_report(report, video_available=False, sop_available=True)
    names = [r.check_name for r in results.blocking_failures]
    assert "missing_video_disclosed" in names


def test_missing_video_disclosed_when_stated_in_unknowns():
    report = _report(
        observed_sequence_of_events=[],
        evidence=[],
        confidence=0.1,
        unknowns=["No video observations were available for this incident."],
    )
    results = validate_report(report, video_available=False, sop_available=True)
    assert all(r.check_name != "missing_video_disclosed" for r in results.blocking_failures)


def test_deviation_without_sop_evidence_fails():
    report = _report(
        evidence=[
            Evidence(
                source_type="video",
                source_id="o1",
                quote_or_observation="x",
                confidence=0.8,
                claim_type=ClaimType.OBSERVED_FACT,
            )
        ]
    )
    results = validate_report(report, video_available=True, sop_available=True)
    assert any(r.check_name == "deviation_is_grounded" for r in results.blocking_failures)


def test_overconfident_report_without_evidence_fails():
    report = _report(
        evidence=[],
        observed_sequence_of_events=[],
        deviation_from_sop=None,
        confidence=0.9,
        unknowns=[
            "No video observations were available for this incident.",
            "No matching SOP could be retrieved for this incident.",
        ],
    )
    results = validate_report(report, video_available=False, sop_available=False)
    assert any(r.check_name == "confidence_matches_evidence" for r in results.blocking_failures)
