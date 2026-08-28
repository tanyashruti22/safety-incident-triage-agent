from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from safety_agent.models import Evidence, IncidentReport, Severity, TimeWindow
from safety_agent.utils.time import utcnow


def test_time_window_rejects_inverted_range():
    start = datetime(2026, 1, 1, 10, 0)
    with pytest.raises(ValidationError):
        TimeWindow(start=start, end=start - timedelta(minutes=1))


def test_time_window_duration():
    start = datetime(2026, 1, 1, 10, 0)
    tw = TimeWindow(start=start, end=start + timedelta(minutes=5))
    assert tw.duration_seconds == 300


def test_evidence_confidence_bounds():
    with pytest.raises(ValidationError):
        Evidence(source_type="video", source_id="x", quote_or_observation="y", confidence=1.5)


def test_incident_report_rejects_blank_summary():
    with pytest.raises(ValidationError):
        IncidentReport(
            incident_id="INC-1",
            date_time=utcnow(),
            location="Line 1",
            camera_id=None,
            incident_summary="   ",
            observed_sequence_of_events=[],
            relevant_sop=None,
            sop_requirements=[],
            deviation_from_sop=None,
            potential_contributing_factors=[],
            severity=Severity.MINOR,
            evidence=[],
            confidence=0.1,
            unknowns=[],
            recommended_follow_up=[],
            prompt_version="v1",
        )


def test_severity_rank_orders_low_to_high():
    assert (
        Severity.MINOR.rank
        < Severity.MODERATE.rank
        < Severity.SERIOUS.rank
        < Severity.CRITICAL.rank
    )
