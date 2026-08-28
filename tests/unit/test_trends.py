"""compute_line_trends -- groups recent incidents by line, keeps only the
latest severity per incident (not per report revision), and flags lines
crossing the alert threshold."""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from safety_agent.analytics.trends import compute_line_trends
from safety_agent.db.base import Base
from safety_agent.db.models import IncidentRecord, ReportRecord
from safety_agent.utils.time import utcnow


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def _seed_incident(
    session, *, incident_id: str, line: str, severity: str, days_ago: int, revisions: int = 1
):
    created = utcnow() - timedelta(days=days_ago)
    session.add(
        IncidentRecord(incident_id=incident_id, raw_request="x", line=line, created_at=created)
    )
    for i in range(revisions):
        session.add(
            ReportRecord(
                report_id=f"{incident_id}-r{i}",
                incident_id=incident_id,
                run_id="r",
                revision=i,
                report_json={"severity": severity if i == revisions - 1 else "critical"},
                created_at=created + timedelta(minutes=i),
            )
        )
    await session.commit()


async def test_groups_by_line_and_counts(session_factory):
    async with session_factory() as session:
        await _seed_incident(
            session, incident_id="INC-1", line="Line 4", severity="moderate", days_ago=1
        )
        await _seed_incident(
            session, incident_id="INC-2", line="Line 4", severity="serious", days_ago=2
        )
        await _seed_incident(
            session, incident_id="INC-3", line="Line 1", severity="minor", days_ago=1
        )

        summary = await compute_line_trends(session, window_days=30, min_count_for_alert=3)

    assert summary.total_incidents == 3
    line4 = next(t for t in summary.lines if t.line == "Line 4")
    assert line4.incident_count == 2
    assert line4.severity_counts == {"moderate": 1, "serious": 1}
    assert line4.elevated is False  # below the threshold of 3


async def test_elevated_flag_trips_at_threshold(session_factory):
    async with session_factory() as session:
        for i in range(3):
            await _seed_incident(
                session, incident_id=f"INC-{i}", line="Line 3", severity="moderate", days_ago=1
            )
        summary = await compute_line_trends(session, window_days=30, min_count_for_alert=3)

    line3 = next(t for t in summary.lines if t.line == "Line 3")
    assert line3.elevated is True


async def test_excludes_incidents_outside_window(session_factory):
    async with session_factory() as session:
        await _seed_incident(
            session, incident_id="INC-old", line="Line 2", severity="minor", days_ago=90
        )
        summary = await compute_line_trends(session, window_days=30, min_count_for_alert=3)

    assert summary.total_incidents == 0


async def test_revision_only_counted_once_under_latest_severity(session_factory):
    async with session_factory() as session:
        await _seed_incident(
            session, incident_id="INC-rev", line="Line 5", severity="minor", days_ago=1, revisions=3
        )
        summary = await compute_line_trends(session, window_days=30, min_count_for_alert=3)

    line5 = next(t for t in summary.lines if t.line == "Line 5")
    assert line5.incident_count == 1
    assert line5.severity_counts == {"minor": 1}


async def test_unspecified_line_bucket(session_factory):
    async with session_factory() as session:
        session.add(
            IncidentRecord(incident_id="INC-nol", raw_request="x", line=None, created_at=utcnow())
        )
        await session.commit()
        summary = await compute_line_trends(session, window_days=30)

    assert summary.lines[0].line == "(unspecified)"
