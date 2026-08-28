"""create_ticket wiring: fires the notifier for severe-enough tickets, skips
it for minor ones, and never lets a notifier failure break ticket creation."""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.nodes.create_ticket import create_ticket
from safety_agent.agent.state import new_state
from safety_agent.config import get_settings
from safety_agent.db.base import Base
from safety_agent.db.models import IncidentRecord
from safety_agent.llm.mock import MockLLMProvider
from safety_agent.models import IncidentReport, ValidationResult, ValidationResults
from safety_agent.models.enums import ApprovalStatus, Severity
from safety_agent.utils.time import utcnow


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


class _RecordingNotifier:
    def __init__(self) -> None:
        self.calls = []

    async def notify_ticket_created(self, *, report, ticket) -> None:
        self.calls.append((report, ticket))


class _FailingNotifier:
    async def notify_ticket_created(self, *, report, ticket) -> None:
        raise RuntimeError("webhook is down")


def _report(severity: Severity) -> IncidentReport:
    return IncidentReport(
        incident_id="INC-1",
        date_time=utcnow(),
        location="Line 4",
        camera_id="CAM-L4-A",
        incident_summary="summary",
        observed_sequence_of_events=[],
        relevant_sop=None,
        sop_requirements=[],
        deviation_from_sop=None,
        potential_contributing_factors=[],
        severity=severity,
        evidence=[],
        confidence=0.5,
        unknowns=[],
        recommended_follow_up=[],
        prompt_version="v1",
    )


def _approved_state(severity: Severity):
    state = new_state(incident_id="INC-1", request="x" * 20, trace_id="t", run_id="r")
    state["incident_report"] = _report(severity)
    state["approval_status"] = ApprovalStatus.APPROVED
    state["validation_results"] = ValidationResults(
        results=[ValidationResult(check_name="ok", passed=True, message="")]
    )
    return state


async def test_notifier_fires_for_severe_ticket(session_factory):
    async with session_factory() as session:
        session.add(IncidentRecord(incident_id="INC-1", raw_request="x"))
        await session.commit()

    notifier = _RecordingNotifier()
    settings = get_settings().model_copy(update={"slack_notify_min_severity": "serious"})
    deps = AgentDependencies(
        llm=MockLLMProvider(),
        video_tool=None,  # type: ignore[arg-type]
        sop_tool=None,  # type: ignore[arg-type]
        session_factory=session_factory,
        settings=settings,
        notifier=notifier,
    )

    result = await create_ticket(_approved_state(Severity.CRITICAL), deps)

    assert result["ticket"] is not None
    assert len(notifier.calls) == 1


async def test_notifier_skips_minor_ticket(session_factory):
    async with session_factory() as session:
        session.add(IncidentRecord(incident_id="INC-1", raw_request="x"))
        await session.commit()

    notifier = _RecordingNotifier()
    settings = get_settings().model_copy(update={"slack_notify_min_severity": "serious"})
    deps = AgentDependencies(
        llm=MockLLMProvider(),
        video_tool=None,  # type: ignore[arg-type]
        sop_tool=None,  # type: ignore[arg-type]
        session_factory=session_factory,
        settings=settings,
        notifier=notifier,
    )

    result = await create_ticket(_approved_state(Severity.MINOR), deps)

    assert result["ticket"] is not None
    assert notifier.calls == []


async def test_notifier_failure_does_not_break_ticket_creation(session_factory):
    async with session_factory() as session:
        session.add(IncidentRecord(incident_id="INC-1", raw_request="x"))
        await session.commit()

    settings = get_settings().model_copy(update={"slack_notify_min_severity": "serious"})
    deps = AgentDependencies(
        llm=MockLLMProvider(),
        video_tool=None,  # type: ignore[arg-type]
        sop_tool=None,  # type: ignore[arg-type]
        session_factory=session_factory,
        settings=settings,
        notifier=_FailingNotifier(),
    )

    result = await create_ticket(_approved_state(Severity.CRITICAL), deps)

    assert result["ticket"] is not None  # the failed webhook did not roll back the ticket
