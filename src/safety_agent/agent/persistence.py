"""Shared incident/run upsert logic -- used by `finalize` (graph completion)
and by the API/CLI right after a run pauses for approval, so a pending
incident is visible (e.g. to the web approval dashboard, `GET /v1/incidents`)
before the graph ever reaches `finalize`. Factored out once so the "insert
if new, else update" logic isn't duplicated at each call site (spec section
31: no duplicated business logic).
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from safety_agent.agent.state import IncidentState
from safety_agent.db.models import IncidentRecord, ReportRecord, RunRecord
from safety_agent.models import CostMetrics, TimingMetrics, TokenUsage
from safety_agent.utils.time import utcnow


async def upsert_incident(session: AsyncSession, state: IncidentState) -> None:
    metadata = state.get("incident_metadata")
    existing = await session.execute(
        select(IncidentRecord).where(IncidentRecord.incident_id == state["incident_id"])
    )
    if existing.scalar_one_or_none() is not None:
        return
    session.add(
        IncidentRecord(
            incident_id=state["incident_id"],
            raw_request=state["request"],
            location=metadata.location if metadata else None,
            line=metadata.line if metadata else None,
            metadata_json=metadata.model_dump(mode="json") if metadata else {},
        )
    )


async def upsert_run(
    session: AsyncSession,
    state: IncidentState,
    *,
    status: str,
    agent_version: str = "v2",
    ended_at: datetime | None = None,
    timing: TimingMetrics | None = None,
) -> None:
    existing = await session.execute(select(RunRecord).where(RunRecord.run_id == state["run_id"]))
    record = existing.scalar_one_or_none()

    # `timing` is accepted as an override because the caller (finalize) has
    # already computed "timing including this node's own duration" locally
    # -- state["timing"] itself is only updated once the node's return dict
    # is applied by the graph, which happens after this call.
    resolved_timing: TimingMetrics = timing or state.get("timing") or TimingMetrics()
    token_usage: TokenUsage = state.get("token_usage") or TokenUsage()
    cost: CostMetrics = state.get("cost") or CostMetrics()

    if record is None:
        session.add(
            RunRecord(
                run_id=state["run_id"],
                incident_id=state["incident_id"],
                trace_id=state["trace_id"],
                status=status,
                agent_version=agent_version,
                token_usage_json=token_usage.model_dump(mode="json"),
                cost_json=cost.model_dump(mode="json"),
                timing_json=resolved_timing.model_dump(mode="json"),
                prompt_versions_json=state.get("prompt_versions", {}),
                ended_at=ended_at,
            )
        )
    else:
        record.status = status
        record.token_usage_json = token_usage.model_dump(mode="json")
        record.cost_json = cost.model_dump(mode="json")
        record.timing_json = resolved_timing.model_dump(mode="json")
        record.prompt_versions_json = state.get("prompt_versions", {})
        if ended_at is not None:
            record.ended_at = ended_at


async def snapshot_report(session: AsyncSession, state: IncidentState) -> None:
    """Idempotent: the same report_id can legitimately be snapshotted twice
    (once by mark_incident_pending at the approval pause, again by finalize
    on resume) -- update in place rather than insert-and-collide."""
    report = state.get("incident_report")
    if report is None:
        return
    existing = await session.execute(
        select(ReportRecord).where(ReportRecord.report_id == report.report_id)
    )
    record = existing.scalar_one_or_none()
    if record is None:
        session.add(
            ReportRecord(
                report_id=report.report_id,
                incident_id=state["incident_id"],
                run_id=state["run_id"],
                revision=report.revision,
                report_json=report.model_dump(mode="json"),
            )
        )
    else:
        record.report_json = report.model_dump(mode="json")
        record.revision = report.revision


async def mark_incident_pending(
    session_factory: async_sessionmaker[AsyncSession], state: IncidentState
) -> None:
    """Called right after a graph run pauses at human_approval -- makes the
    incident/run/draft-report visible to readers (dashboard, `GET
    /v1/incidents`) even though `finalize` hasn't run yet."""
    async with session_factory() as session:
        await upsert_incident(session, state)
        await upsert_run(session, state, status="awaiting_approval")
        await snapshot_report(session, state)
        await session.commit()


async def mark_incident_terminal(
    session_factory: async_sessionmaker[AsyncSession], state: IncidentState, *, status: str
) -> None:
    """Called after a resume that lands on a terminal outcome outside of
    `finalize` having a chance to run yet (kept for symmetry/future use;
    `finalize` itself is still the authoritative writer for a fully
    completed run)."""
    async with session_factory() as session:
        await upsert_incident(session, state)
        await upsert_run(session, state, status=status, ended_at=utcnow())
        await snapshot_report(session, state)
        await session.commit()
