"""Node 14: finalize. Persists the incident, run, report, and a reconstructed
audit trail to the durable DB (spec sections 28/29) -- this is the only node
that writes application-state tables, keeping persistence centralized rather
than scattered across every node. Uses the same upsert helpers
(agent/persistence.py) the API/CLI use when a run merely pauses for
approval, so re-processing an incident or resuming twice never crashes on a
primary-key collision.
"""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import record_timing
from safety_agent.agent.persistence import snapshot_report, upsert_incident, upsert_run
from safety_agent.agent.state import IncidentState
from safety_agent.db.models import AuditEventRecord
from safety_agent.models.enums import ApprovalStatus, NodeName, RunStatus
from safety_agent.utils.time import utcnow


def _run_status(state: IncidentState) -> RunStatus:
    if state.get("errors") and not state.get("incident_report"):
        return RunStatus.FAILED
    if state.get("approval_status") == ApprovalStatus.REJECTED:
        return RunStatus.REJECTED
    if state.get("ticket") is not None:
        return RunStatus.COMPLETED
    return RunStatus.FAILED


async def finalize(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    timing = record_timing(state, NodeName.FINALIZE, started_at)
    status = _run_status(state)

    async with deps.session_factory() as session:
        await upsert_incident(session, state)
        await upsert_run(
            session,
            state,
            status=status.value,
            agent_version=deps.agent_version,
            ended_at=utcnow(),
            timing=timing,
        )
        await snapshot_report(session, state)

        for node_timing in timing.node_timings:
            session.add(
                AuditEventRecord(
                    incident_id=state["incident_id"],
                    run_id=state["run_id"],
                    trace_id=state["trace_id"],
                    actor="agent",
                    action=node_timing.node,
                    result="success",
                    details_json={"duration_ms": node_timing.duration_ms},
                )
            )
        for error in state.get("errors", []):
            session.add(
                AuditEventRecord(
                    incident_id=state["incident_id"],
                    run_id=state["run_id"],
                    trace_id=state["trace_id"],
                    actor="agent",
                    action=str(error.node),
                    result="error",
                    details_json={"category": error.category.value, "message": error.message},
                )
            )
        ticket = state.get("ticket")
        if ticket is not None:
            session.add(
                AuditEventRecord(
                    incident_id=state["incident_id"],
                    run_id=state["run_id"],
                    trace_id=state["trace_id"],
                    actor="agent",
                    action="create_ticket",
                    result="success",
                    details_json={"ticket_id": ticket.ticket_id},
                )
            )
        await session.commit()

    return {"timing": timing}
