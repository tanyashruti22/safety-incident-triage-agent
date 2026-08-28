"""Node 13: create_ticket. Gated by guardrails/ticket_guardrail.py -- the
single choke point that enforces "no ticket without a passing validation and
an explicit human approval" (spec section 12)."""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import append_error, record_timing
from safety_agent.agent.state import IncidentState
from safety_agent.guardrails.ticket_guardrail import TicketCreationBlocked, check_can_create_ticket
from safety_agent.models.enums import ErrorCategory, NodeName, Severity
from safety_agent.observability import get_logger
from safety_agent.tools.ticketing.factory import build_ticketing_provider
from safety_agent.utils.time import utcnow

logger = get_logger(__name__)


async def create_ticket(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()

    try:
        check_can_create_ticket(
            validation_results=state.get("validation_results"),
            approval_status=state["approval_status"],
        )
    except TicketCreationBlocked as e:
        return {
            "ticket": None,
            "errors": append_error(
                state,
                node=NodeName.CREATE_TICKET,
                category=ErrorCategory.VALIDATION,
                message=str(e),
            ),
            "timing": record_timing(state, NodeName.CREATE_TICKET, started_at),
        }

    report = state["incident_report"]
    assert report is not None, "create_ticket requires a report; guardrail above should block first"
    async with deps.session_factory() as session:
        provider = build_ticketing_provider(deps.settings, session)
        ticket = await provider.create_ticket(
            incident_id=state["incident_id"],
            title=f"Safety incident {state['incident_id']}: {report.incident_summary[:80]}",
            description=report.incident_summary,
            severity=report.severity,
        )

    if report.severity.rank >= Severity(deps.settings.slack_notify_min_severity).rank:
        # Best-effort: a notification failure must never undo or fail an
        # already-created ticket. The notifier itself raises honestly on a
        # real failure (see tools/notifications/slack.py); this is the one
        # place that decides that failure is non-fatal.
        try:
            await deps.notifier.notify_ticket_created(report=report, ticket=ticket)
        except Exception as e:  # noqa: BLE001 -- deliberately broad: notification is never allowed to fail the run
            logger.warning(
                "ticket_notification_failed",
                incident_id=state["incident_id"],
                trace_id=state.get("trace_id"),
                ticket_id=ticket.ticket_id,
                error=str(e),
            )

    return {
        "ticket": ticket,
        "timing": record_timing(state, NodeName.CREATE_TICKET, started_at),
    }
