from __future__ import annotations

from safety_agent.evaluation.types import RunOutcome
from safety_agent.models import IncidentReport


def get_report(outcome: RunOutcome) -> IncidentReport | None:
    if outcome.final_state is None:
        return None
    return outcome.final_state.get("incident_report")


def get_ticket_id(outcome: RunOutcome) -> str | None:
    if outcome.final_state is None:
        return None
    ticket = outcome.final_state.get("ticket")
    return ticket.ticket_id if ticket else None
