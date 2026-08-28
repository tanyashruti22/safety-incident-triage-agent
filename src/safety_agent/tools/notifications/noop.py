from __future__ import annotations

from safety_agent.models import IncidentReport, Ticket


class NullNotifier:
    """Default when no notification channel is configured -- local/dev runs
    never need Slack to work."""

    async def notify_ticket_created(self, *, report: IncidentReport, ticket: Ticket) -> None:
        return None
