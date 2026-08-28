"""Notification abstraction. A real deployment might page Slack, email, and
a phone all at once for a critical incident -- this Protocol is the seam for
adding more channels later without touching create_ticket.py."""

from __future__ import annotations

from typing import Protocol

from safety_agent.models import IncidentReport, Ticket


class NotificationProvider(Protocol):
    async def notify_ticket_created(self, *, report: IncidentReport, ticket: Ticket) -> None: ...
