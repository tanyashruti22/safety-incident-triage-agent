from __future__ import annotations

from typing import Protocol

from safety_agent.models import Severity, Ticket


class TicketingProvider(Protocol):
    """Jira/ServiceNow-shaped so a real integration is a drop-in swap.
    `idempotency_key` is always `f"incident:{incident_id}"` -- every
    implementation must guarantee create_ticket is safe to call twice for the
    same incident_id (spec section 4: "never create duplicate tickets")."""

    async def create_ticket(
        self, *, incident_id: str, title: str, description: str, severity: Severity
    ) -> Ticket: ...

    async def get_ticket(self, ticket_id: str) -> Ticket | None: ...

    async def update_ticket(self, ticket_id: str, **fields: object) -> Ticket: ...
