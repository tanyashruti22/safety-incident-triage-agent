from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field

from safety_agent.models.enums import Severity, TicketStatus
from safety_agent.utils.time import utcnow


class Ticket(BaseModel):
    """Shaped to be compatible with a future Jira/ServiceNow integration.

    `idempotency_key` is deterministic (derived from incident_id) so creating a
    ticket twice for the same incident returns the existing ticket instead of a
    duplicate -- see spec section 4 ("Ticketing must be idempotent").
    """

    ticket_id: str = Field(default_factory=lambda: f"TCK-{uuid4().hex[:8].upper()}")
    incident_id: str
    idempotency_key: str
    title: str
    description: str
    severity: Severity
    status: TicketStatus = TicketStatus.OPEN
    external_ref: str | None = None
    external_system: str = "local"
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
