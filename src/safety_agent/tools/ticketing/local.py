"""Real, DB-backed ticketing service (no external SaaS). Not a stub: tickets
are genuinely persisted, retrievable, and updatable. Idempotency is enforced
two ways -- an application-level check-then-insert AND a DB unique
constraint on incident_id as the race-safe backstop (spec section 34: two
concurrent create_ticket calls for the same incident must not both succeed).
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from safety_agent.db.models import TicketRecord
from safety_agent.models import Severity, Ticket
from safety_agent.utils.time import utcnow


class LocalTicketingProvider:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_ticket(
        self, *, incident_id: str, title: str, description: str, severity: Severity
    ) -> Ticket:
        idempotency_key = f"incident:{incident_id}"

        existing = await self._get_by_incident(incident_id)
        if existing is not None:
            return existing

        ticket = Ticket(
            incident_id=incident_id,
            idempotency_key=idempotency_key,
            title=title,
            description=description,
            severity=severity,
        )
        record = TicketRecord(
            ticket_id=ticket.ticket_id,
            incident_id=incident_id,
            idempotency_key=idempotency_key,
            ticket_json=ticket.model_dump(mode="json"),
        )
        self._session.add(record)
        try:
            await self._session.commit()
        except IntegrityError:
            await self._session.rollback()
            existing = await self._get_by_incident(incident_id)
            if existing is None:
                raise
            return existing
        return ticket

    async def _get_by_incident(self, incident_id: str) -> Ticket | None:
        result = await self._session.execute(
            select(TicketRecord).where(TicketRecord.incident_id == incident_id)
        )
        record = result.scalar_one_or_none()
        return Ticket.model_validate(record.ticket_json) if record else None

    async def get_ticket(self, ticket_id: str) -> Ticket | None:
        result = await self._session.execute(
            select(TicketRecord).where(TicketRecord.ticket_id == ticket_id)
        )
        record = result.scalar_one_or_none()
        return Ticket.model_validate(record.ticket_json) if record else None

    async def update_ticket(self, ticket_id: str, **fields: object) -> Ticket:
        result = await self._session.execute(
            select(TicketRecord).where(TicketRecord.ticket_id == ticket_id)
        )
        record = result.scalar_one_or_none()
        if record is None:
            raise ValueError(f"No ticket with id {ticket_id}")

        ticket = Ticket.model_validate(record.ticket_json)
        updated = ticket.model_copy(update={**fields, "updated_at": utcnow()})
        record.ticket_json = updated.model_dump(mode="json")
        record.updated_at = updated.updated_at
        await self._session.commit()
        return updated
