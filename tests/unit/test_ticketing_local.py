import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from safety_agent.db.base import Base
from safety_agent.db.models import IncidentRecord
from safety_agent.models import Severity
from safety_agent.tools.ticketing.local import LocalTicketingProvider


@pytest.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def test_create_ticket_is_idempotent(session_factory):
    async with session_factory() as session:
        session.add(IncidentRecord(incident_id="INC-X", raw_request="test"))
        await session.commit()

        provider = LocalTicketingProvider(session)
        t1 = await provider.create_ticket(
            incident_id="INC-X", title="first", description="d1", severity=Severity.MINOR
        )
        t2 = await provider.create_ticket(
            incident_id="INC-X", title="second call", description="d2", severity=Severity.CRITICAL
        )
        assert t1.ticket_id == t2.ticket_id
        assert t2.severity == Severity.MINOR  # first write wins; second call is a no-op


async def test_get_and_update_ticket(session_factory):
    async with session_factory() as session:
        session.add(IncidentRecord(incident_id="INC-Y", raw_request="test"))
        await session.commit()

        provider = LocalTicketingProvider(session)
        created = await provider.create_ticket(
            incident_id="INC-Y", title="t", description="d", severity=Severity.SERIOUS
        )
        fetched = await provider.get_ticket(created.ticket_id)
        assert fetched is not None
        assert fetched.ticket_id == created.ticket_id

        updated = await provider.update_ticket(created.ticket_id, title="new title")
        assert updated.title == "new title"


async def test_get_ticket_missing_returns_none(session_factory):
    async with session_factory() as session:
        provider = LocalTicketingProvider(session)
        assert await provider.get_ticket("TCK-DOES-NOT-EXIST") is None
