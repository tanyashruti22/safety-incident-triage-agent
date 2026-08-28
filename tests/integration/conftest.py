from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.state import new_state
from safety_agent.config import get_settings
from safety_agent.db.base import Base
from safety_agent.llm.mock import MockLLMProvider
from safety_agent.rag.embeddings import HashEmbeddingProvider
from safety_agent.rag.store import SOPVectorStore
from safety_agent.tools.sop.provider import SOPTool
from safety_agent.tools.video.analyzers import MockVideoAnalyzer
from safety_agent.tools.video.provider import VideoTool


@pytest.fixture
async def session_factory(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/test.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def sop_store(tmp_path):
    return SOPVectorStore(str(tmp_path / "chroma"), HashEmbeddingProvider())


@pytest.fixture
async def deps(session_factory, sop_store) -> AgentDependencies:
    from safety_agent.rag.chunking import parse_sop_markdown

    sops_dir = get_settings().repo_root / "fixtures" / "sops"
    chunks = []
    for path in sops_dir.glob("*.md"):
        chunks.extend(
            parse_sop_markdown(path.stem, path.read_text(encoding="utf-8"), source=path.name)
        )
    await sop_store.upsert_chunks(chunks)

    return AgentDependencies(
        llm=MockLLMProvider(),
        video_tool=VideoTool(MockVideoAnalyzer()),
        sop_tool=SOPTool(sop_store),
        session_factory=session_factory,
        settings=get_settings(),
        agent_version="test",
    )


def make_state(request_text: str):
    return new_state(
        incident_id=f"INC-TEST-{uuid4().hex[:6]}",
        request=request_text,
        trace_id=uuid4().hex,
        run_id=f"RUN-TEST-{uuid4().hex[:6]}",
    )


FORKLIFT_REQUEST = (
    "There was an incident on Line 4 around 14:30. Review the available camera footage, "
    "determine what happened, identify the applicable SOP, assess severity, draft an "
    "incident report, and prepare a ticket."
)
