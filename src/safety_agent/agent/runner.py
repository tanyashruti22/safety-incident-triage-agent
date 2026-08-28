"""Convenience factory that wires up AgentDependencies from Settings -- used
by the CLI, API, and eval runner so they don't each reimplement provider
construction."""

from __future__ import annotations

from uuid import uuid4

from safety_agent.agent.deps import AgentDependencies
from safety_agent.config import Settings, get_settings
from safety_agent.db.base import get_sessionmaker
from safety_agent.llm.factory import get_llm_provider
from safety_agent.rag.factory import get_sop_store
from safety_agent.tools.notifications.factory import build_notifier
from safety_agent.tools.sop.provider import SOPTool
from safety_agent.tools.video.factory import build_video_tool


def build_dependencies(
    settings: Settings | None = None,
    *,
    fault_plan: dict[str, str] | None = None,
    agent_version: str = "v2",
) -> AgentDependencies:
    settings = settings or get_settings()
    llm = get_llm_provider()
    video_tool = build_video_tool(settings, llm, fault_plan=fault_plan)
    sop_tool = SOPTool(get_sop_store(), fault_plan=fault_plan)
    return AgentDependencies(
        llm=llm,
        video_tool=video_tool,
        sop_tool=sop_tool,
        session_factory=get_sessionmaker(),
        settings=settings,
        agent_version=agent_version,
        notifier=build_notifier(settings),
    )


def new_ids() -> tuple[str, str, str]:
    """Returns (incident_id, run_id, trace_id)."""
    return f"INC-{uuid4().hex[:8].upper()}", f"RUN-{uuid4().hex[:8].upper()}", uuid4().hex
