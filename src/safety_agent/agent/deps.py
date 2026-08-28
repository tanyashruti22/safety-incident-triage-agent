"""Dependency-injection container passed to every node. Nodes never reach for
a global singleton (spec section 31: "no hidden global state") -- everything
they need to call a tool or the LLM comes through this object, which makes
swapping providers or injecting fault plans for tests/eval trivial.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy.ext.asyncio import async_sessionmaker

from safety_agent.config import Settings
from safety_agent.llm.protocol import LLMProvider
from safety_agent.tools.notifications.noop import NullNotifier
from safety_agent.tools.notifications.protocol import NotificationProvider
from safety_agent.tools.sop.provider import SOPTool
from safety_agent.tools.video.provider import VideoTool


@dataclass
class AgentDependencies:
    llm: LLMProvider
    video_tool: VideoTool
    sop_tool: SOPTool
    session_factory: async_sessionmaker
    settings: Settings
    agent_version: str = "v2"
    prompt_versions: dict[str, str] = field(default_factory=dict)
    notifier: NotificationProvider = field(default_factory=NullNotifier)
