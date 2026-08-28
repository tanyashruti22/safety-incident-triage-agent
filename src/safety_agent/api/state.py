"""Shared, process-lifetime app state -- one compiled graph and one
checkpointer connection reused across every request (see app.py's lifespan).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from safety_agent.agent.deps import AgentDependencies


@dataclass
class AppState:
    graph: (
        Any  # CompiledStateGraph -- left loosely typed to avoid importing langgraph internals here
    )
    deps: AgentDependencies
