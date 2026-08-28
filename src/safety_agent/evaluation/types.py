"""Shared types for driving one golden-dataset case through the real graph.
Lives in the installable package (not top-level evals/) because the CLI and
API both need to run a single case/incident the same way the eval harness
does -- there should be exactly one code path that executes the graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from safety_agent.agent.state import IncidentState


@dataclass
class RunOutcome:
    case_id: str
    final_state: IncidentState | None
    interrupt_payload: dict[str, Any] | None
    graph_error: str | None
    revision_requested_count: int = 0
