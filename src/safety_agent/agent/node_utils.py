"""Small helpers shared by every node so timing/cost/error accounting stays
consistent and isn't reimplemented 13 times (spec section 31: no duplicated
business logic). Nodes return partial state dicts; these helpers compute the
*next* value for the accumulating fields (timing/token_usage/cost/errors)
from the current state plus this node's contribution.
"""

from __future__ import annotations

from datetime import datetime

from safety_agent.agent.state import IncidentState
from safety_agent.llm.pricing import calculate_cost
from safety_agent.models import AgentError, CostMetrics, NodeTiming, TimingMetrics, TokenUsage
from safety_agent.models.enums import ErrorCategory, NodeName
from safety_agent.utils.time import utcnow


def record_timing(state: IncidentState, node: NodeName, started_at: datetime) -> TimingMetrics:
    ended = utcnow()
    duration_ms = (ended - started_at).total_seconds() * 1000
    timing: TimingMetrics = state.get("timing") or TimingMetrics()
    return timing.with_node(
        NodeTiming(node=node.value, duration_ms=duration_ms, started_at=started_at, ended_at=ended)
    )


def accumulate_usage(
    state: IncidentState, usage: TokenUsage, model: str
) -> tuple[TokenUsage, CostMetrics]:
    total_usage: TokenUsage = (state.get("token_usage") or TokenUsage()) + usage
    call_cost = calculate_cost(model, usage)
    total_cost: CostMetrics = (state.get("cost") or CostMetrics()) + call_cost
    return total_usage, total_cost


def append_error(
    state: IncidentState,
    *,
    node: NodeName,
    category: ErrorCategory,
    message: str,
    retryable: bool = False,
) -> list[AgentError]:
    error = AgentError(
        category=category,
        node=node,
        message=message,
        retryable=retryable,
        trace_id=state.get("trace_id"),
    )
    return [*state.get("errors", []), error]
