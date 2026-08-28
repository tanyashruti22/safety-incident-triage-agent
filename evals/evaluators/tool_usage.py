"""Tool-call correctness -- spec section 15 ("whether the correct tools were
selected and used"). Approximates "tool X was invoked" as "the node that
wraps tool X executed" (see agent/node_utils.py timing accounting), since
every node's timing entry corresponds 1:1 to a tool/LLM call attempt."""

from __future__ import annotations

from safety_agent.evaluation.types import RunOutcome
from safety_agent.models import EvaluationCase, EvaluatorScore

_NODE_TO_TOOL = {
    "find_camera": "search_camera_footage",
    "retrieve_clip": "retrieve_video_clip",
    "analyze_clip": "analyze_video_clip",
    "retrieve_sop": "search_sops",
    "create_ticket": "create_ticket",
}


def evaluate(case: EvaluationCase, outcome: RunOutcome) -> EvaluatorScore:
    if not case.expected.expected_tools:
        return EvaluatorScore(
            name="tool_usage", score=1.0, passed=True, details="no expected tools specified"
        )
    if outcome.final_state is None:
        return EvaluatorScore(name="tool_usage", score=0.0, passed=False, details="no final state")

    timing = outcome.final_state.get("timing")
    executed_nodes = {t.node for t in timing.node_timings} if timing else set()
    executed_tools = {_NODE_TO_TOOL[n] for n in executed_nodes if n in _NODE_TO_TOOL}

    hits = sum(1 for tool in case.expected.expected_tools if tool in executed_tools)
    score = hits / len(case.expected.expected_tools)
    missing = [t for t in case.expected.expected_tools if t not in executed_tools]
    return EvaluatorScore(
        name="tool_usage",
        score=score,
        passed=score == 1.0,
        details=f"missing tool calls: {missing}" if missing else "all expected tools invoked",
    )
