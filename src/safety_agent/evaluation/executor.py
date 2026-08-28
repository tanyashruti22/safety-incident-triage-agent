"""Drives ONE EvaluationCase through the real compiled graph -- the exact
same graph.py used by the CLI and API, never a stub. This is what makes the
eval harness trustworthy: it is not testing a simplified re-implementation
of the agent, it is testing the agent.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.graph import build_graph
from safety_agent.agent.runner import new_ids
from safety_agent.agent.state import new_state
from safety_agent.evaluation.types import RunOutcome
from safety_agent.models import EvaluationCase
from safety_agent.tools.sop.provider import SOPTool
from safety_agent.tools.video.factory import build_video_tool
from safety_agent.tools.video.provider import VideoTool

_MAX_APPROVAL_ROUNDS = 4

_RESUME_BY_ACTION = {
    "approve": {"action": "approve"},
    "reject": {"action": "reject", "feedback": "golden-case simulated rejection"},
    "revise_then_approve": {
        "action": "request_revision",
        "feedback": "Please strengthen evidence grounding before I approve.",
    },
}


def _deps_with_fault_plan(base: AgentDependencies, fault_plan: dict[str, str]) -> AgentDependencies:
    if not fault_plan:
        return base
    video_tool: VideoTool = base.video_tool
    sop_tool: SOPTool = base.sop_tool
    return AgentDependencies(
        llm=base.llm,
        video_tool=build_video_tool(base.settings, base.llm, fault_plan=fault_plan)
        if any(k.startswith("video") for k in fault_plan)
        else video_tool,
        sop_tool=SOPTool(sop_tool._store, fault_plan=fault_plan)  # noqa: SLF001
        if any(k.startswith("sop") for k in fault_plan)
        else sop_tool,
        session_factory=base.session_factory,
        settings=base.settings,
        agent_version=base.agent_version,
    )


async def run_case(case: EvaluationCase, base_deps: AgentDependencies) -> RunOutcome:
    deps = _deps_with_fault_plan(base_deps, case.fault_plan)
    graph = build_graph(deps, checkpointer=InMemorySaver())

    incident_id, run_id, trace_id = new_ids()
    if case.incident_id:
        incident_id = case.incident_id
    state = new_state(incident_id=incident_id, request=case.input, trace_id=trace_id, run_id=run_id)
    config = {"configurable": {"thread_id": f"{incident_id}:{case.id}:{run_id}"}}

    try:
        result: dict[str, Any] = await graph.ainvoke(state, config=config)
    except Exception as e:  # noqa: BLE001 -- a case that crashes the graph is itself a result to report
        return RunOutcome(
            case_id=case.id, final_state=None, interrupt_payload=None, graph_error=str(e)
        )

    interrupt_payload = None
    revision_rounds = 0
    rounds = 0
    while "__interrupt__" in result and rounds < _MAX_APPROVAL_ROUNDS:
        interrupt_payload = result["__interrupt__"][0].value
        action = case.simulated_approval if rounds == 0 else "approve"
        resume_value = _RESUME_BY_ACTION[action]
        if action == "revise_then_approve":
            revision_rounds += 1
        try:
            result = await graph.ainvoke(Command(resume=resume_value), config=config)
        except Exception as e:  # noqa: BLE001
            return RunOutcome(
                case_id=case.id,
                final_state=None,
                interrupt_payload=interrupt_payload,
                graph_error=str(e),
            )
        rounds += 1

    return RunOutcome(
        case_id=case.id,
        final_state=result,  # type: ignore[arg-type]  # result is the IncidentState dict at graph completion
        interrupt_payload=interrupt_payload,
        graph_error=None,
        revision_requested_count=revision_rounds,
    )
