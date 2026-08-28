"""Failure-mode tests -- spec section 25. Simulates transient/permanent tool
failures via VideoTool/SOPTool's fault_plan, and proves idempotent ticket
creation when the same incident is processed twice."""

from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.graph import build_graph
from safety_agent.llm.mock import MockLLMProvider
from safety_agent.tools.sop.provider import SOPTool
from safety_agent.tools.video.analyzers import MockVideoAnalyzer
from safety_agent.tools.video.provider import VideoTool
from tests.integration.conftest import FORKLIFT_REQUEST, make_state


def _deps_with_fault(base_deps: AgentDependencies, fault_plan: dict[str, str]) -> AgentDependencies:
    return AgentDependencies(
        llm=MockLLMProvider(),
        video_tool=VideoTool(MockVideoAnalyzer(), fault_plan=fault_plan),
        sop_tool=SOPTool(base_deps.sop_tool._store, fault_plan=fault_plan),  # noqa: SLF001 -- test-only reuse
        session_factory=base_deps.session_factory,
        settings=base_deps.settings,
        agent_version="test",
    )


async def _run_to_ticket(dependencies):
    graph = build_graph(dependencies, checkpointer=InMemorySaver())
    state = make_state(FORKLIFT_REQUEST)
    config = {"configurable": {"thread_id": state["incident_id"]}}
    result = await graph.ainvoke(state, config=config)
    assert "__interrupt__" in result
    return await graph.ainvoke(Command(resume={"action": "approve"}), config=config)


async def test_transient_video_search_failure_recovers_via_retry(deps):
    faulty = _deps_with_fault(deps, {"video_search": "transient"})
    final = await _run_to_ticket(faulty)
    assert final["ticket"] is not None


async def test_permanent_video_search_failure_is_recorded_and_handled_gracefully(deps):
    faulty = _deps_with_fault(deps, {"video_search": "permanent"})
    final = await _run_to_ticket(faulty)
    # No camera found -> no clip -> no observations, but the run still
    # completes and discloses the gap rather than crashing or fabricating.
    assert any(
        "footage" in u.lower() or "video" in u.lower() for u in final["incident_report"].unknowns
    )


async def test_permanent_sop_search_failure_is_recorded(deps):
    faulty = _deps_with_fault(deps, {"sop_search": "permanent"})
    final = await _run_to_ticket(faulty)
    assert any(e.category.value == "permanent" for e in final["errors"])
    assert final["retrieved_sops"] == []


async def test_duplicate_incident_processing_does_not_duplicate_ticket(deps):
    """Runs the SAME incident_id through the full graph twice (two separate
    threads/runs), proving ticketing's idempotency key -- not the graph's
    checkpoint thread_id -- is what prevents duplicates."""
    incident_id = make_state(FORKLIFT_REQUEST)["incident_id"]

    async def run_once(run_suffix: str):
        graph = build_graph(deps, checkpointer=InMemorySaver())
        state = make_state(FORKLIFT_REQUEST)
        state["incident_id"] = incident_id
        state["run_id"] = f"RUN-{run_suffix}"
        config = {"configurable": {"thread_id": f"{incident_id}-{run_suffix}"}}
        await graph.ainvoke(state, config=config)
        return await graph.ainvoke(Command(resume={"action": "approve"}), config=config)

    first = await run_once("first")
    second = await run_once("second")

    assert first["ticket"].ticket_id == second["ticket"].ticket_id
