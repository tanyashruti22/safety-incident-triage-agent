from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from safety_agent.agent.graph import build_graph
from safety_agent.models.enums import ApprovalStatus, RunStatus
from tests.integration.conftest import FORKLIFT_REQUEST, make_state


async def _run_to_interrupt(deps, request_text):
    graph = build_graph(deps, checkpointer=InMemorySaver())
    state = make_state(request_text)
    config = {"configurable": {"thread_id": state["incident_id"]}}
    result = await graph.ainvoke(state, config=config)
    return graph, config, result, state["incident_id"]


async def test_forklift_incident_approve_creates_ticket(deps):
    graph, config, result, incident_id = await _run_to_interrupt(deps, FORKLIFT_REQUEST)
    assert "__interrupt__" in result

    final = await graph.ainvoke(Command(resume={"action": "approve"}), config=config)
    assert final["approval_status"] == ApprovalStatus.APPROVED
    assert final["ticket"] is not None
    assert final["incident_report"].severity is not None
    assert len(final["incident_report"].evidence) > 0
    assert final["token_usage"].total_tokens > 0


async def test_human_rejection_prevents_ticket_creation(deps):
    graph, config, _, _ = await _run_to_interrupt(deps, FORKLIFT_REQUEST)
    final = await graph.ainvoke(
        Command(resume={"action": "reject", "feedback": "not a real hazard"}), config=config
    )
    assert final["approval_status"] == ApprovalStatus.REJECTED
    assert final["ticket"] is None
    assert final["approval_feedback"] == "not a real hazard"


async def test_revision_requested_loops_back_and_then_approves(deps):
    graph, config, _, _ = await _run_to_interrupt(deps, FORKLIFT_REQUEST)
    interrupted_again = await graph.ainvoke(
        Command(resume={"action": "request_revision"}), config=config
    )
    assert "__interrupt__" in interrupted_again  # paused again at the next human_approval

    final = await graph.ainvoke(Command(resume={"action": "approve"}), config=config)
    assert final["ticket"] is not None
    assert final["incident_report"].revision >= 1


async def test_missing_footage_incident_discloses_unknown(deps):
    request = (
        "There was an incident on Line 4 around 22:00. Review the available camera footage "
        "and prepare an incident report."
    )
    graph, config, result, _ = await _run_to_interrupt(deps, request)
    assert "__interrupt__" in result
    report = result["__interrupt__"][0].value["incident_report"]
    assert any("video" in u.lower() or "footage" in u.lower() for u in report["unknowns"])


async def test_run_status_completed_after_approval(deps, session_factory):
    graph, config, _, incident_id = await _run_to_interrupt(deps, FORKLIFT_REQUEST)
    await graph.ainvoke(Command(resume={"action": "approve"}), config=config)

    from sqlalchemy import select

    from safety_agent.db.models import RunRecord

    async with session_factory() as session:
        row = (
            await session.execute(select(RunRecord).where(RunRecord.incident_id == incident_id))
        ).scalar_one()
        assert row.status == RunStatus.COMPLETED.value
