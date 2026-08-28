"""Proves the spec-section-10 requirement: incident starts -> checkpoint ->
human approval -> process exits -> process restarts -> resume from
checkpoint. We simulate "process exit/restart" by fully closing one
AsyncSqliteSaver connection and opening a brand new one against the same
on-disk file -- the graph/deps objects from the first half are discarded
entirely, so nothing but the file on disk carries state across."""

from __future__ import annotations

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from safety_agent.agent.graph import build_graph
from tests.integration.conftest import FORKLIFT_REQUEST, make_state


async def test_resume_after_simulated_process_restart(deps, tmp_path):
    db_path = str(tmp_path / "checkpoints.db")
    incident_id = make_state(FORKLIFT_REQUEST)["incident_id"]
    config = {"configurable": {"thread_id": incident_id}}

    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer_1:
        graph_1 = build_graph(deps, checkpointer=checkpointer_1)
        state = make_state(FORKLIFT_REQUEST)
        state["incident_id"] = incident_id
        result = await graph_1.ainvoke(state, config=config)
        assert "__interrupt__" in result
    # checkpointer_1 and graph_1 are now fully out of scope/closed -- nothing
    # in memory carries the run forward except what was flushed to db_path.

    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer_2:
        graph_2 = build_graph(deps, checkpointer=checkpointer_2)
        final = await graph_2.ainvoke(Command(resume={"action": "approve"}), config=config)

    assert final["ticket"] is not None
    assert final["incident_id"] == incident_id
    assert final["incident_report"] is not None


async def test_checkpoint_state_is_inspectable_while_paused(deps, tmp_path):
    db_path = str(tmp_path / "checkpoints2.db")
    state = make_state(FORKLIFT_REQUEST)
    config = {"configurable": {"thread_id": state["incident_id"]}}

    async with AsyncSqliteSaver.from_conn_string(db_path) as checkpointer:
        graph = build_graph(deps, checkpointer=checkpointer)
        await graph.ainvoke(state, config=config)

        snapshot = await graph.aget_state(config)
        assert snapshot.next == ("human_approval",)
        assert snapshot.values["incident_report"] is not None
