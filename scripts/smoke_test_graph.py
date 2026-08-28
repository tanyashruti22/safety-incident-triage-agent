"""Manual end-to-end smoke test: runs the graph to the human-approval
interrupt, then resumes with an approval decision and checks a ticket gets
created. Not a pytest (that comes next) -- just a fast way to see the whole
pipeline work while building it out.

Run: python scripts/smoke_test_graph.py
"""

from __future__ import annotations

import asyncio

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from safety_agent.agent.graph import build_graph
from safety_agent.agent.runner import build_dependencies, new_ids
from safety_agent.agent.state import new_state
from safety_agent.config import get_settings


async def main() -> None:
    settings = get_settings()
    deps = build_dependencies(settings)
    incident_id, run_id, trace_id = new_ids()

    async with AsyncSqliteSaver.from_conn_string(":memory:") as checkpointer:
        graph = build_graph(deps, checkpointer=checkpointer)
        config = {"configurable": {"thread_id": incident_id}}

        state = new_state(
            incident_id=incident_id,
            request="There was an incident on Line 4 around 14:30. Review the available camera "
            "footage, determine what happened, identify the applicable SOP, assess severity, "
            "draft an incident report, and prepare a ticket.",
            trace_id=trace_id,
            run_id=run_id,
        )

        result = await graph.ainvoke(state, config=config)
        print("=== paused at ===")
        print(result.get("__interrupt__"))

        result2 = await graph.ainvoke(Command(resume={"action": "approve"}), config=config)
        print("=== final state ===")
        report = result2["incident_report"]
        print("severity:", report.severity)
        print("summary:", report.incident_summary)
        print("evidence count:", len(report.evidence))
        print("unknowns:", report.unknowns)
        ticket = result2["ticket"]
        print("ticket:", ticket.ticket_id if ticket else None)
        print("token_usage:", result2["token_usage"])
        print("cost:", result2["cost"])
        print("total_duration_ms:", result2["timing"].total_duration_ms)


if __name__ == "__main__":
    asyncio.run(main())
