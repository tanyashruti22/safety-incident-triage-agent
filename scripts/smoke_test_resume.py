"""Proves checkpoint persistence survives a process restart. Run in two
separate invocations against the same on-disk sqlite checkpoint file:

    python scripts/smoke_test_resume.py start   INC-DEMO-1
    python scripts/smoke_test_resume.py resume  INC-DEMO-1
"""

from __future__ import annotations

import asyncio
import sys

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from safety_agent.agent.graph import build_graph
from safety_agent.agent.runner import build_dependencies
from safety_agent.agent.state import new_state
from safety_agent.config import get_settings

CKPT_PATH = "./data/smoke_resume_checkpoints.db"


async def main() -> None:
    mode = sys.argv[1]
    incident_id = sys.argv[2]
    settings = get_settings()
    deps = build_dependencies(settings)

    async with AsyncSqliteSaver.from_conn_string(CKPT_PATH) as checkpointer:
        graph = build_graph(deps, checkpointer=checkpointer)
        config = {"configurable": {"thread_id": incident_id}}

        if mode == "start":
            state = new_state(
                incident_id=incident_id,
                request="There was an incident on Line 3 around 11:00 near the press station.",
                trace_id="trace-resume-demo",
                run_id="RUN-RESUME-DEMO",
            )
            result = await graph.ainvoke(state, config=config)
            assert "__interrupt__" in result, "expected graph to pause at human_approval"
            print(
                "PAUSED. Process may now exit. Resume with: "
                f"python scripts/smoke_test_resume.py resume {incident_id}"
            )
        elif mode == "resume":
            result = await graph.ainvoke(Command(resume={"action": "approve"}), config=config)
            assert result["ticket"] is not None, "expected ticket after resume+approve"
            print("RESUMED successfully after simulated restart.")
            print("ticket:", result["ticket"].ticket_id)
            print("severity:", result["incident_report"].severity)
        else:
            raise SystemExit("usage: smoke_test_resume.py [start|resume] <incident_id>")


if __name__ == "__main__":
    asyncio.run(main())
