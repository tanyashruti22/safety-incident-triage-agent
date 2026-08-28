"""Node 12: human_approval. Uses LangGraph's `interrupt()` to genuinely pause
the graph -- the checkpointer (see agent/graph.py) persists state at this
point, the process can exit entirely, and a later `Command(resume=...)`
against the same thread_id picks execution back up exactly here. See spec
sections 9 and 10, and tests/integration/test_checkpoint_resume.py for the
proof that a process restart doesn't lose state.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import record_timing
from safety_agent.agent.state import IncidentState
from safety_agent.models.enums import ApprovalStatus, NodeName
from safety_agent.utils.time import utcnow

_ACTION_TO_STATUS = {
    "approve": ApprovalStatus.APPROVED,
    "reject": ApprovalStatus.REJECTED,
    "request_revision": ApprovalStatus.REVISION_REQUESTED,
}


async def human_approval(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    report = state["incident_report"]
    severity = state.get("severity")
    validation = state.get("validation_results")

    decision: Any = interrupt(
        {
            "incident_id": state["incident_id"],
            "incident_report": report.model_dump(mode="json") if report else None,
            "severity": severity.model_dump(mode="json") if severity else None,
            "evidence": [e.model_dump(mode="json") for e in state.get("sop_evidence", [])],
            "validation_passed": validation.passed if validation else False,
            "requires_second_review": bool(severity and severity.requires_second_review),
            "question": "Approve ticket creation for this incident report?",
            "allowed_actions": ["approve", "reject", "request_revision"],
        }
    )

    if isinstance(decision, dict):
        action = decision.get("action", "reject")
        feedback = decision.get("feedback")
    else:
        action = str(decision)
        feedback = None

    approval_status = _ACTION_TO_STATUS.get(action, ApprovalStatus.REJECTED)

    return {
        "approval_status": approval_status,
        "approval_feedback": feedback,
        "timing": record_timing(state, NodeName.HUMAN_APPROVAL, started_at),
    }
