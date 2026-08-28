"""The explicit state machine -- spec section 3. Every transition is a named
node or a named conditional edge; there is no `while not done: llm(...)`
anywhere in this codebase. See docs/architecture.md for the diagram and the
rationale for each node.

    START -> parse_incident -> find_camera -> retrieve_clip -> analyze_clip
          -> retrieve_sop -> correlate_evidence -> classify_severity
          -> draft_report -> validate_report
                 |-- fail (revisions left) --> revise_report -> validate_report
                 |-- fail (revisions exhausted) --> human_approval
                 |-- pass --------------------------> human_approval
    human_approval -- approve ----> create_ticket -> finalize -> END
    human_approval -- reject -----> finalize -> END
    human_approval -- revise -----> revise_report -> validate_report -> ...
"""

from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.nodes import (
    analyze_clip,
    classify_severity,
    correlate_evidence,
    create_ticket,
    draft_report,
    finalize,
    find_camera,
    human_approval,
    parse_incident,
    retrieve_clip,
    retrieve_sop,
    revise_report,
    validate_report,
)
from safety_agent.agent.state import IncidentState
from safety_agent.models.enums import ApprovalStatus, NodeName


def _after_approval(state: IncidentState) -> Literal["create_ticket", "revise_report", "finalize"]:
    status = state.get("approval_status")
    if status == ApprovalStatus.APPROVED:
        return NodeName.CREATE_TICKET.value
    if status == ApprovalStatus.REVISION_REQUESTED:
        return NodeName.REVISE_REPORT.value
    return NodeName.FINALIZE.value


def build_graph(deps: AgentDependencies, *, checkpointer: BaseCheckpointSaver | None = None):
    max_revisions = deps.settings.max_report_revisions

    def after_validate(state: IncidentState) -> str:
        validation = state.get("validation_results")
        revisions = state.get("revision_count", 0)
        if validation is not None and not validation.passed and revisions < max_revisions:
            return NodeName.REVISE_REPORT.value
        return NodeName.HUMAN_APPROVAL.value

    graph = StateGraph(IncidentState)

    async def _parse_incident(state: IncidentState) -> dict:
        return await parse_incident(state, deps)

    async def _find_camera(state: IncidentState) -> dict:
        return await find_camera(state, deps)

    async def _retrieve_clip(state: IncidentState) -> dict:
        return await retrieve_clip(state, deps)

    async def _analyze_clip(state: IncidentState) -> dict:
        return await analyze_clip(state, deps)

    async def _retrieve_sop(state: IncidentState) -> dict:
        return await retrieve_sop(state, deps)

    async def _correlate_evidence(state: IncidentState) -> dict:
        return await correlate_evidence(state, deps)

    async def _classify_severity(state: IncidentState) -> dict:
        return await classify_severity(state, deps)

    async def _draft_report(state: IncidentState) -> dict:
        return await draft_report(state, deps)

    async def _validate_report(state: IncidentState) -> dict:
        return await validate_report(state, deps)

    async def _revise_report(state: IncidentState) -> dict:
        return await revise_report(state, deps)

    async def _human_approval(state: IncidentState) -> dict:
        return await human_approval(state, deps)

    async def _create_ticket(state: IncidentState) -> dict:
        return await create_ticket(state, deps)

    async def _finalize(state: IncidentState) -> dict:
        return await finalize(state, deps)

    graph.add_node(NodeName.PARSE_INCIDENT.value, _parse_incident)
    graph.add_node(NodeName.FIND_CAMERA.value, _find_camera)
    graph.add_node(NodeName.RETRIEVE_CLIP.value, _retrieve_clip)
    graph.add_node(NodeName.ANALYZE_CLIP.value, _analyze_clip)
    graph.add_node(NodeName.RETRIEVE_SOP.value, _retrieve_sop)
    graph.add_node(NodeName.CORRELATE_EVIDENCE.value, _correlate_evidence)
    graph.add_node(NodeName.CLASSIFY_SEVERITY.value, _classify_severity)
    graph.add_node(NodeName.DRAFT_REPORT.value, _draft_report)
    graph.add_node(NodeName.VALIDATE_REPORT.value, _validate_report)
    graph.add_node(NodeName.REVISE_REPORT.value, _revise_report)
    graph.add_node(NodeName.HUMAN_APPROVAL.value, _human_approval)
    graph.add_node(NodeName.CREATE_TICKET.value, _create_ticket)
    graph.add_node(NodeName.FINALIZE.value, _finalize)

    graph.add_edge(START, NodeName.PARSE_INCIDENT.value)
    graph.add_edge(NodeName.PARSE_INCIDENT.value, NodeName.FIND_CAMERA.value)
    graph.add_edge(NodeName.FIND_CAMERA.value, NodeName.RETRIEVE_CLIP.value)
    graph.add_edge(NodeName.RETRIEVE_CLIP.value, NodeName.ANALYZE_CLIP.value)
    graph.add_edge(NodeName.ANALYZE_CLIP.value, NodeName.RETRIEVE_SOP.value)
    graph.add_edge(NodeName.RETRIEVE_SOP.value, NodeName.CORRELATE_EVIDENCE.value)
    graph.add_edge(NodeName.CORRELATE_EVIDENCE.value, NodeName.CLASSIFY_SEVERITY.value)
    graph.add_edge(NodeName.CLASSIFY_SEVERITY.value, NodeName.DRAFT_REPORT.value)
    graph.add_edge(NodeName.DRAFT_REPORT.value, NodeName.VALIDATE_REPORT.value)

    graph.add_conditional_edges(
        NodeName.VALIDATE_REPORT.value,
        after_validate,
        {
            NodeName.REVISE_REPORT.value: NodeName.REVISE_REPORT.value,
            NodeName.HUMAN_APPROVAL.value: NodeName.HUMAN_APPROVAL.value,
        },
    )
    graph.add_edge(NodeName.REVISE_REPORT.value, NodeName.VALIDATE_REPORT.value)

    graph.add_conditional_edges(
        NodeName.HUMAN_APPROVAL.value,
        _after_approval,
        {
            NodeName.CREATE_TICKET.value: NodeName.CREATE_TICKET.value,
            NodeName.REVISE_REPORT.value: NodeName.REVISE_REPORT.value,
            NodeName.FINALIZE.value: NodeName.FINALIZE.value,
        },
    )
    graph.add_edge(NodeName.CREATE_TICKET.value, NodeName.FINALIZE.value)
    graph.add_edge(NodeName.FINALIZE.value, END)

    return graph.compile(checkpointer=checkpointer)
