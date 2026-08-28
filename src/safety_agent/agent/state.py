"""The single source of truth for what flows through the graph.

A plain TypedDict (not a class with methods) by design: LangGraph diffs and
checkpoints this dict on every node transition, so it must stay a transparent,
serializable data structure. Business logic belongs in nodes/guardrails, never
on the state object itself.
"""

from __future__ import annotations

from typing import TypedDict

from safety_agent.models import (
    AgentError,
    ApprovalStatus,
    Camera,
    CostMetrics,
    Evidence,
    IncidentMetadata,
    IncidentReport,
    Observation,
    SeverityAssessment,
    SOPDocument,
    Ticket,
    TimeWindow,
    TimingMetrics,
    TokenUsage,
    ValidationResults,
    VideoClip,
)


class IncidentState(TypedDict, total=False):
    incident_id: str
    request: str

    incident_metadata: IncidentMetadata | None
    camera_candidates: list[Camera]
    selected_camera: Camera | None
    time_window: TimeWindow | None
    video_clip: VideoClip | None
    observations: list[Observation]

    retrieved_sops: list[SOPDocument]
    sop_evidence: list[Evidence]
    correlation_deviation: str | None
    correlation_factors: list[str]

    severity: SeverityAssessment | None
    incident_report: IncidentReport | None
    validation_results: ValidationResults | None
    revision_count: int

    approval_status: ApprovalStatus
    approval_feedback: str | None

    ticket: Ticket | None

    errors: list[AgentError]
    trace_id: str
    run_id: str
    token_usage: TokenUsage
    cost: CostMetrics
    timing: TimingMetrics
    prompt_versions: dict[str, str]


def new_state(*, incident_id: str, request: str, trace_id: str, run_id: str) -> IncidentState:
    return IncidentState(
        incident_id=incident_id,
        request=request,
        incident_metadata=None,
        camera_candidates=[],
        selected_camera=None,
        time_window=None,
        video_clip=None,
        observations=[],
        retrieved_sops=[],
        sop_evidence=[],
        correlation_deviation=None,
        correlation_factors=[],
        severity=None,
        incident_report=None,
        validation_results=None,
        revision_count=0,
        approval_status=ApprovalStatus.PENDING,
        approval_feedback=None,
        ticket=None,
        errors=[],
        trace_id=trace_id,
        run_id=run_id,
        token_usage=TokenUsage(),
        cost=CostMetrics(),
        timing=TimingMetrics(),
        prompt_versions={},
    )
