"""Node 10: draft_report. Assembles the full IncidentReport, letting the LLM
contribute only the narrative fields (ReportDraftOutput) while every
business-critical field (IDs, severity, timestamps) is set directly from
state -- see agent/schemas.py docstring."""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import accumulate_usage, record_timing
from safety_agent.agent.prompts import load_prompt
from safety_agent.agent.schemas import ReportDraftOutput
from safety_agent.agent.state import IncidentState
from safety_agent.llm.types import PromptSections
from safety_agent.models import IncidentReport
from safety_agent.models.enums import NodeName, Severity
from safety_agent.utils.time import utcnow

PROMPT_VERSION = "report_generator_v1"


def _build_sections(state: IncidentState) -> PromptSections:
    metadata = state.get("incident_metadata")
    observations = state.get("observations", [])
    evidence = state.get("sop_evidence", [])
    sops = state.get("retrieved_sops", [])
    severity = state.get("severity")

    return PromptSections(
        system_instructions=load_prompt(PROMPT_VERSION),
        user_request=state["request"],
        tool_data={
            "metadata": {
                "location": metadata.location if metadata else None,
                "line": metadata.line if metadata else None,
                "approximate_time": metadata.approximate_time if metadata else None,
            },
            "observations": [
                {
                    "observation_id": o.observation_id,
                    "description": o.description,
                    "confidence": o.confidence,
                }
                for o in observations
            ],
            "evidence": [
                {
                    "source_type": e.source_type,
                    "source_id": e.source_id,
                    "quote_or_observation": e.quote_or_observation,
                    "confidence": e.confidence,
                }
                for e in evidence
            ],
            "deviation_from_sop": state.get("correlation_deviation"),
            "potential_contributing_factors": state.get("correlation_factors", []),
            "severity": severity.severity.value if severity else None,
        },
        retrieved_documents={
            "sop_documents": [
                {
                    "doc_id": s.doc_id,
                    "title": s.title,
                    "section": s.section,
                    "chunk_text": s.chunk_text,
                }
                for s in sops
            ]
        },
    )


async def draft_report(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    severity = state.get("severity")
    metadata = state.get("incident_metadata")
    clip = state.get("video_clip")

    sections = _build_sections(state)
    response = await deps.llm.structured_output(
        system=sections.build_system(),
        messages=sections.to_messages(),
        schema=ReportDraftOutput,
        max_tokens=4096,
    )
    draft = response.parsed

    report = IncidentReport(
        incident_id=state["incident_id"],
        date_time=metadata.reported_at if metadata else utcnow(),
        location=(metadata.location if metadata and metadata.location else "Unknown"),
        camera_id=clip.camera_id if clip and clip.available else None,
        incident_summary=draft.incident_summary,
        observed_sequence_of_events=draft.observed_sequence_of_events,
        relevant_sop=draft.relevant_sop,
        sop_requirements=draft.sop_requirements,
        deviation_from_sop=draft.deviation_from_sop,
        potential_contributing_factors=draft.potential_contributing_factors,
        severity=severity.severity if severity else Severity.MINOR,
        evidence=state.get("sop_evidence", []),
        confidence=draft.confidence,
        unknowns=draft.unknowns,
        recommended_follow_up=draft.recommended_follow_up,
        prompt_version=PROMPT_VERSION,
    )

    usage, cost = accumulate_usage(state, response.usage, response.model)
    return {
        "incident_report": report,
        "token_usage": usage,
        "cost": cost,
        "timing": record_timing(state, NodeName.DRAFT_REPORT, started_at),
        "prompt_versions": {**state.get("prompt_versions", {}), "draft_report": PROMPT_VERSION},
    }
