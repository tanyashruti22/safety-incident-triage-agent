"""Node: revise_report. Reuses draft_report's context-building so the model
sees the exact same grounded evidence, plus the specific validation
failures it must fix -- never invents new evidence to satisfy a check."""

from __future__ import annotations

from dataclasses import replace

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import accumulate_usage, record_timing
from safety_agent.agent.nodes.draft_report import _build_sections
from safety_agent.agent.prompts import load_prompt
from safety_agent.agent.schemas import ReportDraftOutput
from safety_agent.agent.state import IncidentState
from safety_agent.models.enums import NodeName
from safety_agent.utils.time import utcnow

PROMPT_VERSION = "report_reviser_v1"


async def revise_report(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    validation = state["validation_results"]
    previous_report = state["incident_report"]
    assert validation is not None, "revise_report requires validate_report to have run first"
    assert previous_report is not None, "revise_report requires draft_report to have run first"

    sections = _build_sections(state)
    sections = replace(sections, system_instructions=load_prompt(PROMPT_VERSION))
    sections.tool_data["previous_report"] = {
        "incident_summary": previous_report.incident_summary,
        "unknowns": previous_report.unknowns,
    }
    sections.tool_data["validation_failures"] = [
        {"check": r.check_name, "message": r.message} for r in validation.blocking_failures
    ]

    response = await deps.llm.structured_output(
        system=sections.build_system(),
        messages=sections.to_messages(),
        schema=ReportDraftOutput,
        max_tokens=4096,
    )
    draft = response.parsed

    revised = previous_report.model_copy(
        update={
            "incident_summary": draft.incident_summary,
            "observed_sequence_of_events": draft.observed_sequence_of_events,
            "relevant_sop": draft.relevant_sop,
            "sop_requirements": draft.sop_requirements,
            "deviation_from_sop": draft.deviation_from_sop,
            "potential_contributing_factors": draft.potential_contributing_factors,
            "confidence": draft.confidence,
            "unknowns": draft.unknowns,
            "recommended_follow_up": draft.recommended_follow_up,
            "revision": state.get("revision_count", 0) + 1,
            "prompt_version": PROMPT_VERSION,
        }
    )

    usage, cost = accumulate_usage(state, response.usage, response.model)
    return {
        "incident_report": revised,
        "revision_count": state.get("revision_count", 0) + 1,
        "token_usage": usage,
        "cost": cost,
        "timing": record_timing(state, NodeName.REVISE_REPORT, started_at),
        "prompt_versions": {**state.get("prompt_versions", {}), "revise_report": PROMPT_VERSION},
    }
