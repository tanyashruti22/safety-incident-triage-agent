"""Node 1: parse the free-text request into structured IncidentMetadata.

Why this node exists: every downstream node (camera search, SOP search,
severity) needs structured fields (line, time, keywords), not raw prose.
Doing this once, up front, with a guardrail on the input, keeps the rest of
the graph working against typed data.
"""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import accumulate_usage, append_error, record_timing
from safety_agent.agent.prompts import load_prompt
from safety_agent.agent.schemas import ParsedIncidentFields
from safety_agent.agent.state import IncidentState
from safety_agent.guardrails.input_validation import (
    InvalidIncidentRequestError,
    validate_incident_request,
)
from safety_agent.llm.types import PromptSections
from safety_agent.models import IncidentMetadata
from safety_agent.models.enums import ErrorCategory, NodeName
from safety_agent.utils.time import utcnow

PROMPT_VERSION = "incident_parser_v1"


async def parse_incident(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    request = state["request"]

    try:
        validate_incident_request(request)
    except InvalidIncidentRequestError as e:
        return {
            "errors": append_error(
                state,
                node=NodeName.PARSE_INCIDENT,
                category=ErrorCategory.VALIDATION,
                message=str(e),
            ),
            "timing": record_timing(state, NodeName.PARSE_INCIDENT, started_at),
        }

    sections = PromptSections(system_instructions=load_prompt(PROMPT_VERSION), user_request=request)
    response = await deps.llm.structured_output(
        system=sections.build_system(), messages=sections.to_messages(), schema=ParsedIncidentFields
    )

    metadata = IncidentMetadata(
        incident_id=state["incident_id"],
        raw_request=request,
        location=response.parsed.location,
        line=response.parsed.line,
        approximate_time=response.parsed.approximate_time,
        keywords=response.parsed.keywords,
    )

    usage, cost = accumulate_usage(state, response.usage, response.model)
    return {
        "incident_metadata": metadata,
        "token_usage": usage,
        "cost": cost,
        "timing": record_timing(state, NodeName.PARSE_INCIDENT, started_at),
        "prompt_versions": {**state.get("prompt_versions", {}), "parse_incident": PROMPT_VERSION},
    }
