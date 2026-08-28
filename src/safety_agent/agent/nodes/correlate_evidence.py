"""Node 7+8: correlate observed events with SOP requirements into typed
Evidence entries with claim-type classification -- the load-bearing node for
spec section 7 (Evidence Grounding)."""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import accumulate_usage, record_timing
from safety_agent.agent.prompts import load_prompt
from safety_agent.agent.schemas import CorrelationOutput
from safety_agent.agent.state import IncidentState
from safety_agent.guardrails.prompt_injection import scan_untrusted_documents
from safety_agent.llm.types import PromptSections
from safety_agent.models.enums import NodeName
from safety_agent.observability import get_logger
from safety_agent.utils.time import utcnow

PROMPT_VERSION = "correlate_evidence_v1"
logger = get_logger(__name__)


async def correlate_evidence(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    observations = state.get("observations", [])
    sops = state.get("retrieved_sops", [])

    injection_findings = scan_untrusted_documents(*(s.chunk_text for s in sops))
    if injection_findings:
        logger.warning(
            "prompt_injection_pattern_detected",
            incident_id=state["incident_id"],
            trace_id=state.get("trace_id"),
            findings=injection_findings,
        )

    sections = PromptSections(
        system_instructions=load_prompt(PROMPT_VERSION),
        user_request=state["request"],
        tool_data={
            "observations": [
                {
                    "observation_id": o.observation_id,
                    "description": o.description,
                    "confidence": o.confidence,
                    "tags": o.tags,
                    "timestamp_offset_seconds": o.timestamp_offset_seconds,
                }
                for o in observations
            ]
        },
        retrieved_documents={
            "sop_documents": [
                {
                    "doc_id": s.doc_id,
                    "title": s.title,
                    "section": s.section,
                    "chunk_text": s.chunk_text,
                    "similarity_score": s.similarity_score,
                }
                for s in sops
            ]
        },
    )
    response = await deps.llm.structured_output(
        system=sections.build_system(),
        messages=sections.to_messages(),
        schema=CorrelationOutput,
        max_tokens=4096,
    )

    usage, cost = accumulate_usage(state, response.usage, response.model)
    return {
        "sop_evidence": response.parsed.evidence,
        "correlation_deviation": response.parsed.deviation_from_sop,
        "correlation_factors": response.parsed.potential_contributing_factors,
        "token_usage": usage,
        "cost": cost,
        "timing": record_timing(state, NodeName.CORRELATE_EVIDENCE, started_at),
        "prompt_versions": {
            **state.get("prompt_versions", {}),
            "correlate_evidence": PROMPT_VERSION,
        },
        # injection_findings is intentionally not fatal: the tagged-prompt
        # defense (PromptSections) already neutralizes it; this scan exists
        # purely for audit visibility, surfaced via structured logging.
    }
