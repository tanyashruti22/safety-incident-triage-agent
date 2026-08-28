"""Node 9: classify_severity. The LLM proposes a severity; the deterministic
guardrail in guardrails/severity.py has the final say -- see that module's
docstring for why."""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import accumulate_usage, record_timing
from safety_agent.agent.prompts import load_prompt
from safety_agent.agent.schemas import SeverityLLMOutput
from safety_agent.agent.state import IncidentState
from safety_agent.guardrails.severity import apply_severity_guardrail
from safety_agent.llm.types import PromptSections
from safety_agent.models import SeverityAssessment
from safety_agent.models.enums import NodeName
from safety_agent.observability import get_logger
from safety_agent.utils.time import utcnow

PROMPT_VERSION = "severity_classifier_v1"
SECOND_OPINION_PROMPT_VERSION = "severity_second_opinion_v1"
logger = get_logger(__name__)


def _severities_disagree(a, b) -> bool:  # noqa: ANN001 -- Severity, kept loose to avoid import cycle in signature
    return a != b


async def classify_severity(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    evidence = state.get("sop_evidence", [])

    evidence_payload = {
        "evidence": [
            {
                "source_type": e.source_type,
                "source_id": e.source_id,
                "quote_or_observation": e.quote_or_observation,
                "confidence": e.confidence,
            }
            for e in evidence
        ]
    }

    sections = PromptSections(
        system_instructions=load_prompt(PROMPT_VERSION),
        user_request=state["request"],
        tool_data=evidence_payload,
    )
    response = await deps.llm.structured_output(
        system=sections.build_system(), messages=sections.to_messages(), schema=SeverityLLMOutput
    )

    second_opinion = None
    second_opinion_usage = None
    if deps.agent_version != "v0":
        # A fresh, independently-worded call rates the same evidence again --
        # see models/report.py's SeverityAssessment docstring for why this
        # doesn't override the deterministic floor, only flags disagreement
        # for the human reviewer. Mock-mode runs are deterministic, so the
        # two opinions never actually diverge under LLM_PROVIDER=mock; this
        # is real machinery that becomes load-bearing with a real model.
        second_sections = PromptSections(
            system_instructions=load_prompt(SECOND_OPINION_PROMPT_VERSION),
            user_request=state["request"],
            tool_data=evidence_payload,
        )
        second_response = await deps.llm.structured_output(
            system=second_sections.build_system(),
            messages=second_sections.to_messages(),
            schema=SeverityLLMOutput,
        )
        second_opinion = second_response.parsed
        second_opinion_usage = second_response.usage

    if deps.agent_version == "v0":
        # v0 baseline: the deterministic severity guardrail is disabled --
        # whatever the model recommends ships as-is. See docs/evaluation.md
        # for how often that under-reports a hazard the guardrail would
        # have caught (the "incorrect severity temptation" golden cases).
        assessment = SeverityAssessment(
            llm_recommended_severity=response.parsed.recommended_severity,
            severity=response.parsed.recommended_severity,
            overridden=False,
            rationale=response.parsed.rationale,
            confidence=response.parsed.confidence,
            evidence_refs=evidence,
        )
    else:
        assessment = apply_severity_guardrail(
            llm_recommended=response.parsed.recommended_severity,
            rationale=response.parsed.rationale,
            confidence=response.parsed.confidence,
            evidence=evidence,
        )
    if assessment.overridden:
        logger.info(
            "severity_guardrail_overrode_llm",
            incident_id=state["incident_id"],
            trace_id=state.get("trace_id"),
            llm_recommended=assessment.llm_recommended_severity.value,
            final=assessment.severity.value,
            reason=assessment.override_reason,
        )

    if second_opinion is not None:
        disagreement = _severities_disagree(
            response.parsed.recommended_severity, second_opinion.recommended_severity
        )
        assessment = assessment.model_copy(
            update={
                "second_opinion_severity": second_opinion.recommended_severity,
                "second_opinion_rationale": second_opinion.rationale,
                "requires_second_review": disagreement,
            }
        )
        if disagreement:
            logger.warning(
                "severity_second_opinion_disagreement",
                incident_id=state["incident_id"],
                trace_id=state.get("trace_id"),
                first_opinion=response.parsed.recommended_severity.value,
                second_opinion=second_opinion.recommended_severity.value,
            )

    usage, cost = accumulate_usage(state, response.usage, response.model)
    if second_opinion_usage is not None:
        second_usage, second_cost = accumulate_usage(
            {"token_usage": usage, "cost": cost}, second_opinion_usage, response.model
        )
        usage, cost = second_usage, second_cost

    return {
        "severity": assessment,
        "token_usage": usage,
        "cost": cost,
        "timing": record_timing(state, NodeName.CLASSIFY_SEVERITY, started_at),
        "prompt_versions": {
            **state.get("prompt_versions", {}),
            "classify_severity": PROMPT_VERSION,
        },
    }
