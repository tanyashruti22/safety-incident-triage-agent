"""Node 11: validate_report -- pure guardrail, no LLM call. A blocking
failure routes to revise_report (see graph.py's conditional edge) instead of
ever reaching a human reviewer with an ungrounded report."""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import record_timing
from safety_agent.agent.state import IncidentState
from safety_agent.guardrails.report_validation import validate_report as run_validation
from safety_agent.models import ValidationResult, ValidationResults
from safety_agent.models.enums import NodeName
from safety_agent.utils.time import utcnow


async def validate_report(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    report = state["incident_report"]
    assert report is not None, "validate_report requires draft_report to have run first"
    clip = state.get("video_clip")

    if deps.agent_version == "v0":
        # v0 baseline: no evidence-grounding validation at all -- every
        # report is accepted as-is. See docs/evaluation.md for the
        # hallucination-rate cost of skipping this guardrail.
        results = ValidationResults(
            results=[
                ValidationResult(
                    check_name="v0_no_validation",
                    passed=True,
                    message="v0 baseline: report-validation guardrail is disabled.",
                )
            ]
        )
    else:
        results = run_validation(
            report,
            video_available=bool(clip and clip.available),
            sop_available=bool(state.get("retrieved_sops")),
        )

    return {
        "validation_results": results,
        "timing": record_timing(state, NodeName.VALIDATE_REPORT, started_at),
    }
