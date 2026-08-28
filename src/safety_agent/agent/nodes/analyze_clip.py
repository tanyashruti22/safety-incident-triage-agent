"""Node 4: analyze_video_clip. Delegates to VideoTool, which itself delegates
to a mock (deterministic ground truth) or real Gemini-vision analyzer
depending on LLM_PROVIDER -- this node doesn't know or care which."""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import accumulate_usage, append_error, record_timing
from safety_agent.agent.state import IncidentState
from safety_agent.models.enums import ErrorCategory, NodeName
from safety_agent.tools.errors import PermanentToolError, TransientToolError
from safety_agent.utils.time import utcnow


async def analyze_clip(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    clip = state.get("video_clip")

    if clip is None or not clip.available:
        return {
            "observations": [],
            "timing": record_timing(state, NodeName.ANALYZE_CLIP, started_at),
        }

    try:
        observations, usage, prompt_version = await deps.video_tool.analyze_video_clip(clip)
        errors = state.get("errors", [])
    except (TransientToolError, PermanentToolError) as e:
        observations, usage, prompt_version = [], None, "n/a"
        category = (
            ErrorCategory.TRANSIENT
            if isinstance(e, TransientToolError)
            else ErrorCategory.PERMANENT
        )
        errors = append_error(state, node=NodeName.ANALYZE_CLIP, category=category, message=str(e))

    result: dict = {
        "observations": observations,
        "errors": errors,
        "timing": record_timing(state, NodeName.ANALYZE_CLIP, started_at),
        "prompt_versions": {**state.get("prompt_versions", {}), "analyze_clip": prompt_version},
    }
    if usage is not None:
        result["token_usage"], result["cost"] = accumulate_usage(state, usage, deps.llm.model_name)
    return result
