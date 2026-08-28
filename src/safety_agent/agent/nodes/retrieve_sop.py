"""Node 5+6: search_sops / retrieve relevant SOP sections. Query is built
from parsed keywords plus observation text so retrieval reflects what was
actually seen, not just the raw request."""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import append_error, record_timing
from safety_agent.agent.state import IncidentState
from safety_agent.models.enums import ErrorCategory, NodeName
from safety_agent.tools.errors import PermanentToolError, TransientToolError
from safety_agent.utils.time import utcnow

_TOP_K = 5


def _build_query(state: IncidentState) -> str:
    """Deliberately excludes the raw request's task-instruction boilerplate
    ("review the footage, prepare a ticket...") -- with a small offline
    embedding space that generic phrasing dilutes the signal and can even
    outweigh the actual hazard terms. Keywords/observations/tags are what
    was actually seen, so they drive retrieval."""
    metadata = state.get("incident_metadata")
    observations = state.get("observations", [])
    parts: list[str] = []
    if metadata:
        parts.extend(metadata.keywords)
    parts.extend(o.description for o in observations)
    parts.extend(tag.replace("_", " ") for o in observations for tag in o.tags)
    return " ".join(parts) or state["request"]


async def retrieve_sop(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    query = _build_query(state)

    # v2 adds hybrid (dense + lexical) SOP retrieval; v0/v1 use dense-only
    # ranking -- this is the "improved retrieval" half of the v2 iteration
    # documented in docs/evaluation.md.
    use_hybrid = deps.agent_version != "v0" and deps.agent_version != "v1"
    try:
        sops = await deps.sop_tool.search_sops(query, k=_TOP_K, hybrid=use_hybrid)
        errors = state.get("errors", [])
    except (TransientToolError, PermanentToolError) as e:
        sops = []
        category = (
            ErrorCategory.TRANSIENT
            if isinstance(e, TransientToolError)
            else ErrorCategory.PERMANENT
        )
        errors = append_error(state, node=NodeName.RETRIEVE_SOP, category=category, message=str(e))

    return {
        "retrieved_sops": sops,
        "errors": errors,
        "timing": record_timing(state, NodeName.RETRIEVE_SOP, started_at),
    }
