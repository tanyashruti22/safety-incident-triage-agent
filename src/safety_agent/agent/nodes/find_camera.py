"""Node 2: identify candidate cameras and a time window for the incident.

Deliberately not an LLM call: camera selection is a deterministic lookup
against the (parsed) line/location, so it is fully auditable and never
"hallucinates" a camera that doesn't exist. If parsing found no usable
line/location, camera_candidates stays empty and downstream nodes must
handle that as missing evidence, never invent a camera.
"""

from __future__ import annotations

from datetime import timedelta

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import append_error, record_timing
from safety_agent.agent.state import IncidentState
from safety_agent.models import TimeWindow
from safety_agent.models.enums import ErrorCategory, NodeName
from safety_agent.tools.errors import PermanentToolError, TransientToolError
from safety_agent.utils.time import utcnow

_WINDOW_PAD_MINUTES = 5


def _parse_time_window(metadata) -> TimeWindow | None:
    if not metadata or not metadata.approximate_time:
        return None
    try:
        hour, minute = (int(p) for p in metadata.approximate_time.split(":"))
    except ValueError:
        return None
    anchor = metadata.reported_at.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return TimeWindow(
        start=anchor - timedelta(minutes=_WINDOW_PAD_MINUTES),
        end=anchor + timedelta(minutes=_WINDOW_PAD_MINUTES),
    )


async def find_camera(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    metadata = state.get("incident_metadata")

    try:
        cameras = await deps.video_tool.search_camera_footage(
            line=metadata.line if metadata else None,
            location=metadata.location if metadata else None,
        )
        errors = state.get("errors", [])
    except (TransientToolError, PermanentToolError) as e:
        cameras = []
        category = (
            ErrorCategory.TRANSIENT
            if isinstance(e, TransientToolError)
            else ErrorCategory.PERMANENT
        )
        errors = append_error(state, node=NodeName.FIND_CAMERA, category=category, message=str(e))

    time_window = _parse_time_window(metadata)

    return {
        "camera_candidates": cameras,
        "selected_camera": cameras[0] if cameras else None,
        "time_window": time_window,
        "errors": errors,
        "timing": record_timing(state, NodeName.FIND_CAMERA, started_at),
    }
