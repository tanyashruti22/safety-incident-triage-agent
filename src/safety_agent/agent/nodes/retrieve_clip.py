"""Node 3: retrieve_video_clip. Failures here are either a tool error
(transient/permanent, caught and recorded) or a genuine "no footage" result,
which is NOT an error -- it's evidence the report must later disclose as
unavailable rather than paper over.

Tries the primary selected camera first, then falls back through the other
candidates find_camera identified (see spec's "wrong camera" category) --
line-based camera selection is coarse, and a real site often has more than
one camera that could plausibly cover an incident. Only after every
candidate comes up empty does this report missing footage.
"""

from __future__ import annotations

from datetime import timedelta

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.node_utils import append_error, record_timing
from safety_agent.agent.state import IncidentState
from safety_agent.models import Camera, TimeWindow, VideoClip
from safety_agent.models.enums import ErrorCategory, NodeName
from safety_agent.tools.errors import PermanentToolError, TransientToolError
from safety_agent.utils.time import utcnow


def _candidate_order(state: IncidentState) -> list[Camera]:
    primary = state.get("selected_camera")
    candidates = state.get("camera_candidates") or []
    ordered = [primary] if primary else []
    ordered += [c for c in candidates if not primary or c.camera_id != primary.camera_id]
    return ordered


async def retrieve_clip(state: IncidentState, deps: AgentDependencies) -> dict:
    started_at = utcnow()
    cameras = _candidate_order(state)
    time_window = state.get("time_window")

    if not cameras or time_window is None:
        clip = VideoClip(
            clip_id="NOCLIP-unresolved",
            camera_id="unknown",
            time_window=time_window
            or TimeWindow(start=started_at, end=started_at + timedelta(seconds=1)),
            available=False,
            unavailable_reason=(
                "No camera or time window could be resolved from the incident request."
            ),
        )
        return {
            "video_clip": clip,
            "timing": record_timing(state, NodeName.RETRIEVE_CLIP, started_at),
        }

    errors = state.get("errors", [])
    tried: list[str] = []
    best_clip: VideoClip | None = None
    chosen_camera = cameras[0]

    for camera in cameras:
        try:
            candidate_clip = await deps.video_tool.retrieve_video_clip(
                camera=camera, time_window=time_window
            )
        except (TransientToolError, PermanentToolError) as e:
            category = (
                ErrorCategory.TRANSIENT
                if isinstance(e, TransientToolError)
                else ErrorCategory.PERMANENT
            )
            errors = append_error(
                state, node=NodeName.RETRIEVE_CLIP, category=category, message=str(e)
            )
            continue

        tried.append(camera.camera_id)
        best_clip, chosen_camera = candidate_clip, camera
        if candidate_clip.available:
            break  # found real footage -- stop trying further cameras

    if best_clip is None:
        best_clip = VideoClip(
            clip_id="NOCLIP-tool-error",
            camera_id=cameras[0].camera_id,
            time_window=time_window,
            available=False,
            unavailable_reason="Video retrieval failed for every candidate camera.",
        )
    elif not best_clip.available and len(tried) > 1:
        best_clip = best_clip.model_copy(
            update={
                "unavailable_reason": (
                    f"{best_clip.unavailable_reason} "
                    f"(checked {len(tried)} candidate camera(s): {', '.join(tried)})"
                )
            }
        )

    return {
        "video_clip": best_clip,
        "selected_camera": chosen_camera,
        "errors": errors,
        "timing": record_timing(state, NodeName.RETRIEVE_CLIP, started_at),
    }
