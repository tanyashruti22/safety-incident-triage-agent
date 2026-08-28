"""Unit coverage for the camera-fallback behavior in retrieve_clip -- spec's
"wrong camera" category: the initial (coarse, line-based) camera guess can be
wrong, and the node should recover by trying the other candidates before
reporting missing footage."""

from datetime import datetime

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.nodes.retrieve_clip import retrieve_clip
from safety_agent.agent.state import new_state
from safety_agent.llm.mock import MockLLMProvider
from safety_agent.models import TimeWindow
from safety_agent.tools.video.analyzers import MockVideoAnalyzer
from safety_agent.tools.video.fixtures import load_cameras
from safety_agent.tools.video.provider import VideoTool


def _cam(camera_id: str):
    return next(c for c in load_cameras() if c.camera_id == camera_id)


def _deps() -> AgentDependencies:
    return AgentDependencies(
        llm=MockLLMProvider(),
        video_tool=VideoTool(MockVideoAnalyzer()),
        sop_tool=None,  # type: ignore[arg-type]  -- not used by retrieve_clip
        session_factory=None,  # type: ignore[arg-type]  -- not used by retrieve_clip
        settings=None,  # type: ignore[arg-type]  -- not used by retrieve_clip
    )


async def test_falls_back_to_second_candidate_when_first_has_no_footage():
    """CAM-L4-A has no clip at 09:00; CAM-L4-B (the second candidate) does."""
    state = new_state(incident_id="INC-T", request="x" * 20, trace_id="t", run_id="r")
    state["selected_camera"] = _cam("CAM-L4-A")
    state["camera_candidates"] = [_cam("CAM-L4-A"), _cam("CAM-L4-B")]
    state["time_window"] = TimeWindow(
        start=datetime(2030, 1, 1, 9, 0), end=datetime(2030, 1, 1, 9, 5)
    )

    result = await retrieve_clip(state, _deps())

    assert result["video_clip"].available
    assert result["video_clip"].camera_id == "CAM-L4-B"
    assert result["selected_camera"].camera_id == "CAM-L4-B"


async def test_reports_missing_footage_only_after_exhausting_all_candidates():
    state = new_state(incident_id="INC-T", request="x" * 20, trace_id="t", run_id="r")
    state["selected_camera"] = _cam("CAM-L4-A")
    state["camera_candidates"] = [_cam("CAM-L4-A"), _cam("CAM-L4-B")]
    state["time_window"] = TimeWindow(
        start=datetime(2030, 1, 1, 3, 0), end=datetime(2030, 1, 1, 3, 5)
    )

    result = await retrieve_clip(state, _deps())

    assert not result["video_clip"].available
    assert "CAM-L4-A" in result["video_clip"].unavailable_reason
    assert "CAM-L4-B" in result["video_clip"].unavailable_reason


async def test_single_candidate_still_works_as_before():
    state = new_state(incident_id="INC-T", request="x" * 20, trace_id="t", run_id="r")
    state["selected_camera"] = _cam("CAM-L1-A")
    state["camera_candidates"] = [_cam("CAM-L1-A")]
    state["time_window"] = TimeWindow(
        start=datetime(2030, 1, 1, 8, 0), end=datetime(2030, 1, 1, 8, 5)
    )

    result = await retrieve_clip(state, _deps())

    assert result["video_clip"].available
    assert result["video_clip"].camera_id == "CAM-L1-A"
