from datetime import datetime

import pytest

from safety_agent.models import TimeWindow
from safety_agent.tools.video.analyzers import MockVideoAnalyzer
from safety_agent.tools.video.provider import VideoTool


@pytest.fixture
def video_tool():
    return VideoTool(MockVideoAnalyzer())


async def test_search_by_line_returns_matching_cameras(video_tool):
    cameras = await video_tool.search_camera_footage(line="Line 4", location=None)
    ids = {c.camera_id for c in cameras}
    assert ids == {"CAM-L4-A", "CAM-L4-B"}


async def test_search_unknown_line_returns_empty(video_tool):
    cameras = await video_tool.search_camera_footage(line="Line 99", location=None)
    assert cameras == []


async def test_retrieve_clip_matches_time_of_day_regardless_of_date(video_tool):
    cameras = await video_tool.search_camera_footage(line="Line 4", location=None)
    camera = next(c for c in cameras if c.camera_id == "CAM-L4-A")
    # Deliberately a different calendar date than the fixture's authored date.
    tw = TimeWindow(start=datetime(2030, 1, 1, 14, 30), end=datetime(2030, 1, 1, 14, 35))
    clip = await video_tool.retrieve_video_clip(camera=camera, time_window=tw)
    assert clip.available
    assert clip.clip_id == "CLIP-L4-001"


async def test_retrieve_clip_missing_footage(video_tool):
    cameras = await video_tool.search_camera_footage(line="Line 4", location=None)
    camera = next(c for c in cameras if c.camera_id == "CAM-L4-A")
    tw = TimeWindow(start=datetime(2030, 1, 1, 3, 0), end=datetime(2030, 1, 1, 3, 5))
    clip = await video_tool.retrieve_video_clip(camera=camera, time_window=tw)
    assert not clip.available
    assert clip.unavailable_reason


async def test_analyze_unavailable_clip_returns_no_observations(video_tool):
    cameras = await video_tool.search_camera_footage(line="Line 4", location=None)
    camera = next(c for c in cameras if c.camera_id == "CAM-L4-A")
    tw = TimeWindow(start=datetime(2030, 1, 1, 3, 0), end=datetime(2030, 1, 1, 3, 5))
    clip = await video_tool.retrieve_video_clip(camera=camera, time_window=tw)
    observations, usage, _ = await video_tool.analyze_video_clip(clip)
    assert observations == []


async def test_fault_plan_permanent_raises():
    from safety_agent.tools.errors import PermanentToolError

    video_tool = VideoTool(MockVideoAnalyzer(), fault_plan={"video_search": "permanent"})
    with pytest.raises(PermanentToolError):
        await video_tool.search_camera_footage(line="Line 4", location=None)


async def test_fault_plan_transient_recovers_after_retry():
    video_tool = VideoTool(MockVideoAnalyzer(), fault_plan={"video_search": "transient"})
    cameras = await video_tool.search_camera_footage(line="Line 4", location=None)
    assert len(cameras) == 2
