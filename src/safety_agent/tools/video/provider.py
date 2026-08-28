"""VideoTool: search_camera_footage / retrieve_video_clip / analyze_video_clip.

Camera and clip lookup is always fixture-based -- there is no real camera
system to plug in here (see spec: "do not require proprietary camera
infrastructure"). Only analyze_video_clip's *reasoning* is swappable between
a deterministic mock and real Gemini vision (see analyzers.py). A real
camera backend could be added later purely by replacing this class's data
source while keeping the same method signatures.
"""

from __future__ import annotations

from safety_agent.models import Camera, Observation, TimeWindow, TokenUsage, VideoClip
from safety_agent.tools.errors import PermanentToolError, TransientToolError
from safety_agent.tools.retry import with_retry
from safety_agent.tools.video.analyzers import VideoAnalyzer
from safety_agent.tools.video.fixtures import ClipFixture, load_cameras, load_clips


class VideoTool:
    def __init__(
        self, analyzer: VideoAnalyzer, *, fault_plan: dict[str, str] | None = None
    ) -> None:
        self._analyzer = analyzer
        self._fault_plan = fault_plan or {}
        self._fault_used: set[str] = set()
        self._clips_by_id: dict[str, ClipFixture] = {c.clip_id: c for c in load_clips()}

        self.search_camera_footage = with_retry(self._search_camera_footage)
        self.retrieve_video_clip = with_retry(self._retrieve_video_clip)

    def _check_fault(self, key: str) -> None:
        plan = self._fault_plan.get(key)
        if plan == "permanent":
            raise PermanentToolError(f"{key} is permanently unavailable (simulated)", tool=key)
        if plan == "transient" and key not in self._fault_used:
            self._fault_used.add(key)
            raise TransientToolError(f"{key} timed out (simulated transient failure)", tool=key)

    async def _search_camera_footage(
        self, *, line: str | None, location: str | None
    ) -> list[Camera]:
        self._check_fault("video_search")
        cameras = [c for c in load_cameras() if c.active]

        # Location is tried first because it's the more specific signal (e.g.
        # "Line 4, loading dock" narrows to one camera where "Line 4" alone
        # would match every camera on that line) -- see spec's "wrong camera"
        # eval category for what happens when only the coarse line is known.
        if location:
            matches = [c for c in cameras if location.lower() in c.location.lower()]
            if matches:
                return matches
        if line:
            matches = [c for c in cameras if c.line and c.line.lower() == line.lower()]
            if matches:
                return matches
        return []

    async def _retrieve_video_clip(self, *, camera: Camera, time_window: TimeWindow) -> VideoClip:
        self._check_fault("video_retrieve")
        # Match by time-of-day, not calendar date: fixture clips carry fixed
        # historical dates (so they're stable, reviewable, committed JSON),
        # while a real incident request's time window is anchored to "today".
        # A real camera backend would instead query an actual archive by
        # absolute timestamp; this fixture backend simulates "footage
        # typically available at this time of day on this camera".
        req_start = time_window.start.hour * 60 + time_window.start.minute
        req_end = time_window.end.hour * 60 + time_window.end.minute
        candidates = []
        for c in self._clips_by_id.values():
            if c.camera_id != camera.camera_id:
                continue
            clip_start = c.window.start.hour * 60 + c.window.start.minute
            clip_end = c.window.end.hour * 60 + c.window.end.minute
            if clip_start <= req_end and clip_end >= req_start:
                candidates.append(c)
        if not candidates:
            return VideoClip(
                clip_id=f"NOCLIP-{camera.camera_id}",
                camera_id=camera.camera_id,
                time_window=time_window,
                frame_paths=[],
                available=False,
                unavailable_reason="No recording found for this camera and time window.",
            )

        fixture = candidates[0]
        return VideoClip(
            clip_id=fixture.clip_id,
            camera_id=fixture.camera_id,
            time_window=fixture.window,
            frame_paths=fixture.frame_paths,
            preview_gif_path=fixture.preview_gif_path,
            available=fixture.available,
            unavailable_reason=fixture.unavailable_reason,
        )

    async def analyze_video_clip(
        self, clip: VideoClip
    ) -> tuple[list[Observation], TokenUsage, str]:
        self._check_fault("video_analyze")
        if not clip.available:
            return [], TokenUsage(), "n/a"
        fixture = self._clips_by_id.get(clip.clip_id)
        if fixture is None:
            return [], TokenUsage(), "n/a"
        return await self._analyzer.analyze(fixture)
