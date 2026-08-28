from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from safety_agent.models import Camera, Observation, TimeWindow

FIXTURES_DIR = Path(__file__).resolve().parents[4] / "fixtures" / "video"


@dataclass(frozen=True)
class ClipFixture:
    clip_id: str
    camera_id: str
    window: TimeWindow
    scenario: str
    available: bool
    unavailable_reason: str | None
    ground_truth: tuple[Observation, ...] = field(default_factory=tuple)

    @property
    def frame_paths(self) -> list[str]:
        clip_dir = FIXTURES_DIR / "clips" / self.clip_id
        if not clip_dir.exists():
            return []
        return sorted(str(p) for p in clip_dir.glob("frame_*.jpg"))

    @property
    def preview_gif_path(self) -> str | None:
        path = FIXTURES_DIR / "clips" / self.clip_id / "preview.gif"
        return str(path) if path.exists() else None


@lru_cache
def load_cameras() -> list[Camera]:
    data = json.loads((FIXTURES_DIR / "cameras.json").read_text(encoding="utf-8"))
    return [Camera.model_validate(c) for c in data]


@lru_cache
def load_clips() -> list[ClipFixture]:
    data = json.loads((FIXTURES_DIR / "clips.json").read_text(encoding="utf-8"))
    clips = []
    for c in data:
        ground_truth = tuple(
            Observation(
                clip_id=c["clip_id"],
                description=obs["description"],
                confidence=obs["confidence"],
                timestamp_offset_seconds=obs.get("timestamp_offset_seconds"),
                tags=obs.get("tags", []),
            )
            for obs in c.get("ground_truth", [])
        )
        clips.append(
            ClipFixture(
                clip_id=c["clip_id"],
                camera_id=c["camera_id"],
                window=TimeWindow(
                    start=datetime.fromisoformat(c["start"]), end=datetime.fromisoformat(c["end"])
                ),
                scenario=c["scenario"],
                available=c.get("available", True),
                unavailable_reason=c.get("unavailable_reason"),
                ground_truth=ground_truth,
            )
        )
    return clips
