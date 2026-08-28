from __future__ import annotations

import re
from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from safety_agent.models.common import TimeWindow
from safety_agent.utils.time import utcnow

_LINE_PATTERN = re.compile(r"line\s*(\d+)", re.IGNORECASE)
_TIME_PATTERN = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")


class IncidentMetadata(BaseModel):
    """Parsed, structured facts extracted from the free-text incident request.

    Anything not confidently extractable from the request is left None rather
    than guessed -- downstream nodes treat missing metadata as a reason to
    search broadly or report UNKNOWN, never to fabricate a value.
    """

    incident_id: str = Field(default_factory=lambda: f"INC-{uuid4().hex[:8].upper()}")
    raw_request: str
    location: str | None = None
    line: str | None = None
    approximate_time: str | None = None
    reported_at: datetime = Field(default_factory=utcnow)
    reporter: str | None = None
    keywords: list[str] = Field(default_factory=list)

    @field_validator("raw_request")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("raw_request must not be empty")
        return v.strip()


class Camera(BaseModel):
    camera_id: str
    name: str
    location: str
    line: str | None = None
    active: bool = True


class VideoClip(BaseModel):
    clip_id: str
    camera_id: str
    time_window: TimeWindow
    frame_paths: list[str] = Field(default_factory=list)
    preview_gif_path: str | None = None
    retrieved_at: datetime = Field(default_factory=utcnow)
    available: bool = True
    unavailable_reason: str | None = None


class Observation(BaseModel):
    """A single fact extracted from a video clip -- always traceable to a clip_id."""

    observation_id: str = Field(default_factory=lambda: str(uuid4()))
    clip_id: str
    description: str
    confidence: float = Field(ge=0, le=1)
    timestamp_offset_seconds: float | None = None
    tags: list[str] = Field(default_factory=list)
