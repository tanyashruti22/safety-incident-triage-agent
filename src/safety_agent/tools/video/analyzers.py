"""Video-clip analysis strategies.

MockVideoAnalyzer never looks at pixels -- it returns the scenario's authored
ground truth, so mock-mode runs stay free, instant, and perfectly
reproducible for CI/eval. GeminiVideoAnalyzer performs real Gemini multimodal
vision inference over the actual synthetic frame images (see
scripts/generate_fixture_clips.py) -- genuine AI analysis of real image
bytes, just not a live camera feed (none exists to connect to).
"""

from __future__ import annotations

from typing import Protocol
from uuid import uuid4

from safety_agent.agent.prompts import load_prompt
from safety_agent.agent.schemas import ClipObservations
from safety_agent.llm.protocol import LLMProvider
from safety_agent.llm.types import LLMMessage, PromptSections
from safety_agent.models import Observation, TokenUsage
from safety_agent.tools.video.fixtures import ClipFixture

VIDEO_ANALYST_PROMPT_VERSION = "observation_extractor_v1"


class VideoAnalyzer(Protocol):
    async def analyze(self, clip: ClipFixture) -> tuple[list[Observation], TokenUsage, str]: ...


class MockVideoAnalyzer:
    """Deterministic: returns the fixture's authored ground truth verbatim."""

    async def analyze(self, clip: ClipFixture) -> tuple[list[Observation], TokenUsage, str]:
        observations = [
            Observation(
                clip_id=clip.clip_id,
                description=o.description,
                confidence=o.confidence,
                timestamp_offset_seconds=o.timestamp_offset_seconds,
                tags=list(o.tags),
            )
            for o in clip.ground_truth
        ]
        return observations, TokenUsage(), VIDEO_ANALYST_PROMPT_VERSION


class GeminiVideoAnalyzer:
    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    async def analyze(self, clip: ClipFixture) -> tuple[list[Observation], TokenUsage, str]:
        frame_paths = clip.frame_paths
        if not frame_paths:
            return [], TokenUsage(), VIDEO_ANALYST_PROMPT_VERSION

        sections = PromptSections(
            system_instructions=load_prompt(VIDEO_ANALYST_PROMPT_VERSION),
            user_request=(
                f"Analyze clip {clip.clip_id} from camera {clip.camera_id}, "
                f"covering {clip.window.start.isoformat()} to {clip.window.end.isoformat()}. "
                f"{len(frame_paths)} sequential frames are attached in order."
            ),
        )
        message = LLMMessage(
            role="user", content=sections.build_user(), image_paths=tuple(frame_paths)
        )
        response = await self._llm.structured_output(
            system=sections.build_system(),
            messages=[message],
            schema=ClipObservations,
            max_tokens=3072,
        )
        observations = [
            Observation(
                observation_id=str(uuid4()),
                clip_id=clip.clip_id,
                description=o.description,
                confidence=o.confidence,
                timestamp_offset_seconds=o.timestamp_offset_seconds,
                tags=o.tags,
            )
            for o in response.parsed.observations
        ]
        return observations, response.usage, VIDEO_ANALYST_PROMPT_VERSION
