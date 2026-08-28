from __future__ import annotations

from safety_agent.config import Settings
from safety_agent.llm.protocol import LLMProvider
from safety_agent.tools.video.analyzers import GeminiVideoAnalyzer, MockVideoAnalyzer, VideoAnalyzer
from safety_agent.tools.video.provider import VideoTool


def build_video_tool(
    settings: Settings, llm: LLMProvider, *, fault_plan: dict[str, str] | None = None
) -> VideoTool:
    analyzer: VideoAnalyzer
    if settings.llm_provider == "gemini":
        analyzer = GeminiVideoAnalyzer(llm)
    else:
        analyzer = MockVideoAnalyzer()
    return VideoTool(analyzer, fault_plan=fault_plan)
