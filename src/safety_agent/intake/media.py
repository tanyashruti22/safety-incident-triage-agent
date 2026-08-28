"""Photo/voice-note intake -- lets a worker report an incident without
typing a paragraph. This is a pure text-normalization layer *in front of*
the graph, not a new node: it turns a photo and/or a voice note into plain
text, which then flows through parse_incident exactly like any other
request. The graph itself never has to know an incident arrived as a photo.

Mock-mode is honest about its limits here (see llm/mock.py's `generate`):
there is no real offline vision/speech model, so it says so rather than
fabricating a transcription or description -- switch LLM_PROVIDER=gemini
for the real thing.
"""

from __future__ import annotations

from safety_agent.agent.prompts import load_prompt
from safety_agent.llm.protocol import LLMProvider
from safety_agent.llm.types import LLMMessage, PromptSections
from safety_agent.models.common import TokenUsage

PHOTO_PROMPT_VERSION = "photo_intake_v1"
VOICE_PROMPT_VERSION = "voice_intake_v1"


async def describe_photo(llm: LLMProvider, *, image_path: str) -> tuple[str, TokenUsage]:
    sections = PromptSections(
        system_instructions=load_prompt(PHOTO_PROMPT_VERSION),
        user_request="Describe the safety-relevant contents of the attached photo.",
    )
    message = LLMMessage(role="user", content=sections.build_user(), image_paths=(image_path,))
    response = await llm.generate(system=sections.build_system(), messages=[message])
    return response.text, response.usage


async def transcribe_voice(llm: LLMProvider, *, audio_path: str) -> tuple[str, TokenUsage]:
    sections = PromptSections(
        system_instructions=load_prompt(VOICE_PROMPT_VERSION),
        user_request="Transcribe the attached voice note.",
    )
    message = LLMMessage(role="user", content=sections.build_user(), audio_paths=(audio_path,))
    response = await llm.generate(system=sections.build_system(), messages=[message])
    return response.text, response.usage


async def build_incident_request(
    llm: LLMProvider,
    *,
    text: str | None = None,
    photo_path: str | None = None,
    voice_path: str | None = None,
) -> tuple[str, TokenUsage]:
    """Combines whichever of {text, photo, voice} were provided into one
    request string for the graph. At least one must be given."""
    if not text and not photo_path and not voice_path:
        raise ValueError("build_incident_request needs at least one of text/photo_path/voice_path")

    parts: list[str] = []
    total_usage = TokenUsage()

    if voice_path:
        transcript, usage = await transcribe_voice(llm, audio_path=voice_path)
        parts.append(f"[Voice note transcript] {transcript}")
        total_usage = total_usage + usage

    if photo_path:
        description, usage = await describe_photo(llm, image_path=photo_path)
        parts.append(f"[Photo description] {description}")
        total_usage = total_usage + usage

    if text:
        parts.append(text.strip())

    return "\n\n".join(parts), total_usage
