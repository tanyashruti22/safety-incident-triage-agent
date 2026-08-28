"""Photo/voice intake -- spec's "let a worker report without typing a
paragraph" extension. Under the mock provider there is no real offline
vision/speech model, so this locks in the honest-placeholder behavior
(never a fabricated transcription/description) and the text-combination
logic; the real Gemini multimodal path is exercised manually (see
docs/evaluation.md's "Real-provider verification" section)."""

from __future__ import annotations

import pytest

from safety_agent.intake.media import build_incident_request, describe_photo, transcribe_voice
from safety_agent.llm.mock import MockLLMProvider


@pytest.fixture
def llm():
    return MockLLMProvider()


async def test_describe_photo_is_honest_about_offline_limits(llm, tmp_path):
    image = tmp_path / "spill.jpg"
    image.write_bytes(b"not a real jpeg, just bytes for the path to exist")

    text, usage = await describe_photo(llm, image_path=str(image))

    assert "spill.jpg" in text
    assert "unavailable offline" in text
    assert usage.input_tokens >= 0


async def test_transcribe_voice_is_honest_about_offline_limits(llm, tmp_path):
    audio = tmp_path / "note.wav"
    audio.write_bytes(b"not real audio, just bytes for the path to exist")

    text, usage = await transcribe_voice(llm, audio_path=str(audio))

    assert "note.wav" in text
    assert "unavailable offline" in text


async def test_build_incident_request_requires_at_least_one_input(llm):
    with pytest.raises(ValueError):
        await build_incident_request(llm)


async def test_build_incident_request_combines_all_sources_in_order(llm, tmp_path):
    photo = tmp_path / "hazard.jpg"
    photo.write_bytes(b"x")
    audio = tmp_path / "report.wav"
    audio.write_bytes(b"x")

    combined, usage = await build_incident_request(
        llm,
        text="Worker flagged a concern on Line 2.",
        photo_path=str(photo),
        voice_path=str(audio),
    )

    assert combined.index("[Voice note transcript]") < combined.index("[Photo description]")
    assert combined.index("[Photo description]") < combined.index("Worker flagged a concern")
    assert usage.input_tokens >= 0


async def test_build_incident_request_text_only_skips_media_calls(llm):
    combined, usage = await build_incident_request(llm, text="Just a plain report.")
    assert combined == "Just a plain report."
