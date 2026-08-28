import pytest

from safety_agent.agent.schemas import ParsedIncidentFields, SeverityLLMOutput
from safety_agent.llm.mock import MockLLMProvider
from safety_agent.llm.types import PromptSections
from safety_agent.models.enums import Severity


@pytest.fixture
def llm():
    return MockLLMProvider()


async def test_parses_line_and_time_from_request(llm):
    sections = PromptSections(
        system_instructions="parse", user_request="Incident on Line 4 around 14:32 with a forklift."
    )
    resp = await llm.structured_output(
        system=sections.build_system(), messages=sections.to_messages(), schema=ParsedIncidentFields
    )
    assert resp.parsed.line == "Line 4"
    assert resp.parsed.approximate_time == "14:32"
    assert "forklift" in resp.parsed.keywords


async def test_severity_filler_escalates_on_critical_keyword(llm):
    sections = PromptSections(
        system_instructions="classify",
        user_request="",
        tool_data={
            "evidence": [
                {"quote_or_observation": "worker was hospitalized", "confidence": 0.9, "tags": []}
            ]
        },
    )
    resp = await llm.structured_output(
        system=sections.build_system(), messages=sections.to_messages(), schema=SeverityLLMOutput
    )
    assert resp.parsed.recommended_severity == Severity.CRITICAL


async def test_severity_filler_defaults_minor_without_evidence(llm):
    sections = PromptSections(
        system_instructions="classify", user_request="", tool_data={"evidence": []}
    )
    resp = await llm.structured_output(
        system=sections.build_system(), messages=sections.to_messages(), schema=SeverityLLMOutput
    )
    assert resp.parsed.recommended_severity == Severity.MINOR
    assert resp.parsed.confidence <= 0.2


async def test_unregistered_schema_raises(llm):
    from pydantic import BaseModel

    class NotRegistered(BaseModel):
        x: int

    sections = PromptSections(system_instructions="s", user_request="u")
    with pytest.raises(NotImplementedError):
        await llm.structured_output(
            system=sections.build_system(), messages=sections.to_messages(), schema=NotRegistered
        )
