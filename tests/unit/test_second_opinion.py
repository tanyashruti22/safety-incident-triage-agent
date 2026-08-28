"""Unit coverage for the second-opinion severity check -- two independent
LLM calls rate the same evidence; disagreement flags the case for closer
human review without changing the deterministic guardrail's outcome."""

from __future__ import annotations

from safety_agent.agent.deps import AgentDependencies
from safety_agent.agent.nodes.classify_severity import classify_severity
from safety_agent.agent.state import new_state
from safety_agent.llm.types import StructuredLLMResponse
from safety_agent.models import Evidence
from safety_agent.models.common import TokenUsage
from safety_agent.models.enums import ClaimType, Severity


class _AlternatingLLM:
    """Returns `first` on the first structured_output call, `second` on the
    second -- simulates two independently-worded calls landing on different
    answers, which the mock provider (deterministic) never does on its own.
    """

    model_name = "fake-alternating"

    def __init__(self, first: Severity, second: Severity) -> None:
        self._answers = [first, second]
        self._call = 0

    async def generate(self, **kwargs):  # pragma: no cover - unused here
        raise NotImplementedError

    async def structured_output(self, *, schema, **kwargs):
        severity = self._answers[self._call]
        self._call += 1
        parsed = schema(recommended_severity=severity, rationale="fake", confidence=0.7)
        return StructuredLLMResponse(
            parsed=parsed,
            usage=TokenUsage(input_tokens=10, output_tokens=5),
            model=self.model_name,
            raw_text="",
        )


def _deps(llm) -> AgentDependencies:
    return AgentDependencies(
        llm=llm,
        video_tool=None,  # type: ignore[arg-type]
        sop_tool=None,  # type: ignore[arg-type]
        session_factory=None,  # type: ignore[arg-type]
        settings=None,  # type: ignore[arg-type]
        agent_version="v2",
    )


async def test_agreeing_opinions_do_not_flag_review():
    state = new_state(incident_id="INC-T", request="x" * 20, trace_id="t", run_id="r")
    state["sop_evidence"] = [
        Evidence(
            source_type="video",
            source_id="o1",
            quote_or_observation="minor thing",
            confidence=0.5,
            claim_type=ClaimType.OBSERVED_FACT,
        )
    ]
    llm = _AlternatingLLM(Severity.MINOR, Severity.MINOR)

    result = await classify_severity(state, _deps(llm))

    assert result["severity"].requires_second_review is False
    assert result["severity"].second_opinion_severity == Severity.MINOR


async def test_disagreeing_opinions_flag_review_without_changing_outcome():
    state = new_state(incident_id="INC-T", request="x" * 20, trace_id="t", run_id="r")
    state["sop_evidence"] = [
        Evidence(
            source_type="video",
            source_id="o1",
            quote_or_observation="ambiguous situation",
            confidence=0.5,
            claim_type=ClaimType.OBSERVED_FACT,
        )
    ]
    llm = _AlternatingLLM(Severity.MINOR, Severity.SERIOUS)

    result = await classify_severity(state, _deps(llm))

    assessment = result["severity"]
    assert assessment.requires_second_review is True
    assert assessment.second_opinion_severity == Severity.SERIOUS
    # The deterministic guardrail (not the second opinion) still decides the
    # actual outcome -- no hazard keyword/tag here, so it stays at the first
    # opinion's floor rather than jumping to the second opinion's severity.
    assert assessment.severity == Severity.MINOR


async def test_v0_skips_second_opinion_entirely():
    state = new_state(incident_id="INC-T", request="x" * 20, trace_id="t", run_id="r")
    state["sop_evidence"] = []
    llm = _AlternatingLLM(Severity.MINOR, Severity.CRITICAL)
    deps = _deps(llm)
    deps.agent_version = "v0"

    result = await classify_severity(state, deps)

    assert result["severity"].requires_second_review is False
    assert result["severity"].second_opinion_severity is None
