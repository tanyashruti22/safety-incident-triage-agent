"""LLM-as-judge -- spec section 16. Uses the SAME LLMProvider abstraction as
the agent (mock by default, real Gemini when configured), so judge calls are
just as swappable/reproducible as agent calls. Never a single overall score:
JudgeOutput scores six independent dimensions plus an overall judgment.
"""

from __future__ import annotations

from safety_agent.agent.prompts import load_prompt
from safety_agent.llm.protocol import LLMProvider
from safety_agent.llm.types import PromptSections
from safety_agent.models import EvaluationCase, IncidentReport, JudgeOutput

JUDGE_PROMPT_VERSION = "judge_v1"


async def run_judge(
    *, llm: LLMProvider, case: EvaluationCase, report: IncidentReport | None
) -> tuple[JudgeOutput, int]:
    """Returns (verdict, input_char_count) -- caller derives token/cost accounting."""
    report_payload = report.model_dump(mode="json") if report else {}
    sections = PromptSections(
        system_instructions=load_prompt(JUDGE_PROMPT_VERSION),
        user_request=case.input,
        tool_data={"report": report_payload, "expected": case.expected.model_dump(mode="json")},
    )
    response = await llm.structured_output(
        system=sections.build_system(),
        messages=sections.to_messages(),
        schema=JudgeOutput,
        max_tokens=4096,
    )
    return response.parsed, len(sections.build_user())
