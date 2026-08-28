from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

from safety_agent.llm.types import LLMMessage, LLMResponse, StructuredLLMResponse

T = TypeVar("T", bound=BaseModel)


class LLMProvider(Protocol):
    """Every business node depends on this Protocol, never on a concrete SDK.
    Swapping providers (mock <-> gemini <-> anything else) never touches node
    code -- see llm/mock.py and llm/gemini.py for the two implementations."""

    model_name: str

    async def generate(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        max_tokens: int = 2048,
    ) -> LLMResponse: ...

    async def structured_output(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        schema: type[T],
        max_tokens: int = 2048,
    ) -> StructuredLLMResponse[T]: ...
