from __future__ import annotations

from functools import lru_cache

from safety_agent.config import Settings, get_settings
from safety_agent.llm.mock import MockLLMProvider
from safety_agent.llm.protocol import LLMProvider


def _build_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "mock":
        return MockLLMProvider()

    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=gemini requires GEMINI_API_KEY to be set in .env. "
                "Either set it or switch LLM_PROVIDER back to 'mock'."
            )
        from safety_agent.llm.gemini import (
            GeminiProvider,  # lazy: avoid SDK import cost in mock mode
        )

        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.model_name,
            temperature=settings.temperature,
            min_call_interval_seconds=settings.llm_min_call_interval_seconds,
            max_attempts=settings.llm_max_attempts,
        )

    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")


@lru_cache
def get_llm_provider() -> LLMProvider:
    return _build_provider(get_settings())
