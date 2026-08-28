"""Optional LangSmith tracing behind LANGSMITH_TRACING=true. Local execution
always works without it -- audit_events + runs tables in the DB are the
source of truth for trace reconstruction (see db/models.py); LangSmith, when
enabled, is a nice-to-have UI on top, never a dependency."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, Protocol, TypeVar

from safety_agent.config import get_settings

F = TypeVar("F", bound=Callable[..., Any])


class Tracer(Protocol):
    def traceable(self, *, name: str) -> Callable[[F], F]: ...


class NullTracer:
    def traceable(self, *, name: str) -> Callable[[F], F]:
        def decorator(fn: F) -> F:
            return fn

        return decorator


class LangSmithTracer:
    def traceable(self, *, name: str) -> Callable[[F], F]:
        from langsmith import traceable as ls_traceable

        return ls_traceable(name=name)  # type: ignore[return-value]  # langsmith's decorator type is more specific than our Protocol needs


@lru_cache
def get_tracer() -> Tracer:
    settings = get_settings()
    if settings.langsmith_tracing and settings.langsmith_api_key:
        import os

        os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key)
        os.environ.setdefault("LANGSMITH_PROJECT", settings.langsmith_project)
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        return LangSmithTracer()
    return NullTracer()
