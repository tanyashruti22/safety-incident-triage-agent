"""Shared retry policy for tool calls -- exponential backoff, bounded
attempts, retries only TransientToolError. Every external/tool call in this
codebase that can transiently fail should go through this decorator rather
than a bespoke while-loop, so the policy is consistent and auditable.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TypeVar

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from safety_agent.tools.errors import TransientToolError

T = TypeVar("T")


def with_retry(
    fn: Callable[..., Awaitable[T]], *, max_attempts: int = 3, base_delay: float = 0.05
) -> Callable[..., Awaitable[T]]:
    return retry(
        retry=retry_if_exception_type(TransientToolError),
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=base_delay, min=base_delay, max=base_delay * 8),
        reraise=True,
    )(fn)
