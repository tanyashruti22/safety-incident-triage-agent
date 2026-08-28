"""Rate-limiting abstraction -- spec section 22. Default is an in-memory
per-API-key token bucket, adequate for a single-process deployment; the
Protocol is here so a real deployment can swap in a Redis-backed limiter
for multi-instance correctness without touching route handlers.
"""

from __future__ import annotations

import time
from typing import Protocol

from fastapi import Header, HTTPException, Request, status

from safety_agent.config import get_settings


class RateLimiter(Protocol):
    def allow(self, key: str) -> bool: ...


class InMemoryTokenBucket:
    def __init__(self, *, capacity: int, refill_per_second: float) -> None:
        self._capacity = capacity
        self._refill_per_second = refill_per_second
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last_refill_ts)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        tokens, last = self._buckets.get(key, (float(self._capacity), now))
        tokens = min(self._capacity, tokens + (now - last) * self._refill_per_second)
        if tokens < 1.0:
            self._buckets[key] = (tokens, now)
            return False
        self._buckets[key] = (tokens - 1.0, now)
        return True


_limiter: InMemoryTokenBucket | None = None


def get_rate_limiter() -> InMemoryTokenBucket:
    global _limiter
    if _limiter is None:
        settings = get_settings()
        _limiter = InMemoryTokenBucket(
            capacity=settings.rate_limit_per_minute,
            refill_per_second=settings.rate_limit_per_minute / 60,
        )
    return _limiter


async def enforce_rate_limit(
    request: Request, x_api_key: str | None = Header(default=None)
) -> None:
    key = x_api_key or (request.client.host if request.client else "anonymous")
    if not get_rate_limiter().allow(key):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded"
        )
