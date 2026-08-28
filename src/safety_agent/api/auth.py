"""Authentication abstraction -- spec section 22. Default is a single static
API key from settings (fine for a local/demo deployment); the Protocol is
here so a real deployment can swap in OAuth2/JWT/mTLS without touching
route handlers, which only ever depend on `require_api_key`.
"""

from __future__ import annotations

from typing import Protocol

from fastapi import Header, HTTPException, status

from safety_agent.config import get_settings


class AuthProvider(Protocol):
    def verify(self, api_key: str | None) -> bool: ...


class StaticAPIKeyAuth:
    def __init__(self, expected_key: str) -> None:
        self._expected_key = expected_key

    def verify(self, api_key: str | None) -> bool:
        return api_key is not None and api_key == self._expected_key


def get_auth_provider() -> AuthProvider:
    return StaticAPIKeyAuth(get_settings().api_key)


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if not get_auth_provider().verify(x_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key"
        )
