"""Tool-call failure taxonomy -- spec section 11.

Nodes must be able to tell a transient hiccup (safe to retry) apart from a
permanent failure (retrying is pointless / could duplicate side effects) and
from evidence simply being unavailable (not an error at all -- see
models.ClaimType.UNKNOWN). Only TransientToolError is ever auto-retried.
"""

from __future__ import annotations


class ToolError(Exception):
    def __init__(self, message: str, *, tool: str) -> None:
        super().__init__(message)
        self.tool = tool


class TransientToolError(ToolError):
    """Safe to retry with backoff (e.g. simulated network blip)."""


class PermanentToolError(ToolError):
    """Retrying will not help (e.g. resource does not exist)."""
