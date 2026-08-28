"""Single source of truth for "now" across the codebase.

Every timestamp in this project is a naive UTC datetime (simplifies
comparisons in TimeWindow, DB storage, and JSON round-tripping). `datetime.
utcnow()` is deprecated as of Python 3.12+, so this wraps the timezone-aware
replacement and immediately strips the tzinfo back off, keeping every
call site naive without each one repeating that dance.
"""

from __future__ import annotations

from datetime import UTC, datetime


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)
