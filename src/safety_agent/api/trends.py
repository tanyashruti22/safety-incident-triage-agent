"""GET /v1/trends -- spec's "trend detection across incidents" extension.
Read-only, DB-backed, independent of any in-flight graph run."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from safety_agent.analytics.trends import TrendsSummary, compute_line_trends
from safety_agent.api.auth import require_api_key
from safety_agent.api.rate_limit import enforce_rate_limit
from safety_agent.db.base import get_sessionmaker

router = APIRouter(
    prefix="/v1/trends",
    tags=["trends"],
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)


@router.get("", response_model=TrendsSummary)
async def get_trends(
    window_days: Annotated[int, Query(ge=1, le=365)] = 30,
    min_count_for_alert: Annotated[int, Query(ge=1)] = 3,
) -> TrendsSummary:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as session:
        return await compute_line_trends(
            session, window_days=window_days, min_count_for_alert=min_count_for_alert
        )
