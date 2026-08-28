"""Trend detection across incidents -- turns single-incident triage into a
"is this line having a bad month" view. Reads only from the durable
`incidents`/`reports` tables (spec section 28), so it works against every
incident ever finalized, not just the current process's in-memory state.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import timedelta

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from safety_agent.db.models import IncidentRecord, ReportRecord
from safety_agent.utils.time import utcnow

_UNSPECIFIED_LINE = "(unspecified)"


class LineTrend(BaseModel):
    line: str
    incident_count: int
    severity_counts: dict[str, int] = Field(default_factory=dict)
    most_recent_at: str
    elevated: bool


class TrendsSummary(BaseModel):
    window_days: int
    min_count_for_alert: int
    generated_at: str
    total_incidents: int
    lines: list[LineTrend]


async def compute_line_trends(
    session: AsyncSession, *, window_days: int = 30, min_count_for_alert: int = 3
) -> TrendsSummary:
    cutoff = utcnow() - timedelta(days=window_days)

    incidents = (
        (await session.execute(select(IncidentRecord).where(IncidentRecord.created_at >= cutoff)))
        .scalars()
        .all()
    )
    if not incidents:
        return TrendsSummary(
            window_days=window_days,
            min_count_for_alert=min_count_for_alert,
            generated_at=utcnow().isoformat(),
            total_incidents=0,
            lines=[],
        )

    incident_ids = [i.incident_id for i in incidents]
    reports = (
        (
            await session.execute(
                select(ReportRecord)
                .where(ReportRecord.incident_id.in_(incident_ids))
                .order_by(ReportRecord.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    # Keep only the most recent report per incident (a revised report should
    # count once, under its latest severity, not once per revision).
    latest_severity_by_incident: dict[str, str] = {}
    for r in reports:
        latest_severity_by_incident.setdefault(
            r.incident_id, r.report_json.get("severity", "unknown")
        )

    by_line: dict[str, list[IncidentRecord]] = defaultdict(list)
    for inc in incidents:
        by_line[inc.line or _UNSPECIFIED_LINE].append(inc)

    lines: list[LineTrend] = []
    for line, incs in by_line.items():
        severity_counts: Counter[str] = Counter()
        for inc in incs:
            severity = latest_severity_by_incident.get(inc.incident_id, "unknown")
            severity_counts[severity] += 1
        most_recent = max(i.created_at for i in incs)
        lines.append(
            LineTrend(
                line=line,
                incident_count=len(incs),
                severity_counts=dict(severity_counts),
                most_recent_at=most_recent.isoformat(),
                elevated=len(incs) >= min_count_for_alert,
            )
        )

    lines.sort(key=lambda t: t.incident_count, reverse=True)
    return TrendsSummary(
        window_days=window_days,
        min_count_for_alert=min_count_for_alert,
        generated_at=utcnow().isoformat(),
        total_incidents=len(incidents),
        lines=lines,
    )
