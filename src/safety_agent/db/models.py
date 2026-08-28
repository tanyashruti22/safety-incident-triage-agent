"""ORM tables for durable application state -- spec sections 28/29.

JSON payload columns (e.g. `report_data`, `details`) store the corresponding
Pydantic model's `.model_dump(mode="json")`; the typed model is always the
source of truth for validation, the DB just persists it. Kept deliberately
denormalized (JSON blobs) rather than exploding every nested field into its
own column -- this is an audit/read-path store, not a place we run complex
SQL joins/aggregations against nested report fields.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, ForeignKey, Index, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from safety_agent.db.base import Base
from safety_agent.utils.time import utcnow


class IncidentRecord(Base):
    __tablename__ = "incidents"

    incident_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    raw_request: Mapped[str] = mapped_column(String)
    location: Mapped[str | None] = mapped_column(String(256), nullable=True)
    line: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class RunRecord(Base):
    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("incidents.incident_id"), index=True
    )
    trace_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32))
    agent_version: Mapped[str] = mapped_column(String(16), default="v2")
    token_usage_json: Mapped[dict] = mapped_column(JSON, default=dict)
    cost_json: Mapped[dict] = mapped_column(JSON, default=dict)
    timing_json: Mapped[dict] = mapped_column(JSON, default=dict)
    prompt_versions_json: Mapped[dict] = mapped_column(JSON, default=dict)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ReportRecord(Base):
    __tablename__ = "reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("incidents.incident_id"), index=True
    )
    run_id: Mapped[str] = mapped_column(String(64), ForeignKey("runs.run_id"), index=True)
    revision: Mapped[int] = mapped_column(default=0)
    report_json: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class TicketRecord(Base):
    __tablename__ = "tickets"
    __table_args__ = (
        UniqueConstraint("incident_id", name="uq_tickets_incident_id"),
        UniqueConstraint("idempotency_key", name="uq_tickets_idempotency_key"),
    )

    ticket_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("incidents.incident_id"), index=True
    )
    idempotency_key: Mapped[str] = mapped_column(String(128), index=True)
    ticket_json: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class AuditEventRecord(Base):
    __tablename__ = "audit_events"
    __table_args__ = (Index("ix_audit_incident_ts", "incident_id", "timestamp"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    incident_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    trace_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    actor: Mapped[str] = mapped_column(String(32))
    action: Mapped[str] = mapped_column(String(64))
    result: Mapped[str] = mapped_column(String(16))
    details_json: Mapped[dict] = mapped_column(JSON, default=dict)


class EvaluationRunRecord(Base):
    __tablename__ = "evaluation_runs"

    eval_run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    agent_version: Mapped[str] = mapped_column(String(16))
    dataset_version: Mapped[str] = mapped_column(String(16))
    llm_provider: Mapped[str] = mapped_column(String(16))
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    summary_json: Mapped[dict] = mapped_column(JSON, default=dict)


class EvaluationCaseResultRecord(Base):
    __tablename__ = "evaluation_case_results"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    eval_run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("evaluation_runs.eval_run_id"), index=True
    )
    case_id: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(64))
    task_success: Mapped[bool] = mapped_column(default=False)
    result_json: Mapped[dict] = mapped_column(JSON)
