"""Pydantic request/response models for the API -- spec section 22. Kept
separate from the domain models in safety_agent.models so the wire contract
can evolve independently of the internal report/evidence schema."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from safety_agent.models import IncidentReport, Severity, SeverityAssessment, Ticket


class CreateIncidentRequest(BaseModel):
    request: str = Field(min_length=10, max_length=8000)
    incident_id: str | None = None


class IncidentActionRequest(BaseModel):
    feedback: str | None = None


class IntakeResponse(BaseModel):
    request: str


class IncidentRunResponse(BaseModel):
    incident_id: str
    run_id: str
    trace_id: str
    status: str  # "awaiting_approval" | "completed" | "rejected" | "failed"
    incident_report: IncidentReport | None = None
    severity_assessment: SeverityAssessment | None = None
    ticket: Ticket | None = None


class IncidentStatusResponse(BaseModel):
    incident_id: str
    status: str
    severity: Severity | None = None
    incident_report: IncidentReport | None = None
    severity_assessment: SeverityAssessment | None = None
    ticket: Ticket | None = None


class IncidentListItem(BaseModel):
    incident_id: str
    run_id: str
    status: str
    location: str | None = None
    line: str | None = None
    severity: Severity | None = None
    summary: str | None = None
    requires_second_review: bool = False
    started_at: datetime


class IncidentListResponse(BaseModel):
    incidents: list[IncidentListItem]


class AuditEventOut(BaseModel):
    timestamp: datetime
    actor: str
    action: str
    result: str
    details: dict


class TraceResponse(BaseModel):
    incident_id: str
    events: list[AuditEventOut]


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str


class HealthResponse(BaseModel):
    status: str
    version: str


class ReadyResponse(BaseModel):
    ready: bool
    checks: dict[str, bool]
