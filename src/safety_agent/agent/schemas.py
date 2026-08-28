"""Narrow structured-output schemas the LLM actually fills in.

Business-critical fields (IDs, timestamps, severity-after-guardrail) are never
left to the model to invent -- nodes assemble the full domain model (from
safety_agent.models) around whatever the LLM contributes here. This keeps the
LLM's surface area small and keeps IDs/audit fields deterministic.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from safety_agent.models.enums import Severity
from safety_agent.models.evidence import Evidence


class ParsedIncidentFields(BaseModel):
    location: str | None = None
    line: str | None = None
    approximate_time: str | None = None
    keywords: list[str] = Field(default_factory=list)


class CorrelationOutput(BaseModel):
    evidence: list[Evidence]
    deviation_from_sop: str | None
    potential_contributing_factors: list[str]


class SeverityLLMOutput(BaseModel):
    recommended_severity: Severity
    rationale: str
    confidence: float = Field(ge=0, le=1)


class ObservationLLM(BaseModel):
    description: str
    confidence: float = Field(ge=0, le=1)
    tags: list[str] = Field(default_factory=list)
    timestamp_offset_seconds: float | None = None


class ClipObservations(BaseModel):
    observations: list[ObservationLLM]


class ReportDraftOutput(BaseModel):
    incident_summary: str
    observed_sequence_of_events: list[str]
    relevant_sop: str | None
    sop_requirements: list[str]
    deviation_from_sop: str | None
    potential_contributing_factors: list[str]
    confidence: float = Field(ge=0, le=1)
    unknowns: list[str]
    recommended_follow_up: list[str]
