from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from safety_agent.models.enums import Severity
from safety_agent.models.evidence import Evidence
from safety_agent.utils.time import utcnow


class SeverityAssessment(BaseModel):
    """The LLM's recommended severity plus the deterministic guardrail's verdict.

    `llm_recommended_severity` is what the model proposed; `severity` is what the
    deterministic rules in guardrails/severity.py actually approved (they can
    differ -- see spec section 12, "Severity guardrail"). `overridden` records
    when the guardrail changed the LLM's answer, which the report must disclose.
    """

    llm_recommended_severity: Severity
    severity: Severity
    overridden: bool = False
    override_reason: str | None = None
    rationale: str
    confidence: float = Field(ge=0, le=1)
    evidence_refs: list[Evidence] = Field(default_factory=list)

    # Second-opinion check: a fresh, independently-worded LLM call rates the
    # same evidence again. Disagreement between the two opinions doesn't
    # change the outcome (the deterministic floor above already has final
    # say) -- it flags the case for closer human attention at approval time,
    # the way a second doctor's read doesn't out-vote a diagnostic rule, but
    # is still worth knowing about before signing off.
    second_opinion_severity: Severity | None = None
    second_opinion_rationale: str | None = None
    requires_second_review: bool = False


class ValidationResult(BaseModel):
    check_name: str
    passed: bool
    message: str
    is_blocking: bool = True


class ValidationResults(BaseModel):
    results: list[ValidationResult] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results if r.is_blocking)

    @property
    def blocking_failures(self) -> list[ValidationResult]:
        return [r for r in self.results if r.is_blocking and not r.passed]

    @property
    def warnings(self) -> list[ValidationResult]:
        return [r for r in self.results if not r.is_blocking and not r.passed]


class IncidentReport(BaseModel):
    """The structured deliverable -- see spec section 8. Every field that makes a
    factual claim carries (or is backed by) an Evidence entry; `unknowns` lists
    what could not be established rather than omitting it silently."""

    report_id: str = Field(default_factory=lambda: f"RPT-{uuid4().hex[:8].upper()}")
    incident_id: str
    generated_at: datetime = Field(default_factory=utcnow)
    revision: int = 0

    date_time: datetime
    location: str
    camera_id: str | None
    incident_summary: str
    observed_sequence_of_events: list[str]
    relevant_sop: str | None
    sop_requirements: list[str]
    deviation_from_sop: str | None
    potential_contributing_factors: list[str]
    severity: Severity
    evidence: list[Evidence]
    confidence: float = Field(ge=0, le=1)
    unknowns: list[str]
    recommended_follow_up: list[str]
    generated_ticket_id: str | None = None
    prompt_version: str

    @field_validator("incident_summary")
    @classmethod
    def summary_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("incident_summary must not be blank")
        return v
