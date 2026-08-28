from __future__ import annotations

from enum import StrEnum


class Severity(StrEnum):
    """Incident severity, ordered low -> high. Order matters for guardrail comparisons."""

    MINOR = "minor"
    MODERATE = "moderate"
    SERIOUS = "serious"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return list(Severity).index(self)


class ClaimType(StrEnum):
    """Evidence-grounding classification -- see spec section 7. Never collapse these."""

    OBSERVED_FACT = "observed_fact"  # directly supported by video/tool output
    SOP_FACT = "sop_fact"  # explicitly stated in a retrieved SOP
    INFERENCE = "inference"  # a conclusion derived from multiple pieces of evidence
    UNKNOWN = "unknown"  # cannot be established -- must never be silently dropped


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    REVISION_REQUESTED = "revision_requested"
    NOT_REQUIRED = "not_required"


class TicketStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    CLOSED = "closed"


class ErrorCategory(StrEnum):
    """Distinguishes failure classes so nodes can decide what is safe to retry."""

    TRANSIENT = "transient"
    PERMANENT = "permanent"
    VALIDATION = "validation"
    TOOL = "tool"
    MODEL = "model"
    EVIDENCE = "evidence"
    HUMAN_REJECTION = "human_rejection"


class RunStatus(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"


class NodeName(StrEnum):
    PARSE_INCIDENT = "parse_incident"
    FIND_CAMERA = "find_camera"
    RETRIEVE_CLIP = "retrieve_clip"
    ANALYZE_CLIP = "analyze_clip"
    RETRIEVE_SOP = "retrieve_sop"
    CORRELATE_EVIDENCE = "correlate_evidence"
    CLASSIFY_SEVERITY = "classify_severity"
    DRAFT_REPORT = "draft_report"
    VALIDATE_REPORT = "validate_report"
    REVISE_REPORT = "revise_report"
    HUMAN_APPROVAL = "human_approval"
    CREATE_TICKET = "create_ticket"
    FINALIZE = "finalize"
