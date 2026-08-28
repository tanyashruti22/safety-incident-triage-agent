from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from safety_agent.models.enums import ClaimType


class SOPDocument(BaseModel):
    """A retrieved SOP chunk with full retrieval metadata, per spec section 4."""

    doc_id: str
    title: str
    section: str
    source: str
    chunk_text: str
    similarity_score: float = Field(ge=0, le=1)
    metadata: dict[str, str] = Field(default_factory=dict)


class Evidence(BaseModel):
    """Grounds a single claim in the report to its source. Every important claim
    in the final report must have a corresponding Evidence entry -- see spec
    section 7 (Evidence Grounding) and section 12 (evidence guardrail)."""

    source_type: Literal["video", "sop", "metadata"]
    source_id: str
    quote_or_observation: str
    confidence: float = Field(ge=0, le=1)
    claim_type: ClaimType = ClaimType.INFERENCE
    tags: list[str] = Field(default_factory=list)
