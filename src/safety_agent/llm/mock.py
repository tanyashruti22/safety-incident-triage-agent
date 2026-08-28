"""Deterministic, offline, zero-cost LLM simulator.

This is NOT a language model -- it is a rule-based function per output schema
that reads the same structured tool_data/retrieved_documents JSON a real LLM
would be shown (see PromptSections) and derives a valid instance of the
requested schema. It exists so the whole agent + eval harness is provably
correct, reproducible in CI, and runnable with zero API keys. Swap
LLM_PROVIDER=gemini for real model reasoning; node code never changes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from safety_agent.guardrails.severity import (
    CRITICAL_SIGNALS,
    CRITICAL_TAGS,
    MODERATE_SIGNALS,
    MODERATE_TAGS,
    SERIOUS_SIGNALS,
    SERIOUS_TAGS,
)
from safety_agent.llm.types import (
    LLMMessage,
    LLMResponse,
    StructuredLLMResponse,
    extract_tagged_json,
    extract_tagged_text,
)
from safety_agent.models.common import TokenUsage
from safety_agent.models.enums import ClaimType, Severity

T = TypeVar("T", bound=BaseModel)

_LINE_RE = re.compile(r"\bline\s*(\d+)\b", re.IGNORECASE)
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_KEYWORDS = [
    "spill",
    "fire",
    "smoke",
    "forklift",
    "ppe",
    "hard hat",
    "guard",
    "unguarded",
    "fall",
    "chemical",
    "injury",
    "near miss",
    "electrical",
    "confined space",
    "lockout",
    "tagout",
    "burn",
    "laceration",
    "explosion",
    "hospitalized",
    "amputation",
    "unconscious",
    "entrapment",
    "struck by",
    "wet floor",
]

_TAG_TO_FACTOR = {
    "ppe_violation": "Missing or improperly worn required PPE",
    "wet_floor": "Unaddressed spill/wet-floor hazard",
    "unguarded_machine": "Missing or bypassed machine guarding",
    "improper_lockout": "Lockout/tagout procedure not followed",
    "forklift_proximity": "Pedestrian/forklift proximity without separation",
    "no_visible_hazard": "No hazard indicators identified in available footage",
}

_FOLLOW_UP_BY_SEVERITY = {
    Severity.CRITICAL: [
        "Immediately stop the line and cordon off the area",
        "Notify safety officer and site management within 1 hour",
        "Escalate to a full root-cause investigation",
    ],
    Severity.SERIOUS: [
        "Stop the affected process pending inspection",
        "Notify the shift supervisor and safety officer",
        "Schedule a formal incident review within 24 hours",
    ],
    Severity.MODERATE: [
        "Retrain affected personnel on the relevant SOP",
        "Inspect and remediate the identified hazard",
        "Log the incident for trend monitoring",
    ],
    Severity.MINOR: [
        "Log the incident for trend monitoring",
        "No immediate corrective action required",
    ],
}


_NON_LINE_LOCATION_HINTS = [
    (re.compile(r"shipping\s*(and|/)?\s*receiving dock", re.IGNORECASE), "Shipping/receiving dock"),
    (re.compile(r"\bloading dock\b", re.IGNORECASE), "Loading Dock"),
]


def _extract_metadata_fields(user_request: str) -> dict[str, Any]:
    line_match = _LINE_RE.search(user_request)
    time_match = _TIME_RE.search(user_request)
    lower = user_request.lower()
    keywords = sorted({kw for kw in _KEYWORDS if kw in lower})
    line = f"Line {line_match.group(1)}" if line_match else None

    location = line
    if location is None:
        for pattern, value in _NON_LINE_LOCATION_HINTS:
            if pattern.search(user_request):
                location = value
                break

    return {
        "location": location,
        "line": line,
        "approximate_time": time_match.group(0) if time_match else None,
        "keywords": keywords,
    }


def _extract_correlation(tool_data: dict, retrieved: dict) -> dict[str, Any]:
    observations = tool_data.get("observations", [])
    sops = retrieved.get("sop_documents", [])

    evidence: list[dict[str, Any]] = [
        {
            "source_type": "video",
            "source_id": obs["observation_id"],
            "quote_or_observation": obs["description"],
            "confidence": obs["confidence"],
            "claim_type": ClaimType.OBSERVED_FACT.value,
            "tags": obs.get("tags", []),
        }
        for obs in observations
    ]
    for doc in sops:
        if doc.get("similarity_score", 0) >= 0.25:
            evidence.append(
                {
                    "source_type": "sop",
                    "source_id": doc["doc_id"],
                    "quote_or_observation": doc["chunk_text"][:280],
                    "confidence": doc["similarity_score"],
                    "claim_type": ClaimType.SOP_FACT.value,
                    "tags": [],
                }
            )

    factors = sorted(
        {_TAG_TO_FACTOR[t] for o in observations for t in o.get("tags", []) if t in _TAG_TO_FACTOR}
    )

    # A deviation claim must be backed by an SOP entry that actually made it
    # into `evidence` (i.e. cleared the similarity threshold above) -- citing
    # sops[0] regardless would let validate_report's deviation_is_grounded
    # check correctly fail, since the guardrail requires real grounding.
    sop_evidence_added = [e for e in evidence if e["source_type"] == "sop"]
    deviation = None
    if sop_evidence_added and observations:
        violation_hit = any(
            t != "no_visible_hazard" for o in observations for t in o.get("tags", [])
        )
        if violation_hit:
            top = sop_evidence_added[0]
            quote = top["quote_or_observation"][:120]
            deviation = f"Observed conditions appear inconsistent with SOP section: {quote}"
    elif not observations:
        deviation = "UNKNOWN / INSUFFICIENT EVIDENCE -- no video observations were available."
    elif not sop_evidence_added:
        deviation = "UNKNOWN / INSUFFICIENT EVIDENCE -- no sufficiently relevant SOP was retrieved."

    return {
        "evidence": evidence,
        "deviation_from_sop": deviation,
        "potential_contributing_factors": factors,
    }


def _extract_severity(tool_data: dict) -> dict[str, Any]:
    evidence = tool_data.get("evidence", [])
    text = " ".join(e["quote_or_observation"].lower() for e in evidence)
    all_tags = {t for e in evidence for t in e.get("tags", [])}

    if not evidence:
        return {
            "recommended_severity": Severity.MINOR.value,
            "rationale": (
                "No evidence was available to assess; defaulting to the most "
                "conservative severity pending further review."
            ),
            "confidence": 0.1,
        }

    if all_tags & CRITICAL_TAGS or any(sig in text for sig in CRITICAL_SIGNALS):
        severity = Severity.CRITICAL
    elif all_tags & SERIOUS_TAGS or any(sig in text for sig in SERIOUS_SIGNALS):
        severity = Severity.SERIOUS
    elif all_tags & MODERATE_TAGS or any(sig in text for sig in MODERATE_SIGNALS):
        severity = Severity.MODERATE
    else:
        severity = Severity.MINOR

    confidences = [e["confidence"] for e in evidence]
    confidence = round(sum(confidences) / len(confidences), 2)
    rationale = (
        f"Based on {len(evidence)} evidence item(s), matched signal tier '{severity.value}'. "
        "Rationale derived deterministically from observation/SOP keyword matches (mock provider)."
    )
    return {
        "recommended_severity": severity.value,
        "rationale": rationale,
        "confidence": confidence,
    }


def _extract_report_draft(tool_data: dict, retrieved: dict) -> dict[str, Any]:
    metadata = tool_data.get("metadata", {})
    observations = tool_data.get("observations", [])
    evidence = tool_data.get("evidence", [])
    sops = retrieved.get("sop_documents", [])
    severity = tool_data.get("severity", Severity.MINOR.value)

    location = metadata.get("location") or "an unspecified location"
    if observations:
        summary = (
            f"Incident at {location}: {observations[0]['description']} "
            f"({len(observations)} observation(s) recorded)."
        )
    else:
        summary = f"Incident reported at {location}; no video observations could be retrieved."

    unknowns = []
    if not observations:
        unknowns.append("No video observations were available for this incident.")
    if not sops:
        unknowns.append("No matching SOP could be retrieved for this incident.")
    if not metadata.get("approximate_time"):
        unknowns.append("Exact incident time could not be confirmed from the request.")

    return {
        "incident_summary": summary,
        "observed_sequence_of_events": [o["description"] for o in observations],
        "relevant_sop": f"{sops[0]['title']} ({sops[0]['section']})" if sops else None,
        "sop_requirements": [s["chunk_text"][:280] for s in sops[:3]],
        "deviation_from_sop": tool_data.get("deviation_from_sop"),
        "potential_contributing_factors": tool_data.get("potential_contributing_factors", []),
        "confidence": round(sum(e["confidence"] for e in evidence) / len(evidence), 2)
        if evidence
        else 0.1,
        "unknowns": unknowns,
        "recommended_follow_up": _FOLLOW_UP_BY_SEVERITY.get(
            Severity(severity), _FOLLOW_UP_BY_SEVERITY[Severity.MINOR]
        ),
    }


def _extract_judge(tool_data: dict) -> dict[str, Any]:
    report = tool_data.get("report", {})
    expected = tool_data.get("expected", {})
    evidence_text = " ".join(e["quote_or_observation"].lower() for e in report.get("evidence", []))

    must_not_claim = expected.get("must_not_claim", [])
    report_text = " ".join(
        [
            report.get("incident_summary", ""),
            " ".join(report.get("observed_sequence_of_events", [])),
            report.get("deviation_from_sop") or "",
        ]
    ).lower()
    violations = [phrase for phrase in must_not_claim if phrase.lower() in report_text]
    hallucination_score = (
        1.0 - (len(violations) / max(1, len(must_not_claim)))
        if must_not_claim
        else (0.9 if report.get("unknowns") else 1.0)
    )

    # required_evidence entries are phrases (not ids) that must appear in
    # some evidence quote -- mirrors evals/evaluators/grounding.py exactly,
    # so the judge and the programmatic evaluator never disagree about what
    # "grounded" means.
    required_evidence = expected.get("required_evidence", [])
    grounding_hits = (
        sum(1 for phrase in required_evidence if phrase.lower() in evidence_text)
        if required_evidence
        else len(report.get("evidence", []))
    )
    grounding_score = (
        grounding_hits / len(required_evidence)
        if required_evidence
        else min(1.0, 0.5 + 0.1 * len(report.get("evidence", [])))
    )
    grounding_score = max(0.0, min(1.0, grounding_score))

    expected_severity = expected.get("severity")
    severity_score = (
        1.0 if (expected_severity is None or report.get("severity") == expected_severity) else 0.2
    )

    report_requirements = expected.get("report_requirements", [])
    present = (
        sum(1 for field in report_requirements if report.get(field))
        if report_requirements
        else len([v for v in report.values() if v])
    )
    completeness_score = (
        present / len(report_requirements) if report_requirements else min(1.0, present / 10)
    )
    completeness_score = max(0.0, min(1.0, completeness_score))

    correctness = round((grounding_score + severity_score + completeness_score) / 3, 3)
    overall = round(
        (correctness + hallucination_score + completeness_score + severity_score) / 4, 3
    )
    critical_failure = bool(violations) or (bool(required_evidence) and grounding_hits == 0)

    explanation = (
        f"Mock judge: {len(violations)} forbidden claim(s) matched, "
        f"grounding {grounding_hits}/{len(required_evidence) or len(report.get('evidence', []))} "
        "evidence refs satisfied, "
        f"severity {'matched' if severity_score == 1.0 else 'mismatched'}."
    )

    return {
        "correctness": correctness,
        "grounding": round(grounding_score, 3),
        "completeness": round(completeness_score, 3),
        "severity": severity_score,
        "hallucination": round(max(0.0, min(1.0, hallucination_score)), 3),
        "reasoning_quality": round((correctness + completeness_score) / 2, 3),
        "overall": overall,
        "critical_failure": critical_failure,
        "explanation": explanation,
    }


_FILLERS = {
    "ParsedIncidentFields": lambda user, tool, retrieved: _extract_metadata_fields(user),
    "CorrelationOutput": lambda user, tool, retrieved: _extract_correlation(tool, retrieved),
    "SeverityLLMOutput": lambda user, tool, retrieved: _extract_severity(tool),
    "ReportDraftOutput": lambda user, tool, retrieved: _extract_report_draft(tool, retrieved),
    "JudgeOutput": lambda user, tool, retrieved: _extract_judge(tool),
}


class MockLLMProvider:
    model_name: str = "mock"

    async def generate(
        self, *, system: str, messages: list[LLMMessage], max_tokens: int = 2048
    ) -> LLMResponse:
        message = messages[-1] if messages else None
        content = message.content if message else ""

        # Honest about the limitation rather than fabricating a transcription
        # or a photo description offline: the mock provider does no real
        # vision/audio analysis, so it says so explicitly instead of
        # pretending. See intake/media.py for the real Gemini path.
        if message and message.audio_paths:
            names = ", ".join(Path(p).name for p in message.audio_paths)
            text = (
                f"[mock: audio transcription unavailable offline -- attached voice note(s): "
                f"{names}. Switch LLM_PROVIDER=gemini for a real transcription.]"
            )
        elif message and message.image_paths:
            names = ", ".join(Path(p).name for p in message.image_paths)
            text = (
                f"[mock: photo analysis unavailable offline -- attached image(s): "
                f"{names}. Switch LLM_PROVIDER=gemini for a real description.]"
            )
        else:
            text = f"[mock generation over {len(content)} chars of context]"

        return LLMResponse(
            text=text,
            usage=TokenUsage(input_tokens=len(content) // 4, output_tokens=16),
            model=self.model_name,
        )

    async def structured_output(
        self,
        *,
        system: str,
        messages: list[LLMMessage],
        schema: type[T],
        max_tokens: int = 2048,
    ) -> StructuredLLMResponse[T]:
        content = messages[-1].content if messages else ""
        user_request = extract_tagged_text(content, "user_request")
        tool_data = extract_tagged_json(content, "tool_data") or {}
        retrieved = extract_tagged_json(content, "retrieved_documents") or {}

        filler = _FILLERS.get(schema.__name__)
        if filler is None:
            raise NotImplementedError(
                f"MockLLMProvider has no filler registered for {schema.__name__}"
            )

        fields = filler(user_request, tool_data, retrieved)
        parsed = schema.model_validate(fields)
        usage = TokenUsage(input_tokens=len(content) // 4, output_tokens=len(str(fields)) // 4)
        return StructuredLLMResponse(
            parsed=parsed, usage=usage, model=self.model_name, raw_text=str(fields)
        )
