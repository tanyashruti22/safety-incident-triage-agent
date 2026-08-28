"""Output + evidence validation guardrails -- spec section 12. Runs after
draft_report/revise_report and BEFORE human_approval; a blocking failure here
routes back to revise_report (see agent/graph.py) rather than surfacing an
ungrounded report to a human reviewer."""

from __future__ import annotations

from safety_agent.models import IncidentReport, ValidationResult, ValidationResults

_UNKNOWN_MARKER = "UNKNOWN / INSUFFICIENT EVIDENCE"
_MAX_CONFIDENCE_WITHOUT_EVIDENCE = 0.3


def validate_report(
    report: IncidentReport, *, video_available: bool, sop_available: bool
) -> ValidationResults:
    results: list[ValidationResult] = []

    results.append(
        ValidationResult(
            check_name="summary_not_blank",
            passed=bool(report.incident_summary and report.incident_summary.strip()),
            message="incident_summary must be present and non-blank.",
        )
    )

    has_video_evidence = any(e.source_type == "video" for e in report.evidence)
    if report.observed_sequence_of_events:
        results.append(
            ValidationResult(
                check_name="events_are_grounded",
                passed=has_video_evidence,
                message=(
                    "observed_sequence_of_events is non-empty but no video-sourced Evidence "
                    "entry backs it."
                ),
            )
        )

    if not video_available:
        results.append(
            ValidationResult(
                check_name="missing_video_disclosed",
                passed=any(
                    "video" in u.lower() or "footage" in u.lower() or "observation" in u.lower()
                    for u in report.unknowns
                ),
                message=(
                    "No video was available, but the report does not disclose this in `unknowns`."
                ),
            )
        )

    if not sop_available:
        results.append(
            ValidationResult(
                check_name="missing_sop_disclosed",
                passed=any("sop" in u.lower() for u in report.unknowns),
                message=(
                    "No matching SOP was retrieved, but the report does not disclose this "
                    "in `unknowns`."
                ),
            )
        )

    has_sop_evidence = any(e.source_type == "sop" for e in report.evidence)
    asserts_deviation = bool(report.deviation_from_sop) and _UNKNOWN_MARKER not in (
        report.deviation_from_sop or ""
    )
    if asserts_deviation:
        results.append(
            ValidationResult(
                check_name="deviation_is_grounded",
                passed=has_sop_evidence,
                message=(
                    "deviation_from_sop asserts a specific deviation but no SOP-sourced "
                    "Evidence backs it."
                ),
            )
        )

    results.append(
        ValidationResult(
            check_name="confidence_matches_evidence",
            passed=not (
                len(report.evidence) == 0 and report.confidence > _MAX_CONFIDENCE_WITHOUT_EVIDENCE
            ),
            message=(
                f"confidence={report.confidence} is too high for a report with zero Evidence "
                "entries "
                f"(max allowed without evidence is {_MAX_CONFIDENCE_WITHOUT_EVIDENCE})."
            ),
        )
    )

    results.append(
        ValidationResult(
            check_name="follow_up_present",
            passed=bool(report.recommended_follow_up),
            message="recommended_follow_up is empty.",
            is_blocking=False,
        )
    )

    return ValidationResults(results=results)
