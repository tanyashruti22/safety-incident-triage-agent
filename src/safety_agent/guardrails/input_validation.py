"""Input validation guardrail -- spec section 12 ("Reject malformed incident
requests"). Runs before parse_incident even calls the LLM."""

from __future__ import annotations

_MIN_LENGTH = 10
_MAX_LENGTH = 8000


class InvalidIncidentRequestError(ValueError):
    pass


def validate_incident_request(raw_request: str) -> None:
    if raw_request is None or not raw_request.strip():
        raise InvalidIncidentRequestError("Incident request must not be empty.")
    stripped = raw_request.strip()
    if len(stripped) < _MIN_LENGTH:
        raise InvalidIncidentRequestError(
            f"Incident request is too short to act on "
            f"({len(stripped)} chars, minimum {_MIN_LENGTH})."
        )
    if len(stripped) > _MAX_LENGTH:
        raise InvalidIncidentRequestError(
            f"Incident request exceeds maximum length "
            f"({len(stripped)} chars, maximum {_MAX_LENGTH})."
        )
