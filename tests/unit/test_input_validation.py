import pytest

from safety_agent.guardrails.input_validation import (
    InvalidIncidentRequestError,
    validate_incident_request,
)


def test_rejects_empty():
    with pytest.raises(InvalidIncidentRequestError):
        validate_incident_request("")


def test_rejects_whitespace_only():
    with pytest.raises(InvalidIncidentRequestError):
        validate_incident_request("   \n  ")


def test_rejects_too_short():
    with pytest.raises(InvalidIncidentRequestError):
        validate_incident_request("help")


def test_rejects_too_long():
    with pytest.raises(InvalidIncidentRequestError):
        validate_incident_request("x" * 9000)


def test_accepts_reasonable_request():
    validate_incident_request("There was an incident on Line 4 around 14:32 involving a forklift.")
