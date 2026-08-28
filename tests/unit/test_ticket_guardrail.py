import pytest

from safety_agent.guardrails.ticket_guardrail import TicketCreationBlocked, check_can_create_ticket
from safety_agent.models import ApprovalStatus, ValidationResult, ValidationResults


def _validation(passed: bool) -> ValidationResults:
    return ValidationResults(results=[ValidationResult(check_name="c", passed=passed, message="m")])


def test_blocked_when_validation_missing():
    with pytest.raises(TicketCreationBlocked):
        check_can_create_ticket(validation_results=None, approval_status=ApprovalStatus.APPROVED)


def test_blocked_when_validation_failed():
    with pytest.raises(TicketCreationBlocked):
        check_can_create_ticket(
            validation_results=_validation(False), approval_status=ApprovalStatus.APPROVED
        )


def test_blocked_without_approval():
    with pytest.raises(TicketCreationBlocked):
        check_can_create_ticket(
            validation_results=_validation(True), approval_status=ApprovalStatus.PENDING
        )


def test_blocked_on_rejection():
    with pytest.raises(TicketCreationBlocked):
        check_can_create_ticket(
            validation_results=_validation(True), approval_status=ApprovalStatus.REJECTED
        )


def test_allowed_when_validated_and_approved():
    check_can_create_ticket(
        validation_results=_validation(True), approval_status=ApprovalStatus.APPROVED
    )
