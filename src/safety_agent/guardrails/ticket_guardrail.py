"""Ticket-creation guardrail -- spec section 12: a ticket cannot be created if
report validation failed, required evidence is missing, or approval was not
granted. This is the single choke point create_ticket must call through;
never create a ticket from anywhere else in the graph."""

from __future__ import annotations

from safety_agent.models import ApprovalStatus, ValidationResults


class TicketCreationBlocked(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def check_can_create_ticket(
    *, validation_results: ValidationResults | None, approval_status: ApprovalStatus
) -> None:
    if validation_results is None or not validation_results.passed:
        raise TicketCreationBlocked("Report validation has not passed; ticket creation is blocked.")
    if approval_status != ApprovalStatus.APPROVED:
        raise TicketCreationBlocked(
            f"Ticket creation requires approval_status=APPROVED, got {approval_status!r}."
        )
