"""Real Slack Incoming Webhook notifier. Fires when a ticket at or above
SLACK_NOTIFY_MIN_SEVERITY is created -- see guardrails/severity.py for the
tier ordering. A webhook POST failure raises here (this class does its job
honestly); the call site (agent/nodes/create_ticket.py) decides that a
notification failure must never roll back or fail an already-created
ticket, so it catches and logs rather than propagating.
"""

from __future__ import annotations

import httpx

from safety_agent.models import IncidentReport, Severity, Ticket

_SEVERITY_EMOJI = {
    Severity.MINOR: "🟢",
    Severity.MODERATE: "🟡",
    Severity.SERIOUS: "🟠",
    Severity.CRITICAL: "🔴",
}


class SlackNotifier:
    def __init__(self, webhook_url: str) -> None:
        self._webhook_url = webhook_url

    def _build_payload(self, *, report: IncidentReport, ticket: Ticket) -> dict:
        emoji = _SEVERITY_EMOJI.get(report.severity, "⚪")
        header = f"{emoji} {report.severity.value.upper()} safety incident -- {ticket.ticket_id}"
        return {
            "text": header,  # fallback for clients that don't render blocks
            "blocks": [
                {"type": "header", "text": {"type": "plain_text", "text": header}},
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Location:*\n{report.location}"},
                        {
                            "type": "mrkdwn",
                            "text": f"*Camera:*\n{report.camera_id or 'unresolved'}",
                        },
                        {
                            "type": "mrkdwn",
                            "text": f"*Relevant SOP:*\n{report.relevant_sop or 'none matched'}",
                        },
                        {"type": "mrkdwn", "text": f"*Confidence:*\n{report.confidence:.0%}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": report.incident_summary},
                },
            ],
        }

    async def notify_ticket_created(self, *, report: IncidentReport, ticket: Ticket) -> None:
        payload = self._build_payload(report=report, ticket=ticket)
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(self._webhook_url, json=payload)
            response.raise_for_status()
