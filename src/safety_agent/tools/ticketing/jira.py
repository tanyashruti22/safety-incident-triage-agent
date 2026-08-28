"""Real Jira Cloud REST integration. Opt-in via TICKETING_PROVIDER=jira plus
JIRA_BASE_URL/JIRA_EMAIL/JIRA_API_TOKEN/JIRA_PROJECT_KEY in .env -- see
config/settings.py. Idempotency is enforced by JQL-searching for an existing
issue labeled with the incident_id before creating a new one (Jira has no
native client-supplied idempotency key on issue creation)."""

from __future__ import annotations

import httpx

from safety_agent.models import Severity, Ticket, TicketStatus

_SEVERITY_TO_PRIORITY = {
    Severity.MINOR: "Low",
    Severity.MODERATE: "Medium",
    Severity.SERIOUS: "High",
    Severity.CRITICAL: "Highest",
}


def _incident_label(incident_id: str) -> str:
    return f"safety-incident-{incident_id}".lower()


class JiraTicketingProvider:
    def __init__(self, *, base_url: str, email: str, api_token: str, project_key: str) -> None:
        self._project_key = project_key
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            auth=(email, api_token),
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            timeout=15.0,
        )

    async def _find_by_incident(self, incident_id: str) -> Ticket | None:
        label = _incident_label(incident_id)
        response = await self._client.get(
            "/rest/api/3/search",
            params={"jql": f'labels = "{label}"', "maxResults": 1},
        )
        response.raise_for_status()
        issues = response.json().get("issues", [])
        if not issues:
            return None
        return self._issue_to_ticket(issues[0], incident_id)

    def _issue_to_ticket(self, issue: dict, incident_id: str) -> Ticket:
        fields = issue["fields"]
        status_name = fields.get("status", {}).get("name", "").lower()
        status = (
            TicketStatus.CLOSED
            if "done" in status_name or "closed" in status_name
            else (TicketStatus.IN_PROGRESS if "progress" in status_name else TicketStatus.OPEN)
        )
        return Ticket(
            ticket_id=issue["key"],
            incident_id=incident_id,
            idempotency_key=f"incident:{incident_id}",
            title=fields.get("summary", ""),
            description="",
            severity=Severity.MINOR,
            status=status,
            external_ref=issue["key"],
            external_system="jira",
        )

    async def create_ticket(
        self, *, incident_id: str, title: str, description: str, severity: Severity
    ) -> Ticket:
        existing = await self._find_by_incident(incident_id)
        if existing is not None:
            return existing

        payload = {
            "fields": {
                "project": {"key": self._project_key},
                "summary": title,
                "description": {
                    "type": "doc",
                    "version": 1,
                    "content": [
                        {"type": "paragraph", "content": [{"type": "text", "text": description}]}
                    ],
                },
                "issuetype": {"name": "Task"},
                "priority": {"name": _SEVERITY_TO_PRIORITY[severity]},
                "labels": [_incident_label(incident_id)],
            }
        }
        response = await self._client.post("/rest/api/3/issue", json=payload)
        response.raise_for_status()
        key = response.json()["key"]
        return Ticket(
            incident_id=incident_id,
            idempotency_key=f"incident:{incident_id}",
            title=title,
            description=description,
            severity=severity,
            external_ref=key,
            external_system="jira",
            ticket_id=key,
        )

    async def get_ticket(self, ticket_id: str) -> Ticket | None:
        response = await self._client.get(f"/rest/api/3/issue/{ticket_id}")
        if response.status_code == 404:
            return None
        response.raise_for_status()
        issue = response.json()
        return self._issue_to_ticket(issue, incident_id="")

    async def update_ticket(self, ticket_id: str, **fields: object) -> Ticket:
        jira_fields: dict[str, object] = {}
        if "title" in fields:
            jira_fields["summary"] = fields["title"]
        response = await self._client.put(
            f"/rest/api/3/issue/{ticket_id}", json={"fields": jira_fields}
        )
        response.raise_for_status()
        ticket = await self.get_ticket(ticket_id)
        assert ticket is not None
        return ticket

    async def aclose(self) -> None:
        await self._client.aclose()
