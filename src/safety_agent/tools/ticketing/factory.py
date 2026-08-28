from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from safety_agent.config import Settings
from safety_agent.tools.ticketing.local import LocalTicketingProvider
from safety_agent.tools.ticketing.protocol import TicketingProvider


def build_ticketing_provider(settings: Settings, session: AsyncSession) -> TicketingProvider:
    if settings.ticketing_provider == "jira":
        if not (settings.jira_base_url and settings.jira_email and settings.jira_api_token):
            raise RuntimeError(
                "TICKETING_PROVIDER=jira requires JIRA_BASE_URL, JIRA_EMAIL, and "
                "JIRA_API_TOKEN in .env, or switch TICKETING_PROVIDER back to 'local'."
            )
        from safety_agent.tools.ticketing.jira import JiraTicketingProvider

        return JiraTicketingProvider(
            base_url=settings.jira_base_url,
            email=settings.jira_email,
            api_token=settings.jira_api_token,
            project_key=settings.jira_project_key,
        )
    return LocalTicketingProvider(session)
