from __future__ import annotations

from safety_agent.config import Settings
from safety_agent.tools.notifications.noop import NullNotifier
from safety_agent.tools.notifications.protocol import NotificationProvider


def build_notifier(settings: Settings) -> NotificationProvider:
    if settings.slack_webhook_url:
        from safety_agent.tools.notifications.slack import SlackNotifier

        return SlackNotifier(settings.slack_webhook_url)
    return NullNotifier()
