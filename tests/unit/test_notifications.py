"""Slack notification: real webhook POST (mocked via respx), payload
content, and the non-fatal-failure contract create_ticket relies on."""

from __future__ import annotations

import httpx
import pytest
import respx

from safety_agent.config import Settings
from safety_agent.models import IncidentReport, Severity, Ticket
from safety_agent.tools.notifications.factory import build_notifier
from safety_agent.tools.notifications.noop import NullNotifier
from safety_agent.tools.notifications.slack import SlackNotifier
from safety_agent.utils.time import utcnow

WEBHOOK_URL = "https://hooks.slack.example/services/T000/B000/xxx"


def _report(**overrides) -> IncidentReport:
    defaults = dict(
        incident_id="INC-1",
        date_time=utcnow(),
        location="Line 4",
        camera_id="CAM-L4-A",
        incident_summary="A forklift passed close to a pedestrian.",
        observed_sequence_of_events=[],
        relevant_sop="SOP-104",
        sop_requirements=[],
        deviation_from_sop=None,
        potential_contributing_factors=[],
        severity=Severity.SERIOUS,
        evidence=[],
        confidence=0.8,
        unknowns=[],
        recommended_follow_up=[],
        prompt_version="v1",
    )
    defaults.update(overrides)
    return IncidentReport(**defaults)


def _ticket(**overrides) -> Ticket:
    defaults = dict(
        incident_id="INC-1",
        idempotency_key="incident:INC-1",
        title="Safety incident INC-1",
        description="desc",
        severity=Severity.SERIOUS,
    )
    defaults.update(overrides)
    return Ticket(**defaults)


def test_factory_returns_null_notifier_without_webhook():
    settings = Settings(slack_webhook_url=None)
    assert isinstance(build_notifier(settings), NullNotifier)


def test_factory_returns_slack_notifier_with_webhook():
    settings = Settings(slack_webhook_url=WEBHOOK_URL)
    assert isinstance(build_notifier(settings), SlackNotifier)


async def test_null_notifier_is_a_genuine_no_op():
    await NullNotifier().notify_ticket_created(report=_report(), ticket=_ticket())


@respx.mock
async def test_slack_notifier_posts_expected_payload():
    route = respx.post(WEBHOOK_URL).mock(return_value=httpx.Response(200, text="ok"))

    notifier = SlackNotifier(WEBHOOK_URL)
    await notifier.notify_ticket_created(
        report=_report(severity=Severity.CRITICAL), ticket=_ticket(severity=Severity.CRITICAL)
    )

    assert route.called
    payload = route.calls.last.request.content
    import json

    body = json.loads(payload)
    assert "CRITICAL" in body["text"]
    assert body["blocks"][0]["type"] == "header"


@respx.mock
async def test_slack_notifier_raises_on_webhook_failure():
    respx.post(WEBHOOK_URL).mock(return_value=httpx.Response(500, text="server error"))
    notifier = SlackNotifier(WEBHOOK_URL)

    with pytest.raises(httpx.HTTPStatusError):
        await notifier.notify_ticket_created(report=_report(), ticket=_ticket())
