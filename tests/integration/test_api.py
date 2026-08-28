"""End-to-end API tests via an in-process ASGI transport -- exercises the
same FastAPI app and lifespan (compiled graph + checkpointer) a real
deployment uses, spec section 22."""

from __future__ import annotations

import httpx
import pytest

from safety_agent.api.app import app
from safety_agent.config import get_settings

FORKLIFT_REQUEST = (
    "There was an incident on Line 4 around 14:30 involving a forklift near a pedestrian. "
    "Review footage, assess severity, and prepare a ticket."
)


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as c,
    ):
        yield c


@pytest.fixture
def auth_headers():
    return {"X-API-Key": get_settings().api_key}


async def test_intake_combines_text_and_photo(client, auth_headers):
    files = {"photo": ("hazard.jpg", b"fake-jpeg-bytes", "image/jpeg")}
    data = {"text": "A worker flagged a possible hazard near the dock."}
    response = await client.post(
        "/v1/incidents/intake", headers=auth_headers, data=data, files=files
    )
    assert response.status_code == 200
    body = response.json()
    assert "hazard.jpg" in body["request"]
    assert "A worker flagged a possible hazard near the dock." in body["request"]


async def test_intake_requires_at_least_one_input(client, auth_headers):
    response = await client.post("/v1/incidents/intake", headers=auth_headers, data={})
    assert response.status_code == 422


async def test_intake_output_can_be_submitted_as_a_real_incident(client, auth_headers):
    files = {"photo": ("spill.jpg", b"fake-jpeg-bytes", "image/jpeg")}
    data = {"text": "There was an incident on Line 4 around 14:30 involving a forklift."}
    intake = await client.post("/v1/incidents/intake", headers=auth_headers, data=data, files=files)
    assert intake.status_code == 200

    create = await client.post(
        "/v1/incidents", headers=auth_headers, json={"request": intake.json()["request"]}
    )
    assert create.status_code == 200
    assert create.json()["status"] == "awaiting_approval"


async def test_web_dashboard_is_served(client):
    response = await client.get("/ui/")
    assert response.status_code == 200
    assert "Incident Review" in response.text


async def test_health_and_ready(client):
    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ready = await client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["checks"]["sop_store"] is True


async def test_create_requires_api_key(client):
    response = await client.post("/v1/incidents", json={"request": "x" * 20})
    assert response.status_code == 401


async def test_full_incident_lifecycle_via_api(client, auth_headers):
    create = await client.post(
        "/v1/incidents", headers=auth_headers, json={"request": FORKLIFT_REQUEST}
    )
    assert create.status_code == 200
    body = create.json()
    assert body["status"] == "awaiting_approval"
    incident_id = body["incident_id"]

    status = await client.get(f"/v1/incidents/{incident_id}", headers=auth_headers)
    assert status.status_code == 200
    assert status.json()["status"] == "awaiting_approval"

    approve = await client.post(
        f"/v1/incidents/{incident_id}/approve", headers=auth_headers, json={}
    )
    assert approve.status_code == 200
    approved = approve.json()
    assert approved["status"] == "completed"
    assert approved["ticket"] is not None

    trace = await client.get(f"/v1/incidents/{incident_id}/trace", headers=auth_headers)
    assert trace.status_code == 200
    assert len(trace.json()["events"]) > 0


async def test_reject_prevents_ticket(client, auth_headers):
    create = await client.post(
        "/v1/incidents", headers=auth_headers, json={"request": FORKLIFT_REQUEST}
    )
    incident_id = create.json()["incident_id"]

    reject = await client.post(f"/v1/incidents/{incident_id}/reject", headers=auth_headers, json={})
    assert reject.status_code == 200
    body = reject.json()
    assert body["status"] == "rejected"
    assert body["ticket"] is None


async def test_unknown_incident_returns_404(client, auth_headers):
    response = await client.get("/v1/incidents/INC-DOES-NOT-EXIST", headers=auth_headers)
    assert response.status_code == 404


async def test_trends_endpoint_reflects_a_completed_incident(client, auth_headers):
    create = await client.post(
        "/v1/incidents", headers=auth_headers, json={"request": FORKLIFT_REQUEST}
    )
    incident_id = create.json()["incident_id"]
    await client.post(f"/v1/incidents/{incident_id}/approve", headers=auth_headers, json={})

    response = await client.get("/v1/trends", headers=auth_headers, params={"window_days": 30})
    assert response.status_code == 200
    body = response.json()
    assert body["total_incidents"] >= 1
    assert any(line["line"] == "Line 4" for line in body["lines"])


async def test_list_incidents_shows_pending_before_finalize_runs(client, auth_headers):
    """A run that pauses for approval never reaches `finalize` -- it must
    still show up in the list (powers the web dashboard)."""
    create = await client.post(
        "/v1/incidents", headers=auth_headers, json={"request": FORKLIFT_REQUEST}
    )
    incident_id = create.json()["incident_id"]

    listing = await client.get(
        "/v1/incidents", headers=auth_headers, params={"status": "awaiting_approval"}
    )
    assert listing.status_code == 200
    items = listing.json()["incidents"]
    match = next(i for i in items if i["incident_id"] == incident_id)
    assert match["status"] == "awaiting_approval"
    assert match["severity"] == "moderate"
    assert match["line"] == "Line 4"


async def test_list_incidents_reflects_completion(client, auth_headers):
    create = await client.post(
        "/v1/incidents", headers=auth_headers, json={"request": FORKLIFT_REQUEST}
    )
    incident_id = create.json()["incident_id"]
    await client.post(f"/v1/incidents/{incident_id}/approve", headers=auth_headers, json={})

    listing = await client.get(
        "/v1/incidents", headers=auth_headers, params={"status": "completed"}
    )
    items = listing.json()["incidents"]
    assert any(i["incident_id"] == incident_id for i in items)
