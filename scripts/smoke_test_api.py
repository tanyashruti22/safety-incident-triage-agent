"""End-to-end smoke test of the FastAPI app via an in-process ASGI transport
(no real network socket needed). Exercises the full create -> approve flow.

Run: python scripts/smoke_test_api.py
"""

from __future__ import annotations

import asyncio

import httpx

from safety_agent.api.app import app
from safety_agent.config import get_settings

HEADERS = {"X-API-Key": get_settings().api_key}


async def main() -> None:
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        health = await client.get("/health")
        print("GET /health ->", health.status_code, health.json())

        ready = await client.get("/ready")
        print("GET /ready ->", ready.status_code, ready.json())

        unauth = await client.post("/v1/incidents", json={"request": "x" * 20})
        print("POST /v1/incidents (no key) ->", unauth.status_code)
        assert unauth.status_code == 401

        create = await client.post(
            "/v1/incidents",
            headers=HEADERS,
            json={
                "request": (
                    "There was an incident on Line 4 around 14:30 involving a forklift near "
                    "a pedestrian. Review footage, assess severity, and prepare a ticket."
                )
            },
        )
        print("POST /v1/incidents ->", create.status_code)
        body = create.json()
        print(" status:", body["status"], " incident_id:", body["incident_id"])
        assert body["status"] == "awaiting_approval"
        incident_id = body["incident_id"]

        status = await client.get(f"/v1/incidents/{incident_id}", headers=HEADERS)
        print("GET /v1/incidents/{id} ->", status.status_code, status.json()["status"])

        approve = await client.post(
            f"/v1/incidents/{incident_id}/approve", headers=HEADERS, json={}
        )
        print("POST .../approve ->", approve.status_code)
        approved_body = approve.json()
        print(" status:", approved_body["status"], " ticket:", approved_body["ticket"]["ticket_id"])
        assert approved_body["status"] == "completed"

        trace = await client.get(f"/v1/incidents/{incident_id}/trace", headers=HEADERS)
        print("GET .../trace ->", trace.status_code, "events:", len(trace.json()["events"]))


if __name__ == "__main__":
    asyncio.run(main())
