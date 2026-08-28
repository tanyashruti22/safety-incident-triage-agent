"""Incident endpoints -- spec section 22. Every handler drives the SAME
compiled graph the CLI and eval harness use (see api/app.py's lifespan) --
there is exactly one execution path for the agent in this codebase.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from langgraph.types import Command
from sqlalchemy import select

from safety_agent.agent.persistence import mark_incident_pending
from safety_agent.agent.runner import new_ids
from safety_agent.agent.state import IncidentState, new_state
from safety_agent.api.auth import require_api_key
from safety_agent.api.rate_limit import enforce_rate_limit
from safety_agent.api.schemas import (
    AuditEventOut,
    CreateIncidentRequest,
    IncidentActionRequest,
    IncidentListItem,
    IncidentListResponse,
    IncidentRunResponse,
    IncidentStatusResponse,
    IntakeResponse,
    TraceResponse,
)
from safety_agent.db.base import get_sessionmaker
from safety_agent.db.models import (
    AuditEventRecord,
    IncidentRecord,
    ReportRecord,
    RunRecord,
    TicketRecord,
)
from safety_agent.intake.media import build_incident_request
from safety_agent.models import IncidentReport, Ticket
from safety_agent.models.enums import ApprovalStatus

router = APIRouter(
    prefix="/v1/incidents",
    tags=["incidents"],
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)

_ACTION_TO_RESUME = {
    "approve": "approve",
    "reject": "reject",
    "revise": "request_revision",
}


def _status_from_result(result: dict) -> str:
    if "__interrupt__" in result:
        return "awaiting_approval"
    approval = result.get("approval_status")
    if approval == ApprovalStatus.REJECTED:
        return "rejected"
    if result.get("ticket") is not None:
        return "completed"
    return "failed"


def _config(incident_id: str) -> dict:
    return {"configurable": {"thread_id": incident_id}}


async def _persist_if_pending(app_state, result: IncidentState) -> None:  # noqa: ANN001
    """A run that pauses for approval never reaches `finalize`, so nothing
    would be queryable via GET /v1/incidents (or the web dashboard) until
    someone resumes it. Snapshot it here instead -- see agent/persistence.py.
    """
    if "__interrupt__" in result:
        await mark_incident_pending(app_state.deps.session_factory, result)


@router.post("", response_model=IncidentRunResponse)
async def create_incident(body: CreateIncidentRequest, request: Request) -> IncidentRunResponse:
    app_state = request.app.state.safety_agent
    incident_id, run_id, trace_id = new_ids()
    if body.incident_id:
        incident_id = body.incident_id

    state = new_state(
        incident_id=incident_id, request=body.request, trace_id=trace_id, run_id=run_id
    )
    result = await app_state.graph.ainvoke(state, config=_config(incident_id))
    await _persist_if_pending(app_state, result)

    return IncidentRunResponse(
        incident_id=incident_id,
        run_id=run_id,
        trace_id=trace_id,
        status=_status_from_result(result),
        incident_report=result.get("incident_report"),
        severity_assessment=result.get("severity"),
        ticket=result.get("ticket"),
    )


async def _save_upload(upload: UploadFile) -> str:
    # Saved under a per-upload temp *directory* (rather than a random
    # tempfile.mkstemp name) so the original filename survives -- the mock
    # provider's honest "unavailable offline" placeholder names the actual
    # file the user attached, not a random temp name.
    tmp_dir = tempfile.mkdtemp()
    filename = Path(upload.filename or "upload").name  # strip any path components
    path = str(Path(tmp_dir) / filename)
    with open(path, "wb") as f:
        f.write(await upload.read())
    return path


@router.post("/intake", response_model=IntakeResponse)
async def intake_incident(
    request: Request,
    text: Annotated[str | None, Form()] = None,
    photo: Annotated[UploadFile | None, File()] = None,
    voice_note: Annotated[UploadFile | None, File()] = None,
) -> IntakeResponse:
    """Turns an optional photo and/or voice note (plus optional typed text)
    into the plain-text `request` that `POST /v1/incidents` expects -- lets
    a worker report an incident without typing a paragraph. Does not itself
    start a run; review the returned text, then submit it normally."""
    if not text and photo is None and voice_note is None:
        raise HTTPException(
            status_code=422, detail="Provide at least one of text, photo, voice_note"
        )

    app_state = request.app.state.safety_agent
    photo_path: str | None = None
    voice_path: str | None = None
    try:
        if photo is not None:
            photo_path = await _save_upload(photo)
        if voice_note is not None:
            voice_path = await _save_upload(voice_note)
        combined_text, _usage = await build_incident_request(
            app_state.deps.llm, text=text, photo_path=photo_path, voice_path=voice_path
        )
    finally:
        for p in (photo_path, voice_path):
            if p:
                Path(p).unlink(missing_ok=True)
                with contextlib.suppress(OSError):
                    Path(p).parent.rmdir()  # best-effort cleanup only -- never fail the request

    return IntakeResponse(request=combined_text)


async def _resume(
    incident_id: str, action: str, body: IncidentActionRequest, request: Request
) -> IncidentRunResponse:
    app_state = request.app.state.safety_agent
    config = _config(incident_id)

    snapshot = await app_state.graph.aget_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"No incident found with id {incident_id}")

    resume_value = {"action": _ACTION_TO_RESUME[action], "feedback": body.feedback}
    result = await app_state.graph.ainvoke(Command(resume=resume_value), config=config)
    await _persist_if_pending(app_state, result)

    return IncidentRunResponse(
        incident_id=incident_id,
        run_id=result.get("run_id", ""),
        trace_id=result.get("trace_id", ""),
        status=_status_from_result(result),
        incident_report=result.get("incident_report"),
        severity_assessment=result.get("severity"),
        ticket=result.get("ticket"),
    )


@router.post("/{incident_id}/approve", response_model=IncidentRunResponse)
async def approve_incident(
    incident_id: str, body: IncidentActionRequest, request: Request
) -> IncidentRunResponse:
    return await _resume(incident_id, "approve", body, request)


@router.post("/{incident_id}/reject", response_model=IncidentRunResponse)
async def reject_incident(
    incident_id: str, body: IncidentActionRequest, request: Request
) -> IncidentRunResponse:
    return await _resume(incident_id, "reject", body, request)


@router.post("/{incident_id}/revise", response_model=IncidentRunResponse)
async def revise_incident(
    incident_id: str, body: IncidentActionRequest, request: Request
) -> IncidentRunResponse:
    return await _resume(incident_id, "revise", body, request)


@router.get("", response_model=IncidentListResponse)
async def list_incidents(
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> IncidentListResponse:
    """Powers the web approval dashboard's incident list -- reads only from
    the durable tables (see agent/persistence.py), so a pending incident
    shows up here even before `finalize` ever runs."""
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as session:
        query = select(RunRecord).order_by(RunRecord.started_at.desc()).limit(limit)
        if status_filter:
            query = query.where(RunRecord.status == status_filter)
        runs = (await session.execute(query)).scalars().all()
        if not runs:
            return IncidentListResponse(incidents=[])

        incident_ids = [r.incident_id for r in runs]
        incidents_by_id = {
            i.incident_id: i
            for i in (
                await session.execute(
                    select(IncidentRecord).where(IncidentRecord.incident_id.in_(incident_ids))
                )
            )
            .scalars()
            .all()
        }
        reports = (
            (
                await session.execute(
                    select(ReportRecord)
                    .where(ReportRecord.incident_id.in_(incident_ids))
                    .order_by(ReportRecord.created_at.desc())
                )
            )
            .scalars()
            .all()
        )
        latest_report_by_incident: dict[str, ReportRecord] = {}
        for r in reports:
            latest_report_by_incident.setdefault(r.incident_id, r)

        items = []
        for run in runs:
            incident = incidents_by_id.get(run.incident_id)
            report = latest_report_by_incident.get(run.incident_id)
            report_json = report.report_json if report else {}
            items.append(
                IncidentListItem(
                    incident_id=run.incident_id,
                    run_id=run.run_id,
                    status=run.status,
                    location=incident.location if incident else None,
                    line=incident.line if incident else None,
                    severity=report_json.get("severity"),
                    summary=report_json.get("incident_summary"),
                    started_at=run.started_at,
                )
            )
        return IncidentListResponse(incidents=items)


@router.get("/{incident_id}", response_model=IncidentStatusResponse)
async def get_incident(incident_id: str, request: Request) -> IncidentStatusResponse:
    app_state = request.app.state.safety_agent
    snapshot = await app_state.graph.aget_state(_config(incident_id))
    if snapshot.values:
        values = snapshot.values
        report = values.get("incident_report")
        return IncidentStatusResponse(
            incident_id=incident_id,
            status="awaiting_approval" if snapshot.next else _status_from_result(values),
            severity=report.severity if report else None,
            incident_report=report,
            severity_assessment=values.get("severity"),
            ticket=values.get("ticket"),
        )

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as session:
        report_record = (
            (
                await session.execute(
                    select(ReportRecord)
                    .where(ReportRecord.incident_id == incident_id)
                    .order_by(ReportRecord.created_at.desc())
                )
            )
            .scalars()
            .first()
        )
        ticket_record = (
            await session.execute(
                select(TicketRecord).where(TicketRecord.incident_id == incident_id)
            )
        ).scalar_one_or_none()

        if report_record is None:
            raise HTTPException(status_code=404, detail=f"No incident found with id {incident_id}")

        report = IncidentReport.model_validate(report_record.report_json)
        ticket = Ticket.model_validate(ticket_record.ticket_json) if ticket_record else None
        return IncidentStatusResponse(
            incident_id=incident_id,
            status="completed" if ticket else "rejected",
            severity=report.severity,
            incident_report=report,
            ticket=ticket,
        )


@router.get("/{incident_id}/trace", response_model=TraceResponse)
async def get_incident_trace(incident_id: str) -> TraceResponse:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as session:
        rows = (
            (
                await session.execute(
                    select(AuditEventRecord)
                    .where(AuditEventRecord.incident_id == incident_id)
                    .order_by(AuditEventRecord.id)
                )
            )
            .scalars()
            .all()
        )
        return TraceResponse(
            incident_id=incident_id,
            events=[
                AuditEventOut(
                    timestamp=e.timestamp,
                    actor=e.actor,
                    action=e.action,
                    result=e.result,
                    details=e.details_json,
                )
                for e in rows
            ],
        )
