"""`safety-agent` CLI -- spec section 23. Useful for local development and
debugging: run an incident end-to-end (pausing for approval, exiting the
process), resume it later from the persisted checkpoint, run the eval
harness, and inspect a past run's audit trail.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from rich.console import Console
from rich.table import Table
from sqlalchemy import select

from safety_agent.agent.graph import build_graph
from safety_agent.agent.persistence import mark_incident_pending
from safety_agent.agent.runner import build_dependencies, new_ids
from safety_agent.agent.state import new_state
from safety_agent.config import get_settings
from safety_agent.db.base import get_sessionmaker
from safety_agent.db.models import AuditEventRecord, ReportRecord, RunRecord, TicketRecord

app = typer.Typer(help="Safety Incident Triage Agent CLI")
console = Console()


def _print_report(report: dict) -> None:
    table = Table(title="Incident Report", show_lines=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    for field in [
        "report_id",
        "incident_id",
        "location",
        "camera_id",
        "severity",
        "confidence",
        "relevant_sop",
        "deviation_from_sop",
    ]:
        table.add_row(field, str(report.get(field)))
    console.print(table)
    console.print(f"[bold]Summary:[/bold] {report.get('incident_summary')}")
    for event in report.get("observed_sequence_of_events", []):
        console.print(f"  - {event}")
    if report.get("unknowns"):
        console.print("[yellow]Unknowns:[/yellow]")
        for u in report["unknowns"]:
            console.print(f"  - {u}")


def _print_second_opinion_warning(payload: dict) -> None:
    if not payload.get("requires_second_review"):
        return
    severity = payload.get("severity") or {}
    console.print(
        "[bold red]⚠ Second-opinion disagreement:[/bold red] "
        f"first read = {severity.get('llm_recommended_severity')}, "
        f"second read = {severity.get('second_opinion_severity')}. "
        "Review both rationales before approving."
    )


@app.command()
def run(
    incident: Annotated[
        Path | None, typer.Option(help="Path to an incident fixture JSON file")
    ] = None,
    text: Annotated[str | None, typer.Option(help="Free-text incident description")] = None,
    photo: Annotated[
        Path | None, typer.Option(help="Photo to describe and prepend to the request")
    ] = None,
    voice: Annotated[
        Path | None, typer.Option(help="Voice note to transcribe and prepend to the request")
    ] = None,
) -> None:
    """Start a new incident run. Pauses for human approval and exits --
    resume it with `safety-agent resume`. Accepts a fixture JSON file
    (--incident), free text (--text), and/or a --photo / --voice to
    transcribe/describe -- spec's "photo/voice intake" extension. At least
    one of --incident/--text/--photo/--voice is required."""
    if incident is None and text is None and photo is None and voice is None:
        console.print("[red]Provide at least one of --incident, --text, --photo, --voice[/red]")
        raise typer.Exit(code=1)

    fixture_data = json.loads(incident.read_text(encoding="utf-8")) if incident else {}
    incident_id = fixture_data.get("incident_id") or new_ids()[0]
    base_text = fixture_data.get("request")

    async def _run() -> None:
        settings = get_settings()
        deps = build_dependencies(settings)

        request_text: str | None
        if photo or voice:
            from safety_agent.intake.media import build_incident_request

            request_text, _usage = await build_incident_request(
                deps.llm,
                text=text or base_text,
                photo_path=str(photo) if photo else None,
                voice_path=str(voice) if voice else None,
            )
            console.print(f"[dim]Intake-derived request:[/dim]\n{request_text}\n")
        else:
            request_text = base_text or text
        assert request_text, "no request text resolved from --incident/--text/--photo/--voice"

        async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path) as checkpointer:
            graph = build_graph(deps, checkpointer=checkpointer)
            _, run_id, trace_id = new_ids()
            state = new_state(
                incident_id=incident_id, request=request_text, trace_id=trace_id, run_id=run_id
            )
            config = {"configurable": {"thread_id": incident_id}}
            result = await graph.ainvoke(state, config=config)

            console.print(f"run_id={run_id}  trace_id={trace_id}")
            if "__interrupt__" in result:
                await mark_incident_pending(deps.session_factory, result)
                payload = result["__interrupt__"][0].value
                console.print(
                    f"[bold yellow]Paused for human approval[/bold yellow] (incident {incident_id})"
                )
                _print_second_opinion_warning(payload)
                _print_report(payload["incident_report"])
                console.print(
                    f"\nResume with:\n"
                    f"  safety-agent resume --incident-id {incident_id} --action approve"
                )
                console.print(f"Then inspect it with:\n  safety-agent report --run-id {run_id}")
            else:
                console.print(
                    f"[bold green]Run completed[/bold green] without pausing "
                    f"(incident {incident_id})."
                )

    asyncio.run(_run())


@app.command()
def resume(
    incident_id: Annotated[str, typer.Option(help="The incident_id from a paused `run`")],
    action: Annotated[str, typer.Option(help="approve | reject | request_revision")] = "approve",
    feedback: Annotated[
        str | None, typer.Option(help="Optional feedback for reject/request_revision")
    ] = None,
) -> None:
    """Resume a paused incident from its persisted checkpoint -- proves the
    process can exit and restart without losing state (spec section 10)."""

    async def _resume() -> None:
        settings = get_settings()
        deps = build_dependencies(settings)
        async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path) as checkpointer:
            graph = build_graph(deps, checkpointer=checkpointer)
            config = {"configurable": {"thread_id": incident_id}}
            resume_value = {"action": action, "feedback": feedback}
            result = await graph.ainvoke(Command(resume=resume_value), config=config)

            if "__interrupt__" in result:
                await mark_incident_pending(deps.session_factory, result)
                payload = result["__interrupt__"][0].value
                console.print("[bold yellow]Paused again for human approval[/bold yellow]")
                _print_second_opinion_warning(payload)
                _print_report(payload["incident_report"])
                return

            ticket = result.get("ticket")
            console.print(
                f"[bold green]Run finished.[/bold green] "
                f"approval_status={result.get('approval_status')}"
            )
            if ticket:
                console.print(
                    f"Ticket created: {ticket.ticket_id} (severity={ticket.severity.value})"
                )
            else:
                console.print("No ticket was created.")
            _print_report(result["incident_report"].model_dump(mode="json"))

    asyncio.run(_resume())


@app.command()
def eval(  # noqa: A001 -- intentionally shadows builtin to match spec's CLI surface
    dataset: Annotated[Path | None, typer.Option(help="Path to a golden.jsonl dataset")] = None,
    agent_version: Annotated[str, typer.Option(help="v0 | v1 | v2")] = "v2",
    no_judge: Annotated[bool, typer.Option(help="Skip the LLM-as-judge pass")] = False,
) -> None:
    """Run the golden-dataset evaluation harness."""
    from evals.runner import DEFAULT_DATASET, print_summary, run_eval, write_report

    settings = get_settings()
    results, summary = asyncio.run(
        run_eval(
            dataset or DEFAULT_DATASET, agent_version=agent_version, run_judge_eval=not no_judge
        )
    )
    print_summary(summary, agent_version=agent_version)
    path = write_report(
        results, summary, agent_version=agent_version, llm_provider=settings.llm_provider
    )
    console.print(f"\nReport written to {path}")


@app.command()
def report(run_id: Annotated[str, typer.Option(help="A run_id from a previous `run`")]) -> None:
    """Reconstruct a run's audit trail from the database -- spec section 29."""

    async def _report() -> None:
        sessionmaker = get_sessionmaker()
        async with sessionmaker() as session:
            run_record = (
                await session.execute(select(RunRecord).where(RunRecord.run_id == run_id))
            ).scalar_one_or_none()
            if run_record is None:
                console.print(f"[red]No run found with run_id={run_id}[/red]")
                raise typer.Exit(code=1)

            console.print(
                f"[bold]Run {run_id}[/bold] (incident {run_record.incident_id}) "
                f"-- status={run_record.status}"
            )
            console.print(
                f"  trace_id={run_record.trace_id}  agent_version={run_record.agent_version}"
            )
            console.print(
                f"  token_usage={run_record.token_usage_json}  cost={run_record.cost_json}"
            )

            report_record = (
                await session.execute(select(ReportRecord).where(ReportRecord.run_id == run_id))
            ).scalar_one_or_none()
            if report_record:
                _print_report(report_record.report_json)

            ticket_record = (
                await session.execute(
                    select(TicketRecord).where(TicketRecord.incident_id == run_record.incident_id)
                )
            ).scalar_one_or_none()
            if ticket_record:
                console.print(f"Ticket: {ticket_record.ticket_json.get('ticket_id')}")

            events = (
                (
                    await session.execute(
                        select(AuditEventRecord)
                        .where(AuditEventRecord.run_id == run_id)
                        .order_by(AuditEventRecord.id)
                    )
                )
                .scalars()
                .all()
            )
            table = Table(title="Audit trail")
            table.add_column("action")
            table.add_column("result")
            table.add_column("details")
            for e in events:
                table.add_row(e.action, e.result, json.dumps(e.details_json))
            console.print(table)

    asyncio.run(_report())


@app.command()
def trends(
    window_days: Annotated[int, typer.Option(help="Lookback window in days")] = 30,
    min_count_for_alert: Annotated[
        int, typer.Option(help="Incidents/line to flag as elevated")
    ] = 3,
) -> None:
    """Show incident trends by line -- spec's "trend detection" extension."""

    async def _trends() -> None:
        from safety_agent.analytics.trends import compute_line_trends

        sessionmaker = get_sessionmaker()
        async with sessionmaker() as session:
            summary = await compute_line_trends(
                session, window_days=window_days, min_count_for_alert=min_count_for_alert
            )

        console.print(
            f"[bold]Trends[/bold] -- last {summary.window_days} days, "
            f"{summary.total_incidents} incident(s) total"
        )
        if not summary.lines:
            console.print("No incidents in this window.")
            return
        table = Table()
        table.add_column("Line")
        table.add_column("Incidents", justify="right")
        table.add_column("Severity breakdown")
        table.add_column("Most recent")
        table.add_column("Status")
        for line in summary.lines:
            breakdown = ", ".join(f"{k}={v}" for k, v in line.severity_counts.items())
            status = "[bold red]ELEVATED[/bold red]" if line.elevated else "normal"
            table.add_row(
                line.line, str(line.incident_count), breakdown, line.most_recent_at, status
            )
        console.print(table)

    asyncio.run(_trends())


if __name__ == "__main__":
    app()
