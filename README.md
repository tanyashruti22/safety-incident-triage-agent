# Safety Incident Triage Agent

A production-grade, multi-step, tool-calling agent that triages workplace
safety incidents -- and the evaluation harness that proves it works, with
real numbers, not a demo GIF.

> "Review the footage on Line 4 around 14:30, identify the applicable SOP,
> assess severity, draft a report, and open a ticket -- but never invent
> evidence that isn't there, never let a hazard be quietly downgraded, and
> never file the ticket without a human's sign-off."

## 1. What this is

Given a free-text safety incident report, the agent:

1. Parses structured metadata from the request (line, time, keywords).
2. Identifies the relevant camera and retrieves the video clip.
3. Analyzes the clip for observations.
4. Searches a Standard Operating Procedure (SOP) knowledge base.
5. Correlates observed events with SOP requirements into typed, sourced
   `Evidence`.
6. Classifies severity -- with a deterministic guardrail that can escalate
   (never downgrade) whatever the model recommends.
7. Drafts a structured incident report, grounded in that evidence.
8. Validates the report; a grounding failure loops back to revision.
9. **Pauses for a human to approve, reject, or request revision** --
   genuinely pauses, via a LangGraph checkpoint, surviving a process restart.
10. Files an idempotent ticket, only after approval.
11. Returns a complete, database-backed audit trail.

If the evidence isn't there, the report says so explicitly
(`unknowns: ["No video observations were available for this incident."]`) --
it never fabricates a person, an injury, an SOP requirement, or a corrective
action. See [`docs/architecture.md`](docs/architecture.md) for the full
rationale and every guardrail.

**The evaluation harness is the other half of this project.** 36 golden
cases, six programmatic evaluators, an LLM-as-judge, real cost/p50/p95/p99
latency tracking, a CI regression gate, and three real (not narrated) agent
iterations with real, reproducible numbers. See
[`docs/evaluation.md`](docs/evaluation.md).

## 2. Why an agent, not a chatbot

This is a bounded business process with a fixed step order, typed tool calls,
a mandatory human-approval pause point, and an audit trail a regulator might
ask for later. A chat loop -- or an uncontrolled `while not done: llm(...)`
loop -- gives you none of that for free; every property has to be bolted on
by hand. A LangGraph `StateGraph` gives you explicit nodes/edges, a typed
shared state object, and checkpointed pause/resume as a built-in capability.
Full writeup: [`docs/architecture.md`](docs/architecture.md#why-an-agent-not-a-chatbot).

## 3. Architecture diagram

```
API (FastAPI) / CLI (Typer)
         |
         v
  LangGraph StateGraph  <-- one compiled graph, one code path, shared by
         |                   the API, the CLI, and the eval harness
         +--> LLMProvider .......... mock (default, offline) | Gemini (real)
         +--> VideoTool ............ fixture retrieval + mock/Gemini-vision analysis
         +--> SOPTool .............. Chroma + hash (default) | Gemini embeddings, hybrid retrieval
         +--> TicketingProvider .... local DB-backed (default, idempotent) | Jira Cloud
         |
         v
  PostgreSQL (prod) / SQLite (dev)  +  SQLite checkpoint file  +  Chroma (local dir)
```

## 4. State-machine diagram

```mermaid
flowchart TD
    START([START]) --> parse_incident
    parse_incident --> find_camera --> retrieve_clip --> analyze_clip
    analyze_clip --> retrieve_sop --> correlate_evidence --> classify_severity
    classify_severity --> draft_report --> validate_report
    validate_report -->|failed, revisions left| revise_report
    validate_report -->|passed / revisions exhausted| human_approval
    revise_report --> validate_report
    human_approval -->|approve| create_ticket --> finalize
    human_approval -->|reject| finalize
    human_approval -->|request revision| revise_report
    finalize --> END([END])
```

Every node's purpose is documented in
[`docs/architecture.md`](docs/architecture.md#why-each-node-exists).

## 5. Tool architecture

Video, SOP-RAG, and ticketing tools each sit behind a narrow interface so a
real backend can be swapped in without touching a single graph node. See
[`docs/architecture.md#tools`](docs/architecture.md#tools).

## 6. RAG architecture

Chroma-backed vector store, chunked one section per SOP heading, hybrid (dense
+ lexical) retrieval by default. Deterministic offline hashing embeddings out
of the box (`EMBEDDING_PROVIDER=hash`), real Gemini embeddings when
configured. See [`docs/architecture.md#rag`](docs/architecture.md) and the
concrete before/after retrieval numbers in
[`docs/evaluation.md`](docs/evaluation.md#v2----adds-improved-retrieval--stricter-guardrails).

## 7. Evaluation architecture

See [`docs/evaluation.md`](docs/evaluation.md) for the full harness design.
Short version: `evals/runner.py` drives the *real* compiled graph over 36
golden cases, six programmatic evaluators plus an LLM-as-judge score every
run, `evals/metrics.py` aggregates rates/percentiles/cost, and
`evals/regression.py` gates CI against a pinned baseline.

## 8. Example execution

```bash
$ safety-agent run --incident fixtures/incidents/incident_002_fire.json
run_id=RUN-15DBF29C  trace_id=5a20287506c747308e1374f3e72b44da
Paused for human approval (incident INC-DEMO-002)
                                Incident Report
+-----------------------------------------------------------------------------+
| severity           | serious                                                |
| relevant_sop       | SOP-106: Fire and Smoke Response (3. Requirements)     |
+-----------------------------------------------------------------------------+
Summary: Incident at Line 4: Visible smoke is rising from an electrical panel
near the Line 4 conveyor. (2 observation(s) recorded).

Resume with:
  safety-agent resume --incident-id INC-DEMO-002 --action approve

$ safety-agent resume --incident-id INC-DEMO-002 --action approve
Run finished. approval_status=approved
Ticket created: TCK-463DFC7C (severity=serious)
```

That's a real transcript from this repository -- `resume` runs in a
**separate process invocation** against the same on-disk checkpoint file,
demonstrating genuine pause/resume, not an in-memory shortcut.

## 9. Example incident report

```json
{
  "report_id": "RPT-E7E4950B",
  "incident_id": "INC-DEMO-002",
  "location": "Line 4",
  "camera_id": "CAM-L4-A",
  "incident_summary": "Incident at Line 4: Visible smoke is rising from an electrical panel near the Line 4 conveyor. (2 observation(s) recorded).",
  "observed_sequence_of_events": [
    "Visible smoke is rising from an electrical panel near the Line 4 conveyor.",
    "Two workers are moving away from the area but no fire suppression appears to have been triggered yet."
  ],
  "relevant_sop": "SOP-106: Fire and Smoke Response (3. Requirements)",
  "severity": "serious",
  "confidence": 0.78,
  "unknowns": [],
  "evidence": [
    {"source_type": "video", "quote_or_observation": "Visible smoke is rising from an electrical panel near the Line 4 conveyor.", "confidence": 0.87, "claim_type": "observed_fact", "tags": ["fire"]}
  ],
  "generated_ticket_id": null,
  "prompt_version": "report_generator_v1"
}
```

## 10. Example trace

```
$ safety-agent report --run-id RUN-15DBF29C
Run RUN-15DBF29C (incident INC-DEMO-002) -- status=completed
                              Audit trail
+---------------------------------------------------------------------+
| action             | result  | details                              |
|--------------------+---------+--------------------------------------|
| parse_incident     | success | {"duration_ms": 1.778}               |
| find_camera        | success | {"duration_ms": 0.376}               |
| retrieve_clip      | success | {"duration_ms": 0.467}               |
| analyze_clip       | success | {"duration_ms": 0.039}               |
| retrieve_sop       | success | {"duration_ms": 53.541}              |
| correlate_evidence | success | {"duration_ms": 0.572}               |
| classify_severity  | success | {"duration_ms": 0.348}               |
| draft_report       | success | {"duration_ms": 0.393}               |
| validate_report    | success | {"duration_ms": 0.033}               |
| human_approval     | success | {"duration_ms": 0.119}               |
| create_ticket      | success | {"duration_ms": 20.879}              |
| finalize           | success | {"duration_ms": 0.004}               |
| create_ticket      | success | {"ticket_id": "TCK-463DFC7C"}        |
+---------------------------------------------------------------------+
```

Also available as `GET /v1/incidents/{id}/trace` via the API.

## 11. Evaluation results

| Version | Task Success | Grounding | Severity Acc. | Hallucination | Judge (avg) | p50 | p95 | Avg cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0 (no guardrails) | 72.2% | 100.0% | 90.7% | 0.0% | 0.900 | 18.5ms | 70.5ms | $0.00 |
| v1 (+ guardrails) | 100.0% | 100.0% | 100.0% | 0.0% | 0.974 | 14.6ms | 77.4ms | $0.00 |
| v2 (+ hybrid retrieval) | 100.0% | 100.0% | 100.0% | 0.0% | 0.975 | 14.4ms | 65.6ms | $0.00 |

Full breakdown, per-category results, and what specifically changed between
versions: [`docs/evaluation.md`](docs/evaluation.md).

## 12. Cost/latency metrics

Tracked per run (`RunMetrics`) and aggregated per eval run (`EvalSummary`):
input/output tokens, estimated cost from `config/pricing.yaml`, and
per-node + p50/p95/p99 total latency. Cost is $0 under the default mock
provider; real Gemini pricing is configured and used automatically when
`LLM_PROVIDER=gemini`.

## 13. Local setup

Requires Python 3.12+. Tested on Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
alembic upgrade head
python scripts/ingest_sops.py
python scripts/generate_fixture_clips.py
cp .env.example .env                 # fill in GEMINI_API_KEY only if you want the real provider
```

Everything above works with **zero API keys** -- `LLM_PROVIDER=mock` and
`EMBEDDING_PROVIDER=hash` are the defaults.

## 14. Environment variables

See [`.env.example`](.env.example) for the full, commented list. The
important ones:

| Variable | Default | Notes |
| --- | --- | --- |
| `LLM_PROVIDER` | `mock` | `gemini` for real model calls (needs `GEMINI_API_KEY`) |
| `EMBEDDING_PROVIDER` | `hash` | `gemini` for real embeddings |
| `DATABASE_URL` | `sqlite+aiosqlite:///./data/safety_agent.db` | Postgres URL in Docker/prod |
| `TICKETING_PROVIDER` | `local` | `jira` to file real Jira tickets |
| `API_KEY` | `dev-local-api-key` | required as `X-API-Key` on every `/v1/*` request |

## 15. Running tests

```bash
pytest -q                    # unit + integration + failure + HITL + eval + regression
pytest -q tests/unit
pytest -q tests/integration  # includes the checkpoint-resume-after-restart proof
pytest -q tests/eval         # runs the golden dataset for real
pytest -q tests/regression   # regression-gate math
```

81 tests, all passing, no network/API key required.

## 16. Running evaluations

```bash
python -m evals.runner --agent-version v2        # or: make eval
python -m evals.runner --agent-version v0        # baseline comparison
python -m evals.regression --baseline evals/baselines/v2.json --current evals/reports/<latest v2 report>.json
python scripts/compare_retrieval_modes.py         # dense-only vs hybrid SOP retrieval, concrete numbers
```

`safety-agent eval --agent-version v2` does the same thing via the CLI.

## 17. Running the API

```bash
uvicorn safety_agent.api.app:app --reload --port 8000
# or: make api
```

```bash
curl -X POST localhost:8000/v1/incidents \
  -H "X-API-Key: dev-local-api-key" -H "Content-Type: application/json" \
  -d '{"request": "There was an incident on Line 4 around 14:30 involving a forklift near a pedestrian."}'

curl -X POST localhost:8000/v1/incidents/INC-.../approve \
  -H "X-API-Key: dev-local-api-key" -H "Content-Type: application/json" -d '{}'
```

OpenAPI docs at `/docs` once running. Full endpoint list, auth, and rate
limiting: [`docs/architecture.md`](docs/architecture.md#api-and-cli).

**Web approval dashboard**: open `http://localhost:8000/ui/` -- a plain
static page (no build step) served by the same app, that lists incidents by
status, shows the full report/evidence/severity-opinions for one you select,
and lets you approve/reject/request-revision from the browser instead of the
CLI. Set your API key once via the ⚙ button (stored in that browser's
localStorage only). See [`web/index.html`](web/index.html).

## 18. Advanced features

Six extensions beyond the core spec, built and tested to the same standard
(real code paths, real tests, honest offline limitations -- nothing mocked
that could be real):

- **Cross-camera fallback** -- if the camera named in a request has no
  footage for the time window, `retrieve_clip` tries the other cameras on
  the same line before giving up, instead of silently returning no evidence.
  See `src/safety_agent/agent/nodes/retrieve_clip.py`.
- **Second-opinion severity check** -- for v1/v2, `classify_severity` makes
  a second, independently-prompted severity call; if it disagrees with the
  first, both ratings and rationales are attached to the report and flagged
  (`requires_second_review`) so a human reviewer sees the disagreement before
  approving. See `src/safety_agent/agent/nodes/classify_severity.py`.
- **Slack notifications** -- `create_ticket` posts to a Slack Incoming
  Webhook once a ticket is filed, gated by `SLACK_NOTIFY_MIN_SEVERITY`; a
  missing webhook or a failed post never fails the run. See
  `src/safety_agent/tools/notifications/slack.py`.
- **Trend detection** -- `GET /v1/trends` and `safety-agent trends` aggregate
  incidents by line over a rolling window and flag a line as elevated once
  it crosses a configurable incident count. See
  `src/safety_agent/analytics/trends.py`.
- **Web approval dashboard** -- see [section 17](#17-running-the-api) above.
- **Photo/voice intake** -- `POST /v1/incidents/intake` (and `safety-agent
  run --photo`/`--voice`) accepts a photo and/or voice note plus optional
  typed text, and returns the combined plain-text `request` a worker would
  otherwise have to type by hand. Under the mock provider this is honest
  about what it can't do offline (no fabricated transcription/description);
  with `LLM_PROVIDER=gemini` it uses real multimodal vision/audio understanding.
  See `src/safety_agent/intake/media.py`.

```bash
curl -X POST localhost:8000/v1/incidents/intake \
  -H "X-API-Key: dev-local-api-key" \
  -F "text=A worker flagged a possible hazard near the dock." \
  -F "photo=@hazard.jpg"
```

## 19. Docker deployment

```bash
docker compose up --build
```

Runs the API against a real Postgres. **Written to the same standard as the
rest of this project but not executed on the machine this was built on** (no
Docker available there) -- see
[`docs/production.md`](docs/production.md#deployment-topology).

## 20. Production considerations

Scaling, secrets management, migrations, and configuration:
[`docs/production.md`](docs/production.md).

## 21. Known limitations

- No real camera integration (fixture-based video, by design -- see spec).
- Docker/docker-compose are unverified on this machine.
- Single-process rate limiter and SQLite checkpointer (documented swap path
  to Redis/Postgres for multi-instance deployment).
- Hash-based SOP embedding is a real but simple bag-of-words vectorizer, not
  a trained neural model.

Full list: [`docs/production.md#known-limitations`](docs/production.md#known-limitations).

## 22. Future improvements

Background task queue, Postgres-backed multi-instance checkpointing,
Redis-backed rate limiting, a local neural embedding option. Full list:
[`docs/production.md#future-improvements`](docs/production.md#future-improvements).

## Security

Threat model (prompt injection, data exfiltration, malicious tool/SOP
content, unauthorized ticket creation, idempotency/replay, tenant isolation):
[`docs/threat-model.md`](docs/threat-model.md).

## Repository layout

```
src/safety_agent/   agent graph+nodes, tools, llm, rag, guardrails, db, api, cli, evaluation, observability
evals/               golden dataset, evaluators, runner, metrics, regression gate, baselines, reports
fixtures/            video clips (synthetic, generated), SOPs, incident requests, tickets
tests/               unit, integration, eval, regression
docs/                architecture, evaluation, production, threat-model
prompts/             versioned prompt templates
alembic/             database migrations
```

## License

MIT.
