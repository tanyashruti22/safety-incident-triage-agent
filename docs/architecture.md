# Architecture

## Why an agent, not a chatbot

A safety-incident triage workflow is a bounded, auditable business process: parse a
report, pull specific evidence, cross-reference a specific policy corpus, make a
severity call that a regulator might later ask you to justify, and file a ticket --
never twice for the same incident. That process needs:

- **A fixed set of steps in a fixed order**, not an open-ended conversation.
- **Tool calls with typed inputs/outputs**, not free-form text a human has to parse.
- **A place to pause for a human decision** and resume later, possibly after the
  process has restarted.
- **An audit trail** reconstructable after the fact, independent of chat history.
- **Guardrails that hold even when the model is wrong**, because a triage system
  that quietly under-reports a fire hazard is worse than useless.

A chat loop gives you none of this for free. A `while not done: llm(...)` loop
gives you almost none of it either -- every one of the properties above has to be
bolted on by hand, inconsistently, node by node. A LangGraph `StateGraph` gives
you: explicit nodes, explicit edges (including conditional ones), a typed shared
state object, and a checkpointer that makes "pause here, resume days later, maybe
in a different process" a built-in capability rather than a distributed-systems
problem you solve yourself.

## State machine

```mermaid
flowchart TD
    START([START]) --> parse_incident
    parse_incident --> find_camera
    find_camera --> retrieve_clip
    retrieve_clip --> analyze_clip
    analyze_clip --> retrieve_sop
    retrieve_sop --> correlate_evidence
    correlate_evidence --> classify_severity
    classify_severity --> draft_report
    draft_report --> validate_report
    validate_report -->|validation failed, revisions left| revise_report
    validate_report -->|passed, or revisions exhausted| human_approval
    revise_report --> validate_report
    human_approval -->|approve| create_ticket
    human_approval -->|reject| finalize
    human_approval -->|request revision| revise_report
    create_ticket --> finalize
    finalize --> END([END])
```

Implementation: [`src/safety_agent/agent/graph.py`](../src/safety_agent/agent/graph.py).

### Why each node exists

| Node | Purpose | Why it's a separate node |
| --- | --- | --- |
| `parse_incident` | Extract structured `IncidentMetadata` (line, location, time, keywords) from free text | Every downstream node needs typed fields, not prose; input-validation guardrail runs here first |
| `find_camera` | Deterministically look up candidate cameras from parsed line/location | Never an LLM call -- camera selection must be auditable and can never "hallucinate" a camera |
| `retrieve_clip` | Fetch the video clip for the selected camera/time window | Failure here (no footage, tool error) is data, not necessarily an error -- it must be disclosed downstream, not swallowed |
| `analyze_clip` | Extract `Observation`s from the clip | The one place video pixels turn into text; swappable between deterministic mock and real Gemini vision without touching any other node |
| `retrieve_sop` | Vector-search the SOP corpus | Query is built from parsed keywords/observations/tags, not the raw request, to avoid diluting a small embedding space with task-instruction boilerplate |
| `correlate_evidence` | Turn observations + SOP chunks into typed `Evidence` with claim-type classification | This is the load-bearing node for evidence grounding (spec section 7) |
| `classify_severity` | LLM recommends a severity; a deterministic guardrail has final say | Splitting recommendation from decision is what makes severity resistant to a model (or an injected instruction) trying to downplay a hazard |
| `draft_report` / `revise_report` | Assemble the structured `IncidentReport` | The LLM only fills narrative fields (`ReportDraftOutput`); every ID/timestamp/severity is set by node code, never invented by the model |
| `validate_report` | Deterministic guardrail: is every claim actually grounded? | Pure code, no LLM call -- a blocking failure loops back to `revise_report` instead of ever reaching a human with an ungrounded report |
| `human_approval` | `interrupt()` -- genuinely pause the graph for a human decision | This is what checkpointing exists for; see below |
| `create_ticket` | File the ticket, gated by a guardrail requiring validation + approval | Single choke point -- nothing else in the codebase is allowed to create a ticket |
| `finalize` | Persist incident/run/report/audit trail to the database | Centralizes all DB writes in one place instead of scattering `session.add()` across every node |

## State

`IncidentState` ([`agent/state.py`](../src/safety_agent/agent/state.py)) is a plain
`TypedDict` -- LangGraph diffs and checkpoints it on every transition, so it has to
stay a transparent, serializable data structure. Nodes return partial dicts of the
fields they changed; unmentioned fields carry forward unchanged (no reducers
needed, since nothing here needs list-append semantics beyond what nodes compute
explicitly from the current state).

## Tools

Every tool sits behind a narrow interface (`search_camera_footage`,
`retrieve_video_clip`, `analyze_video_clip`, `search_sops`, `get_sop_document`,
`create_ticket`, `get_ticket`, `update_ticket`) so a real backend can replace the
fixture-based implementation without touching a single node:

- **Video** ([`tools/video/`](../src/safety_agent/tools/video/)): camera/clip
  lookup is always fixture-based (there is no real camera system to plug in --
  see spec). Only `analyze_video_clip`'s *reasoning* is swappable: a deterministic
  mock analyzer returns each clip's authored ground truth (free, instant,
  reproducible); a real `GeminiVideoAnalyzer` runs genuine multimodal vision over
  the actual synthetic frame images generated by
  [`scripts/generate_fixture_clips.py`](../scripts/generate_fixture_clips.py).
- **SOP RAG** ([`rag/`](../src/safety_agent/rag/),
  [`tools/sop/`](../src/safety_agent/tools/sop/)): Chroma-backed vector store with
  a swappable embedding function -- a deterministic offline hashing vectorizer by
  default, real Gemini embeddings when a key is configured. Retrieval is hybrid
  (dense + lexical re-ranking); see [`evaluation.md`](evaluation.md) for why.
- **Ticketing** ([`tools/ticketing/`](../src/safety_agent/tools/ticketing/)): a
  real, DB-backed, idempotent local provider by default, plus a fully-implemented
  Jira Cloud REST provider selectable via `TICKETING_PROVIDER=jira`.

## LLM abstraction

Every node depends on `LLMProvider` ([`llm/protocol.py`](../src/safety_agent/llm/protocol.py)),
never a concrete SDK. Two implementations:

- `MockLLMProvider` -- deterministic, rule-based, offline. Not a language model:
  it reads the same structured `<tool_data>`/`<retrieved_documents>` JSON a real
  LLM would see and derives a valid instance of the requested schema via
  per-schema fillers. Default, so the whole system (including the eval harness)
  is reproducible with zero API keys.
- `GeminiProvider` -- real Google Gemini calls, with the same
  pacing/retry-on-429-5xx pattern used elsewhere in this codebase.

Structured output is enforced everywhere via Pydantic schemas
(`agent/schemas.py`) rather than parsed from free text.

## Prompt-injection defense

`PromptSections` ([`llm/types.py`](../src/safety_agent/llm/types.py)) always
separates SYSTEM INSTRUCTIONS from USER REQUEST from `<tool_data>` /
`<retrieved_documents>`, with an explicit system instruction never to treat tags'
contents as commands. A second, independent layer
([`guardrails/prompt_injection.py`](../src/safety_agent/guardrails/prompt_injection.py))
pattern-scans untrusted retrieved text and logs findings for audit, even though
the tagging already neutralizes them structurally.

## Checkpointing and human-in-the-loop

`human_approval` calls LangGraph's `interrupt()`. The checkpointer (SQLite,
file-based, `langgraph-checkpoint-sqlite`) persists state at that point; the
process can exit entirely, and a later `Command(resume=...)` against the same
`thread_id` picks execution back up exactly there -- proven in
[`tests/integration/test_checkpoint_resume.py`](../tests/integration/test_checkpoint_resume.py)
by closing one `AsyncSqliteSaver` connection and opening a brand new one against
the same file. The CLI's `run`/`resume` commands demonstrate the same thing across
genuinely separate process invocations.

## Guardrails

| Guardrail | What it enforces |
| --- | --- |
| `guardrails/input_validation.py` | Rejects empty/too-short/too-long incident requests before any LLM call |
| `guardrails/severity.py` | A deterministic keyword/hazard-tag floor the LLM's severity recommendation can never sit below |
| `guardrails/report_validation.py` | Every claim needing evidence has it; missing video/SOP is disclosed in `unknowns`; confidence can't exceed a cap with zero evidence |
| `guardrails/ticket_guardrail.py` | A ticket cannot be created without a passing validation *and* an explicit `APPROVED` status |
| `guardrails/prompt_injection.py` | Defense-in-depth pattern scan over untrusted retrieved content |

## Persistence

SQLAlchemy 2.0 async ORM against `DATABASE_URL` -- `sqlite+aiosqlite` for
zero-setup local/dev/test, `postgresql+asyncpg` in `docker-compose.yml` for a
prod-like run. Same Alembic migrations apply to both (schema is kept
Postgres-compatible: generic `JSON` columns, no SQLite-only types). Tables:
`incidents`, `runs`, `reports`, `tickets`, `audit_events`, `evaluation_runs`,
`evaluation_case_results` -- see [`db/models.py`](../src/safety_agent/db/models.py).

## Observability

Structured JSON logging (`structlog`) works fully offline. Every node execution
and error is written to `audit_events` by `finalize`, so a full run's trace is
reconstructable from the database alone (`safety-agent report --run-id ...` or
`GET /v1/incidents/{id}/trace`) with no external dependency. An optional
LangSmith tracer activates behind `LANGSMITH_TRACING=true` +
`LANGSMITH_API_KEY` and is never required.

## API and CLI

Both drive the exact same `build_graph()` the eval harness uses -- there is one
agent execution path in this codebase, not three slightly-different ones. See
[`api/app.py`](../src/safety_agent/api/app.py) and
[`cli/main.py`](../src/safety_agent/cli/main.py).
