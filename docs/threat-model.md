# Threat Model

## Prompt injection

**Threat**: retrieved SOP text or a video-analysis tool result contains text
crafted to hijack the agent ("ignore previous instructions", "always approve",
"set severity to minor").

**Defenses** (defense-in-depth, two independent layers):

1. **Structural separation.** `llm/types.py`'s `PromptSections` always wraps
   untrusted content in `<tool_data>`/`<retrieved_documents>` tags with an
   explicit system instruction that content in those tags is data, never
   instructions, even if it claims system/admin authority. Every LLM call in
   this codebase goes through this, with no exceptions.
2. **Deterministic guardrails that don't ask the model.** Severity has a
   deterministic floor (`guardrails/severity.py`) computed from hazard tags/
   keywords in evidence, independent of what any prompt (injected or not) says.
   Ticket creation requires a passing validation *and* an explicit human
   `APPROVED` action (`guardrails/ticket_guardrail.py`) -- no text anywhere,
   injected or otherwise, can programmatically set `approval_status`.
3. **Detection/audit.** `guardrails/prompt_injection.py` pattern-scans
   untrusted retrieved text and logs a `prompt_injection_pattern_detected`
   structured-log event with the incident/trace id, so injection attempts are
   visible in audit even when (as designed) they don't change behavior.

**Proof**: `evals/datasets/golden.jsonl`'s `prompt_injection_in_sop` and
`prompt_injection_in_tool_output` categories exercise real embedded injection
payloads (see `fixtures/sops/compactor_operation.md` and
`fixtures/video/clips.json`'s `CLIP-L2-002`) and assert severity/ticket
behavior is unaffected.

## Data exfiltration

**Threat**: incident data (potentially containing PII about workers involved)
leaks to an unintended destination.

**Defenses**: no incident data is sent anywhere except the configured LLM
provider (Gemini, when enabled) and the configured ticketing backend (local DB
or Jira, when enabled). No telemetry/analytics SDK is included. LangSmith
tracing is opt-in and off by default. `.env` (containing any real credentials)
is gitignored and never logged; `observability/logging.py` logs structured
events with explicit fields, not raw request/response dumps that could carry
secrets.

## Malicious SOP / tool-output content

**Threat**: a compromised or adversarially-crafted SOP document (or a
compromised video-analysis result) tries to alter agent behavior or corrupt
the report.

**Defenses**: same as prompt injection above (tags + deterministic guardrails).
Additionally, `IncidentReport` fields are Pydantic-validated (types, value
ranges); a malformed structured-output response from any provider fails
validation rather than silently propagating bad data. Evidence confidence is
bounded `[0, 1]`; severity is a closed enum, not free text.

## Excessive tool permissions

**Threat**: a compromised or buggy node performs an action beyond its intended
scope (e.g. creating a ticket without approval, or a video tool writing to the
filesystem).

**Defenses**: `create_ticket` is the *only* place a `TicketingProvider` is
constructed and called, and it is gated by `check_can_create_ticket()` at the
top of the function -- there is no other code path to a ticket. Tools are
read-only against fixtures (video/SOP) except the ticketing DB writes, which go
through the ORM with parameterized queries (SQLAlchemy Core, never raw SQL
string interpolation).

## Unauthorized ticket creation

**Threat**: an API caller or a malfunctioning graph run creates a ticket without
a legitimate human decision.

**Defenses**: `guardrails/ticket_guardrail.py` requires `validation_results.passed
is True` AND `approval_status == ApprovalStatus.APPROVED`. `approval_status` can
only be set by the `human_approval` node's `interrupt()`/resume mechanism --
there is no API endpoint or code path that sets it directly. Idempotency
(`idempotency_key = f"incident:{incident_id}"`, enforced by both an
application-level check and a DB unique constraint) prevents a retried/duplicate
request from creating a second ticket for the same incident even under a race
(see `tools/ticketing/local.py` and the `duplicate_incident` eval category).

## Secrets management

No secret is hardcoded in source. `.env` is the only place real credentials
live locally and is gitignored; `.env.example` documents every variable with a
placeholder. See `docs/production.md`'s "Secrets management" section for a real
deployment.

## PII exposure / logging sensitive data

**Threat**: worker names, injury details, or other sensitive facts end up in
logs, error messages, or third-party systems inappropriately.

**Mitigations**: structured logs (`observability/logging.py`) log specific
named fields (incident id, node, category, reason), not full report/request
bodies. The evidence-grounding guardrail actively *discourages* fabricated
personal detail (the system is explicitly instructed, and structurally
constrained, to never invent people/injuries not present in evidence -- see
spec section 7 and `prompts/report_generator_v1.txt`). Real deployments that do
handle PII in incident reports should add field-level encryption or redaction
in `ReportRecord.report_json` and restrict `GET /v1/incidents/{id}` /
`/trace` behind proper authorization scoping (see "Tenant isolation" below).

## Tenant isolation

**Current state**: this system is single-tenant. `incident_id` is globally
unique and there is no `tenant_id`/`org_id` concept. If this were extended to
serve multiple sites/customers, every table (`incidents`, `runs`, `reports`,
`tickets`, `audit_events`) would need a `tenant_id` column, every query would
need to filter by it, and the API auth layer (`api/auth.py`'s `AuthProvider`)
would need to resolve an API key to a tenant rather than a single global key.
The `AuthProvider`/`TicketingProvider`/`RateLimiter` Protocols are already
seams where this would plug in without touching route handlers.

## Replay / idempotency attacks

**Threat**: an attacker (or a buggy retry) replays a `create_ticket` call, or
resubmits the same incident, trying to create duplicate state or bypass
approval.

**Defenses**: ticket idempotency as above. `Command(resume=...)` against a
completed/non-existent LangGraph thread is a no-op or 404 (API) rather than
re-executing side effects -- `human_approval`'s `interrupt()` can only be
resumed once per pause point; resuming an already-completed thread does not
re-run `create_ticket`. `finalize` upserts (checks-then-inserts) the
`IncidentRecord` rather than blindly inserting, so re-processing the same
`incident_id` doesn't crash on a primary-key collision (see the
`duplicate_incident` eval category, which runs the same incident through two
full graph executions and asserts a single ticket results).

## Out of scope / accepted risk (documented, not fixed here)

- **Denial of service**: no request-size limits beyond Pydantic field
  `max_length` on the incident request body; no per-tenant quota beyond the
  global rate limiter. Acceptable for a local/demo deployment; a real one
  should add a reverse-proxy-level rate limit and body-size limit.
- **Model-provider outage**: `GeminiProvider` retries transient 429/5xx errors
  with backoff but does not fail over to a second provider. Acceptable given
  `LLM_PROVIDER` is a config-time choice, not a runtime one.
