# Production Considerations

## Deployment topology (documented, not all runnable on this machine)

```
Client (CLI / web UI / other service)
        |
        v
   FastAPI (safety_agent.api.app)  <-- one process holds the compiled graph
        |                              + one checkpointer connection
        v
   LangGraph StateGraph
        |
        +--> LLMProvider (mock | Gemini)
        +--> VideoTool (fixtures + mock/Gemini-vision analyzer)
        +--> SOPTool (Chroma + hash/Gemini embeddings)
        +--> TicketingProvider (local DB-backed | Jira)
        |
        v
   PostgreSQL (durable state)  +  SQLite checkpoint file  +  Chroma (local dir)
```

`docker-compose.yml` runs the API + Postgres. It was written to the same
correctness bar as the rest of this project but **could not be executed on the
machine this was built on** (no Docker installed there) -- treat it as reviewed,
not load-tested, until you run `docker compose up --build` yourself.

## Scaling considerations

- **API process**: stateless per-request except for the shared compiled graph
  object and checkpointer connection opened at startup (`api/app.py`'s
  `lifespan`). Horizontal scaling requires the checkpointer to point at a
  shared backend (Postgres, via `langgraph-checkpoint-postgres`) instead of a
  local SQLite file, so any instance can resume any thread. This is a
  configuration change, not a code change -- `build_graph()` takes any
  `BaseCheckpointSaver`.
- **Long-running graph work**: today, `POST /v1/incidents` runs the graph
  synchronously within the request (parse -> ... -> pause-for-approval is fast
  since it's mostly deterministic tool calls plus a few LLM calls). If per-node
  latency grows (e.g. a slow real vision model), move execution behind a task
  queue (Celery/RQ/Temporal) and have the endpoint return `202 Accepted` with a
  poll/webhook, rather than blocking the request.
- **Database**: Postgres via `asyncpg`, connection-pooled by SQLAlchemy's async
  engine. `audit_events` grows unboundedly with usage -- partition or archive by
  `timestamp` once volume warrants it.
- **Vector store**: Chroma's local persistent mode is fine for a corpus of
  dozens to low-thousands of SOP chunks. At real scale, move to a hosted vector
  DB (Chroma server mode, pgvector, or a managed service) -- the `SOPVectorStore`
  interface doesn't change, only its backend.
- **Rate limiting**: the shipped `InMemoryTokenBucket` is per-process and
  resets on restart -- adequate for a single instance, not for multiple. Behind
  a real deployment, back it with Redis (the `RateLimiter` Protocol is the seam).
- **Video/vision cost**: real Gemini vision calls are the most expensive part of
  a real run. Cache `analyze_video_clip` results by `(clip_id, model_version)`
  if the same clip is ever re-analyzed.

## Configuration

All configuration is environment variables (`.env`, see `.env.example`) read
once into a cached `Settings` object (`config/settings.py`). No secrets are
hardcoded anywhere in source; `.env` is gitignored. Key knobs:

| Variable | Effect |
| --- | --- |
| `LLM_PROVIDER` | `mock` (default, offline) or `gemini` (real, needs `GEMINI_API_KEY`) |
| `EMBEDDING_PROVIDER` | `hash` (default, offline) or `gemini` (real) |
| `DATABASE_URL` | `sqlite+aiosqlite:///...` (default) or `postgresql+asyncpg://...` |
| `TICKETING_PROVIDER` | `local` (default, real DB-backed) or `jira` (real Jira Cloud REST) |
| `API_KEY` | Static API key checked by every `/v1/*` route |
| `RATE_LIMIT_PER_MINUTE` | Token-bucket capacity/refill rate |
| `LANGSMITH_TRACING` | `true` to enable optional LangSmith tracing (never required) |

## Migrations

Alembic manages schema against whatever `DATABASE_URL` points at. Run
`alembic upgrade head` as a deploy step (the Docker entrypoint does this
automatically) -- the application itself never auto-migrates at runtime, which
would be surprising and unsafe in a multi-instance deployment.

## Secrets management

Never commit `.env`. In a real deployment, inject `GEMINI_API_KEY`,
`JIRA_API_TOKEN`, `LANGSMITH_API_KEY`, `API_KEY`, and `DATABASE_URL` (with
credentials) via your platform's secret store (e.g. AWS Secrets Manager, GCP
Secret Manager, Kubernetes Secrets) rather than plain environment variables in
a compose/manifest file where avoidable.

## Known limitations

- The API executes the graph synchronously per request; there is no background
  worker/task queue yet (see "Scaling considerations" above).
- `InMemoryTokenBucket` and the SQLite checkpointer are single-process --
  fine for local/demo use, not for a multi-instance deployment without the
  swaps noted above.
- The hash-based SOP embedding is a real but simple bag-of-words/n-grams
  vectorizer, not a trained neural embedding; retrieval quality on a much
  larger or more linguistically diverse SOP corpus would benefit from a real
  embedding model (`EMBEDDING_PROVIDER=gemini`, or plug in another provider
  behind the same `EmbeddingProvider` Protocol).
- Docker/docker-compose are written correctly but unverified on this machine
  (no Docker available in the build environment).
- Video "footage" is entirely fixture-based (synthetic, generated frames) --
  there is no real camera integration, by design (see spec and
  `docs/architecture.md`); a production deployment would replace
  `VideoTool`'s data source while keeping its method signatures.

## Future improvements

- Background task queue for long-running/expensive node work.
- Postgres-backed LangGraph checkpointer for multi-instance deployments.
- Redis-backed rate limiter.
- A real embedding model option that doesn't require a network call
  (e.g. a small local sentence-transformer) as a third `EmbeddingProvider`.
- Per-tenant isolation if this ever serves multiple sites/customers (see
  `docs/threat-model.md`).
