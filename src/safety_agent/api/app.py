"""FastAPI application -- spec section 22. `uvicorn safety_agent.api.app:app`
or `docker compose up` (see Dockerfile) both serve this. The compiled graph
and its checkpointer connection are opened once at startup (lifespan) and
shared by every request -- see api/state.py.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from safety_agent.agent.graph import build_graph
from safety_agent.agent.runner import build_dependencies
from safety_agent.api.incidents import router as incidents_router
from safety_agent.api.middleware import RequestIDMiddleware
from safety_agent.api.schemas import HealthResponse, ReadyResponse
from safety_agent.api.state import AppState
from safety_agent.api.trends import router as trends_router
from safety_agent.config import get_settings
from safety_agent.observability import configure_logging

__version__ = "0.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    deps = build_dependencies(settings)

    async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path) as checkpointer:
        graph = build_graph(deps, checkpointer=checkpointer)
        app.state.safety_agent = AppState(graph=graph, deps=deps)
        yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Safety Incident Triage Agent API",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(RequestIDMiddleware)
    app.include_router(incidents_router)
    app.include_router(trends_router)

    # Web approval dashboard -- a plain static page (no build step) that
    # talks to this same API. Mounted last so it never shadows an API route.
    web_dir = get_settings().repo_root / "web"
    if web_dir.exists():
        app.mount("/ui", StaticFiles(directory=str(web_dir), html=True), name="ui")

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request, exc: RequestValidationError):  # noqa: ANN001, ANN202
        request_id = getattr(request.state, "request_id", "unknown")
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": str(exc), "request_id": request_id},
        )

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @app.get("/ready", response_model=ReadyResponse, tags=["meta"])
    async def ready() -> ReadyResponse:
        checks = {"database": False, "sop_store": False}
        try:
            from sqlalchemy import text

            from safety_agent.db.base import get_sessionmaker

            async with get_sessionmaker()() as session:
                await session.execute(text("SELECT 1"))
            checks["database"] = True
        except Exception:  # noqa: BLE001
            pass
        try:
            from safety_agent.rag.factory import get_sop_store

            checks["sop_store"] = get_sop_store().count() > 0
        except Exception:  # noqa: BLE001
            pass
        return ReadyResponse(ready=all(checks.values()), checks=checks)

    return app


app = create_app()
