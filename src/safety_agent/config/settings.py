"""Central, typed application configuration.

Every setting has a safe default so the whole system runs with zero external
credentials (LLM_PROVIDER=mock, sqlite DB, hash embeddings). Real providers
(Gemini, Jira, Postgres, LangSmith) are opt-in via environment variables.
Never hardcode pricing, prompts, or thresholds here -- those live in their
own versioned config files (config/pricing.yaml, prompts/*.txt, thresholds).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "test", "ci", "production"] = "development"

    # --- LLM ---
    llm_provider: Literal["mock", "gemini"] = "mock"
    model_name: str = "gemini-3.6-flash"
    judge_model_name: str = "gemini-3.6-flash"
    temperature: float = 0.0
    gemini_api_key: str | None = None
    llm_min_call_interval_seconds: float = 0.0
    llm_max_attempts: int = 4

    # --- Embeddings ---
    embedding_provider: Literal["hash", "gemini"] = "hash"
    embedding_model_name: str = "models/gemini-embedding-001"
    embedding_dim: int = 256

    # --- Database ---
    database_url: str = "sqlite+aiosqlite:///./data/safety_agent.db"

    # --- Checkpointing ---
    checkpoint_db_path: str = "./data/checkpoints.db"

    # --- Vector store ---
    chroma_persist_dir: str = "./data/chroma"

    # --- Ticketing ---
    ticketing_provider: Literal["local", "jira"] = "local"
    jira_base_url: str | None = None
    jira_email: str | None = None
    jira_api_token: str | None = None
    jira_project_key: str = "SAFE"

    # --- Notifications ---
    slack_webhook_url: str | None = None
    slack_notify_min_severity: Literal["minor", "moderate", "serious", "critical"] = "serious"

    # --- API ---
    api_key: str = "dev-local-api-key"
    rate_limit_per_minute: int = 60

    # --- Observability ---
    log_level: str = "INFO"
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "safety-incident-agent"

    # --- Evaluation ---
    max_report_revisions: int = 2

    @property
    def repo_root(self) -> Path:
        return REPO_ROOT

    @property
    def pricing_config_path(self) -> Path:
        return REPO_ROOT / "config" / "pricing.yaml"

    @property
    def prompts_dir(self) -> Path:
        return REPO_ROOT / "prompts"


@lru_cache
def get_settings() -> Settings:
    return Settings()
