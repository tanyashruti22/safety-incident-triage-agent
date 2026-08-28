"""Loads versioned prompt templates from prompts/*.txt -- spec section 32.
Every node records which prompt version it used in state["prompt_versions"]
so each run (and each eval report) is reproducible and diffable across
prompt changes.
"""

from __future__ import annotations

from functools import lru_cache

from safety_agent.config import get_settings


@lru_cache
def load_prompt(version: str) -> str:
    path = get_settings().prompts_dir / f"{version}.txt"
    return path.read_text(encoding="utf-8").strip()
