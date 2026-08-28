from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from safety_agent.config import get_settings
from safety_agent.models.common import CostMetrics, TokenUsage


@lru_cache
def _load_pricing_table() -> dict[str, dict[str, float]]:
    path: Path = get_settings().pricing_config_path
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["models"]


def calculate_cost(model: str, usage: TokenUsage) -> CostMetrics:
    table = _load_pricing_table()
    rates = table.get(model, table.get("mock", {"input_per_1m": 0.0, "output_per_1m": 0.0}))
    input_cost = usage.input_tokens / 1_000_000 * rates["input_per_1m"]
    output_cost = usage.output_tokens / 1_000_000 * rates["output_per_1m"]
    return CostMetrics(input_cost_usd=input_cost, output_cost_usd=output_cost, model_calls=1)
