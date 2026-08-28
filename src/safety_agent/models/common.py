from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from safety_agent.models.enums import ErrorCategory, NodeName
from safety_agent.utils.time import utcnow


class TimeWindow(BaseModel):
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def check_order(self) -> TimeWindow:
        if self.end <= self.start:
            raise ValueError("time_window.end must be after time_window.start")
        return self

    @property
    def duration_seconds(self) -> float:
        return (self.end - self.start).total_seconds()


class TokenUsage(BaseModel):
    """Token accounting for a single model call. Aggregated per-node and per-run."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class CostMetrics(BaseModel):
    """Estimated dollar cost, computed from TokenUsage via config/pricing.yaml.
    Never hardcode a $ figure outside the pricing calculator."""

    input_cost_usd: float = Field(default=0.0, ge=0)
    output_cost_usd: float = Field(default=0.0, ge=0)
    model_calls: int = Field(default=0, ge=0)

    @property
    def total_cost_usd(self) -> float:
        return round(self.input_cost_usd + self.output_cost_usd, 8)

    def __add__(self, other: CostMetrics) -> CostMetrics:
        return CostMetrics(
            input_cost_usd=self.input_cost_usd + other.input_cost_usd,
            output_cost_usd=self.output_cost_usd + other.output_cost_usd,
            model_calls=self.model_calls + other.model_calls,
        )


class NodeTiming(BaseModel):
    node: str
    duration_ms: float = Field(ge=0)
    started_at: datetime
    ended_at: datetime


class TimingMetrics(BaseModel):
    node_timings: list[NodeTiming] = Field(default_factory=list)

    @property
    def total_duration_ms(self) -> float:
        return sum(t.duration_ms for t in self.node_timings)

    def with_node(self, timing: NodeTiming) -> TimingMetrics:
        return TimingMetrics(node_timings=[*self.node_timings, timing])


class AgentError(BaseModel):
    error_id: str = Field(default_factory=lambda: str(uuid4()))
    category: ErrorCategory
    node: NodeName | str
    message: str
    retryable: bool = False
    retry_count: int = 0
    timestamp: datetime = Field(default_factory=utcnow)
    trace_id: str | None = None
