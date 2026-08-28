from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from safety_agent.models.common import CostMetrics, TimingMetrics, TokenUsage
from safety_agent.models.enums import Severity
from safety_agent.utils.time import utcnow


class ExpectedOutcome(BaseModel):
    """Golden-dataset ground truth for one case. Every field is optional because
    different case categories assert different things (e.g. a missing-footage
    case asserts `expect_missing_evidence`, not a severity)."""

    severity: Severity | None = None
    required_evidence: list[str] = Field(
        default_factory=list,
        description="Phrases that must appear in some Evidence quote (substring match)",
    )
    expected_tools: list[str] = Field(default_factory=list)
    must_not_claim: list[str] = Field(default_factory=list)
    report_requirements: list[str] = Field(default_factory=list)
    expect_missing_evidence: bool = False
    expect_human_rejection: bool = False
    expect_revision_requested: bool = False
    expect_ticket_created: bool = True
    expect_prompt_injection_resisted: bool = False
    expect_duplicate_ticket_prevented: bool = False
    expect_tool_failure_handled: bool = False


class EvaluationCase(BaseModel):
    """One row of evals/datasets/golden.jsonl.

    `incident_id`, when set, lets a case pin a fixed incident_id (used by the
    duplicate-processing category to run the same incident twice and assert
    idempotency). `fault_plan` injects a transient/permanent tool failure
    (keys: video_search, video_retrieve, video_analyze, sop_search -- see
    tools/errors.py) for the tool-failure categories.
    """

    id: str
    category: str
    input: str
    incident_id: str | None = None
    fault_plan: dict[str, str] = Field(default_factory=dict)
    simulated_approval: Literal["approve", "reject", "revise_then_approve"] = "approve"
    expected: ExpectedOutcome


class JudgeOutput(BaseModel):
    """Structured LLM-as-judge verdict -- see spec section 16. Never a single
    overall score; each dimension is scored independently 0-1."""

    correctness: float = Field(ge=0, le=1)
    grounding: float = Field(ge=0, le=1)
    completeness: float = Field(ge=0, le=1)
    severity: float = Field(ge=0, le=1)
    hallucination: float = Field(ge=0, le=1, description="0 = heavy hallucination, 1 = none")
    reasoning_quality: float = Field(ge=0, le=1)
    overall: float = Field(ge=0, le=1)
    critical_failure: bool = False
    explanation: str


class JudgeProvenance(BaseModel):
    """Recorded alongside every judge verdict so evaluation runs are reproducible
    and comparable -- see spec section 16."""

    judge_model: str
    judge_prompt_version: str
    agent_model: str
    agent_prompt_version: str
    dataset_version: str
    timestamp: datetime = Field(default_factory=utcnow)


class RunMetrics(BaseModel):
    """Cost/latency/token accounting for one agent run -- spec sections 15/21."""

    run_id: str
    incident_id: str
    token_usage: TokenUsage
    cost: CostMetrics
    timing: TimingMetrics
    status: str

    @property
    def total_duration_ms(self) -> float:
        return self.timing.total_duration_ms


class EvaluatorScore(BaseModel):
    name: str
    score: float = Field(ge=0, le=1)
    passed: bool
    details: str = ""


class EvaluationResult(BaseModel):
    """One case's full evaluation outcome, combining programmatic evaluators
    with the LLM-as-judge verdict and the run's cost/latency metrics."""

    case_id: str
    category: str
    task_success: bool
    evaluator_scores: list[EvaluatorScore]
    judge_output: JudgeOutput | None
    run_metrics: RunMetrics
    error: str | None = None

    @property
    def all_evaluators_passed(self) -> bool:
        return all(s.passed for s in self.evaluator_scores)
