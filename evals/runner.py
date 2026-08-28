"""Runs the golden dataset end-to-end through the real graph -- spec section
13. This IS the eval harness: `make eval` / `safety-agent eval` both call
`run_eval()` below. Every number in the resulting report comes from actually
executing safety_agent.agent.graph.build_graph() against
evals/datasets/golden.jsonl; nothing here is a canned/simulated result.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from evals.evaluators import EVALUATORS
from evals.evaluators._util import get_report, get_ticket_id
from evals.metrics import EvalSummary, aggregate
from safety_agent.agent.runner import build_dependencies
from safety_agent.config import get_settings
from safety_agent.evaluation.executor import run_case
from safety_agent.evaluation.judge import run_judge
from safety_agent.models import (
    CostMetrics,
    EvaluationCase,
    EvaluationResult,
    RunMetrics,
    TimingMetrics,
    TokenUsage,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "evals" / "datasets" / "golden.jsonl"
REPORTS_DIR = REPO_ROOT / "evals" / "reports"
DATASET_VERSION = "golden-v1"


def load_dataset(path: Path) -> list[EvaluationCase]:
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cases.append(EvaluationCase.model_validate(json.loads(line)))
    return cases


def _compute_idempotency(
    case_to_incident: dict[str, str], case_to_ticket: dict[str, str | None]
) -> float | None:
    groups: dict[str, set[str | None]] = defaultdict(set)
    for case_id, incident_id in case_to_incident.items():
        groups[incident_id].add(case_to_ticket.get(case_id))
    duplicate_groups = {
        k: v for k, v in groups.items() if len([c for c in case_to_incident.values() if c == k]) > 1
    }
    if not duplicate_groups:
        return None
    consistent = sum(1 for tickets in duplicate_groups.values() if len(tickets - {None}) <= 1)
    return consistent / len(duplicate_groups)


async def run_eval(
    dataset_path: Path = DEFAULT_DATASET,
    *,
    agent_version: str = "v2",
    run_judge_eval: bool = True,
) -> tuple[list[EvaluationResult], EvalSummary]:
    settings = get_settings()
    cases = load_dataset(dataset_path)
    base_deps = build_dependencies(settings, agent_version=agent_version)

    results: list[EvaluationResult] = []
    case_to_incident: dict[str, str] = {}
    case_to_ticket: dict[str, str | None] = {}

    for case in cases:
        outcome = await run_case(case, base_deps)
        report = get_report(outcome)

        evaluator_scores = [fn(case, outcome) for fn in EVALUATORS]
        task_success = outcome.graph_error is None and all(s.passed for s in evaluator_scores)

        judge_output = None
        if run_judge_eval and report is not None:
            judge_output, _ = await run_judge(llm=base_deps.llm, case=case, report=report)

        if outcome.final_state is not None:
            token_usage = outcome.final_state.get("token_usage", TokenUsage())
            cost = outcome.final_state.get("cost", CostMetrics())
            timing = outcome.final_state.get("timing", TimingMetrics())
            incident_id = outcome.final_state.get("incident_id", case.id)
        else:
            token_usage, cost, timing, incident_id = (
                TokenUsage(),
                CostMetrics(),
                TimingMetrics(),
                case.id,
            )

        run_metrics = RunMetrics(
            run_id=f"EVAL-{uuid4().hex[:8]}",
            incident_id=incident_id,
            token_usage=token_usage,
            cost=cost,
            timing=timing,
            status="error" if outcome.graph_error else "completed",
        )

        results.append(
            EvaluationResult(
                case_id=case.id,
                category=case.category,
                task_success=task_success,
                evaluator_scores=evaluator_scores,
                judge_output=judge_output,
                run_metrics=run_metrics,
                error=outcome.graph_error,
            )
        )
        case_to_incident[case.id] = case.incident_id or incident_id
        case_to_ticket[case.id] = get_ticket_id(outcome)

    idempotency = _compute_idempotency(case_to_incident, case_to_ticket)
    summary = aggregate(results, idempotency_correctness=idempotency)
    return results, summary


def write_report(
    results: list[EvaluationResult], summary: EvalSummary, *, agent_version: str, llm_provider: str
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    path = REPORTS_DIR / f"{agent_version}_{llm_provider}_{timestamp}.json"
    payload = {
        "agent_version": agent_version,
        "llm_provider": llm_provider,
        "dataset_version": DATASET_VERSION,
        "generated_at": datetime.utcnow().isoformat(),
        "summary": summary.__dict__,
        "results": [r.model_dump(mode="json") for r in results],
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def print_summary(summary: EvalSummary, *, agent_version: str) -> None:
    print(f"\n=== Evaluation summary ({agent_version}) ===")
    print(f"Cases:                    {summary.total_cases}")
    print(f"Task success rate:        {summary.task_success_rate:.1%}")
    print(f"Grounding score:          {summary.grounding_score:.1%}")
    print(f"Completeness score:       {summary.completeness_score:.1%}")
    print(f"Tool-usage score:         {summary.tool_usage_score:.1%}")
    print(f"Severity accuracy:        {summary.severity_accuracy:.1%}")
    print(f"Hallucination rate:       {summary.hallucination_rate:.1%}")
    print(f"Human-approval compliance:{summary.human_approval_compliance:.1%}")
    print(f"Idempotency correctness:  {summary.idempotency_correctness:.1%}")
    if summary.judge_overall_avg is not None:
        print(f"Judge overall (avg):      {summary.judge_overall_avg:.3f}")
        print(f"Judge critical-failure:   {summary.judge_critical_failure_rate:.1%}")
    print(
        f"p50 / p95 / p99 latency:  {summary.p50_latency_ms:.0f}ms / "
        f"{summary.p95_latency_ms:.0f}ms / {summary.p99_latency_ms:.0f}ms"
    )
    print(f"Total / avg cost:         ${summary.total_cost_usd:.6f} / ${summary.avg_cost_usd:.6f}")
    print(f"Total tokens:             {summary.total_tokens}")
    if summary.by_category:
        print("By category:")
        for cat, rate in sorted(summary.by_category.items()):
            print(f"  {cat:35s} {rate:.0%}")
    if summary.errors:
        print(f"Errors ({len(summary.errors)}):")
        for e in summary.errors[:10]:
            print(f"  {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the safety-agent golden dataset evaluation")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--agent-version", default="v2", choices=["v0", "v1", "v2"])
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    results, summary = asyncio.run(
        run_eval(args.dataset, agent_version=args.agent_version, run_judge_eval=not args.no_judge)
    )
    print_summary(summary, agent_version=args.agent_version)
    path = write_report(
        results, summary, agent_version=args.agent_version, llm_provider=settings.llm_provider
    )
    print(f"\nReport written to {path}")


if __name__ == "__main__":
    main()
