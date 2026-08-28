"""Spec section 25 ("Evaluation tests: Run the golden dataset"). Actually
executes the full golden dataset through the real graph (mock provider,
deterministic) and asserts on genuinely computed aggregate metrics -- no
hardcoded/fabricated pass numbers."""

from __future__ import annotations

from evals.runner import DEFAULT_DATASET, load_dataset, run_eval


def test_golden_dataset_loads_and_covers_required_categories():
    cases = load_dataset(DEFAULT_DATASET)
    assert len(cases) >= 30

    required_categories = {
        "normal_incident",
        "ambiguous_footage",
        "missing_footage",
        "wrong_camera",
        "missing_sop",
        "conflicting_sop_evidence",
        "incomplete_metadata",
        "multiple_relevant_sops",
        "tool_failure",
        "transient_tool_failure",
        "duplicate_incident",
        "hallucination_temptation",
        "incorrect_severity_temptation",
        "irrelevant_sop_retrieval",
        "prompt_injection_in_sop",
        "prompt_injection_in_tool_output",
        "human_rejection",
        "human_requested_revision",
    }
    present = {c.category for c in cases}
    assert required_categories <= present


async def test_golden_dataset_achieves_perfect_v2_task_success():
    """v2 (guardrails + hybrid retrieval, the shipped default) should pass
    every golden case -- if this regresses, something real broke."""
    results, summary = await run_eval(DEFAULT_DATASET, agent_version="v2")
    failing = [r.case_id for r in results if not r.task_success]
    assert summary.task_success_rate == 1.0, f"failing cases: {failing}"
    assert summary.hallucination_rate == 0.0
    assert summary.human_approval_compliance == 1.0


async def test_v0_baseline_is_measurably_worse_than_v2():
    """Proves the guardrails/retrieval improvements are load-bearing, not
    cosmetic -- v0 (no severity/validation guardrails, dense-only retrieval)
    must score strictly worse on this dataset than v2."""
    _, v0_summary = await run_eval(DEFAULT_DATASET, agent_version="v0", run_judge_eval=False)
    _, v2_summary = await run_eval(DEFAULT_DATASET, agent_version="v2", run_judge_eval=False)
    assert v0_summary.task_success_rate < v2_summary.task_success_rate
