"""Spec section 18 (regression gate) and section 25 ("Evaluation tests").
Proves evals/regression.py correctly passes an unchanged run against its own
baseline and correctly fails a genuinely worse run."""

from __future__ import annotations

from evals.regression import compare

_THRESHOLDS = {
    "task_success_rate": -0.02,
    "grounding_score": -0.02,
    "hallucination_rate": 0.02,
    "p95_latency_ms": 0.25,
    "avg_cost_usd": 0.20,
}


def test_identical_summary_passes_the_gate():
    baseline = {
        "task_success_rate": 0.95,
        "grounding_score": 0.9,
        "hallucination_rate": 0.05,
        "p95_latency_ms": 100.0,
        "avg_cost_usd": 0.01,
    }
    ok, rows = compare(baseline, dict(baseline), _THRESHOLDS)
    assert ok
    assert all(r["ok"] for r in rows)


def test_task_success_regression_is_caught():
    baseline = {"task_success_rate": 0.95, "grounding_score": 0.9, "hallucination_rate": 0.05}
    current = {"task_success_rate": 0.80, "grounding_score": 0.9, "hallucination_rate": 0.05}
    ok, rows = compare(baseline, current, _THRESHOLDS)
    assert not ok
    failing = {r["metric"] for r in rows if not r["ok"]}
    assert "task_success_rate" in failing


def test_hallucination_increase_is_caught():
    baseline = {"hallucination_rate": 0.02}
    current = {"hallucination_rate": 0.10}
    ok, rows = compare(baseline, current, _THRESHOLDS)
    assert not ok
    assert rows[0]["metric"] == "hallucination_rate"


def test_small_latency_increase_within_threshold_passes():
    baseline = {"p95_latency_ms": 100.0}
    current = {"p95_latency_ms": 110.0}  # +10%, threshold allows +25%
    ok, _ = compare(baseline, current, _THRESHOLDS)
    assert ok


def test_large_latency_increase_beyond_threshold_fails():
    baseline = {"p95_latency_ms": 100.0}
    current = {"p95_latency_ms": 200.0}  # +100%, threshold allows +25%
    ok, _ = compare(baseline, current, _THRESHOLDS)
    assert not ok
