"""Regression gate -- spec section 18. Compares a current eval report
against a stored baseline summary using evals/thresholds.yaml, and exits
non-zero (for CI) if any metric regresses beyond its allowed threshold.

Run: python -m evals.regression --baseline evals/baselines/v2.json \
    --current evals/reports/<file>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
THRESHOLDS_PATH = REPO_ROOT / "evals" / "thresholds.yaml"

_LOWER_IS_BETTER = {
    "hallucination_rate",
    "p95_latency_ms",
    "p50_latency_ms",
    "avg_cost_usd",
    "total_cost_usd",
}

# These are measured in seconds/dollars with no fixed scale, so their
# threshold is a *relative* (percentage) allowance -- e.g. 0.25 means "up to
# 25% worse than baseline". The proportion metrics (rates/scores in [0, 1])
# use an *absolute* point-difference threshold instead -- e.g. -0.02 means
# "allowed to drop by 2 percentage points" -- see evals/thresholds.yaml.
_RELATIVE_METRICS = {"p95_latency_ms", "p50_latency_ms", "avg_cost_usd", "total_cost_usd"}


def load_summary(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("summary", data)


def compare(baseline: dict, current: dict, thresholds: dict) -> tuple[bool, list[dict]]:
    rows = []
    all_ok = True
    for metric, threshold in thresholds.items():
        if metric not in baseline or metric not in current:
            continue
        base_val = baseline[metric]
        cur_val = current[metric]
        if base_val is None or cur_val is None:
            continue

        if metric in _RELATIVE_METRICS:
            delta = (
                (cur_val - base_val) / base_val
                if base_val
                else (0.0 if cur_val == 0 else float("inf"))
            )
        else:
            delta = cur_val - base_val

        ok = delta <= threshold if metric in _LOWER_IS_BETTER else delta >= threshold
        all_ok = all_ok and ok
        rows.append(
            {"metric": metric, "baseline": base_val, "current": cur_val, "delta": delta, "ok": ok}
        )
    return all_ok, rows


def print_table(rows: list[dict]) -> None:
    header = f"{'metric':28s} {'baseline':>12s} {'current':>12s} {'delta':>12s}  status"
    print(header)
    print("-" * len(header))
    for row in rows:
        status = "OK" if row["ok"] else "REGRESSION"
        print(
            f"{row['metric']:28s} {row['baseline']:>12.4f} {row['current']:>12.4f} "
            f"{row['delta']:>+12.4f}  {status}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare an eval report against a baseline")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    args = parser.parse_args()

    thresholds = yaml.safe_load(THRESHOLDS_PATH.read_text(encoding="utf-8"))["thresholds"]
    baseline = load_summary(args.baseline)
    current = load_summary(args.current)

    ok, rows = compare(baseline, current, thresholds)
    print_table(rows)
    print(f"\nRegression gate: {'PASSED' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
