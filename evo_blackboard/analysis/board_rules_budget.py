"""Describe equal allowances separately from observed consumption."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any


def budget_report(rows: list[dict[str, Any]], *, primary_arm: str, tolerance: float,
                  seed: int) -> dict[str, Any]:
    if type(seed) is not int:
        raise ValueError("explicit integer seed required")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    execution = {}
    for arm, items in groups.items():
        metrics = [r.get("execution") for r in items]
        if not all(m is not None for m in metrics):
            execution[arm] = None  # Historical rows do not imply zero omissions/truncations.
            continue
        counters = ("trials_started", "trials_completed", "board_rounds_planned",
                    "board_rounds_executed", "board_rounds_skipped_by_rule",
                    "board_rounds_omitted_for_budget", "truncated_calls", "finish_reason_unknown_calls",
                    "reduced_completion_cap_calls", "prompt_tokens", "completion_tokens", "remaining_tokens")
        execution[arm] = {key: sum(m[key] for m in metrics) for key in counters}
        execution[arm]["mean_remaining_tokens"] = mean(m["remaining_tokens"] for m in metrics)
    primary = {(r["problem_id"], r["replicate"]): r for r in groups[primary_arm]}
    comparisons = []
    for arm, items in sorted(groups.items()):
        if arm == primary_arm:
            continue
        matched = {(r["problem_id"], r["replicate"]): r for r in items}
        if matched.keys() != primary.keys() or len(matched) != len(items) or len(primary) != len(groups[primary_arm]):
            raise ValueError("comparison units do not match uniquely")
        allowance_matches = all(primary[k]["allowance"] == matched[k]["allowance"] for k in primary)
        consumption = [abs(primary[k]["tokens"] - matched[k]["tokens"]) /
                       max(1, primary[k]["tokens"], matched[k]["tokens"]) <= tolerance for k in primary]
        comparisons.append({"treatment": primary_arm, "control": arm,
            "paired_units": len(primary), "allowance_matched": allowance_matches,
            "consumption_within_tolerance_fraction": mean(consumption),
            "all_consumption_matched": all(consumption),
            "delta_exact": mean(primary[k]["exact"] - matched[k]["exact"] for k in primary),
            "interpretation": "equal allowance comparison; unequal consumption is not exact compute matching"})
    return {"matching": "equal_predeclared_ceiling", "consumption_tolerance": tolerance,
        "arms": {arm: {"episodes": len(items), "exact_accuracy": mean(r["exact"] for r in items),
            "mean_tokens": mean(r["tokens"] for r in items), "total_tokens": sum(r["tokens"] for r in items),
            "invalid_calls": sum(r["invalid_calls"] for r in items), "retry_count": 0,
            "execution": execution[arm],
            "stop_reasons": sorted({r["stop_reason"] for r in items})} for arm, items in sorted(groups.items())},
        "comparisons": comparisons,
        "inference": "descriptive only; task-clustered confirmatory inference requires the registered analysis"}
