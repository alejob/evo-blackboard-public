"""Paired, task- and evolution-replicate-clustered cooperation comparisons."""
from __future__ import annotations

import random
from statistics import mean
from typing import Any


def paired_comparison(
    rows: list[dict[str, Any]], treatment: str, control: str, *, seed: int,
    bootstrap_samples: int, consumption_tolerance: float,
) -> dict[str, Any]:
    indexed: dict[tuple[str, int], dict[str, dict]] = {}
    for row in rows:
        if row["arm"] not in {treatment, control}:
            continue
        key = (row["problem_id"], row["replicate"])
        if row["arm"] in indexed.setdefault(key, {}):
            raise ValueError("duplicate task-replicate-arm row")
        indexed[key][row["arm"]] = row
    if not indexed or any(set(pair) != {treatment, control} for pair in indexed.values()):
        raise ValueError("paired comparison requires every registered arm observation")
    tasks = sorted({task for task, _ in indexed})
    replicas = sorted({replica for _, replica in indexed})
    if len(indexed) != len(tasks) * len(replicas):
        raise ValueError("incomplete task by replicate rectangle")
    deltas = {key: int(pair[treatment]["exact"]) - int(pair[control]["exact"])
              for key, pair in indexed.items()}
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(bootstrap_samples):
        sampled_tasks = rng.choices(tasks, k=len(tasks))
        sampled_replicas = rng.choices(replicas, k=len(replicas))
        samples.append(mean(deltas[(task, replica)] for task in sampled_tasks for replica in sampled_replicas))
    samples.sort()
    comparable = []
    for pair in indexed.values():
        a, b = pair[treatment], pair[control]
        if a["token_budget"] != b["token_budget"]:
            raise ValueError("unequal token allowances invalidate comparison")
        comparable.append(abs(a["tokens"] - b["tokens"]) <= consumption_tolerance * a["token_budget"])
    low, high = samples[int(0.025 * bootstrap_samples)], samples[min(len(samples) - 1, int(0.975 * bootstrap_samples))]
    return {"treatment": treatment, "control": control, "delta_exact": mean(deltas.values()),
        "ci95": [low, high], "tasks": len(tasks), "evolution_replicates": len(replicas),
        "paired_units": len(indexed), "bootstrap": "crossed_task_and_evolution_replicate",
        "allowance_matched": True, "realized_consumption_within_tolerance_fraction": mean(comparable),
        "positive_interval": low > 0,
        "interpretation": "exploratory paired interval; not multiplicity-adjusted or proof of emergence"}


def summarize_arms(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        selected = [r for r in rows if r["arm"] == arm]
        calls = sum(r["calls"] for r in selected)
        timings = [r["metrics"].get("coordination_fraction") for r in selected
                   if r["metrics"].get("coordination_fraction") is not None]
        result[arm] = {"episodes": len(selected), "exact_accuracy": mean(r["exact"] for r in selected),
            "mean_tokens": mean(r["tokens"] for r in selected),
            "parse_or_protocol_failure_rate": sum(r["invalid_calls"] for r in selected) / calls if calls else 1.0,
            "mean_cross_worker_improvements": mean(r["metrics"]["cross_worker_improvements"] for r in selected),
            "mean_selected_lineage_workers": mean(r["metrics"]["selected_lineage_workers"] for r in selected),
            "mean_specialization_bits": mean(r["metrics"].get("specialization_bits", 0.0) for r in selected),
            "mean_coordination_fraction": mean(timings) if timings else None,
            "coordination_timing_coverage": len(timings) / len(selected),
            "invalid_parent_reference_attempt_rate": sum(r["metrics"].get("invalid_parent_references", 0)
                                                         for r in selected) / calls if calls else 0.0,
            "rejected_records_read_as_labeled_negative_evidence": sum(r["metrics"].get("rejected_records_read", 0)
                                                                      for r in selected),
            "final_verification_success_rate": mean(r["certified"] for r in selected),
            "false_certification_rate": (sum(r["certified"] and not r["exact"] for r in selected)
                / max(1, sum(r["certified"] for r in selected))),
            "false_certification_note": "only independent exact checks can issue final certificates"}
    return result
