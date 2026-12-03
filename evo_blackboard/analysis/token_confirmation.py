"""Predeclared paired inference, clustered by ARC task family, never by API call."""
from __future__ import annotations

from collections import defaultdict
import random
from statistics import mean
from typing import Any

from evo_blackboard.genomes.token_confirmation import ConfirmationConfig
from evo_blackboard.orchestration.token_confirmation import derived_seed


def interval(values: list[float], *, seed: int, samples: int) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    draws = sorted(mean(rng.choices(values, k=len(values))) for _ in range(samples))
    return [draws[int(0.025 * samples)], draws[min(samples - 1, int(0.975 * samples))]]


def summarize(rows: list[dict[str, Any]], config: ConfirmationConfig, *, expected_ids: list[str],
              seed: int) -> dict[str, Any]:
    arms = ("voting", "blackboard", "no_peer", "solo")
    indexed = {(r["allowance"], r["problem_id"], r["replicate"], r["arm"]): r for r in rows}
    expected = {(b, pid, rep, arm) for b in config.budgets for pid in expected_ids
                for rep in range(config.replicates) for arm in arms}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError("incomplete, duplicate or unexpected paired observations")
    for r in rows:
        if (r["prompt_tokens"] + r["completion_tokens"] != r["total_tokens"]
                or not 0 < r["total_tokens"] <= r["allowance"]
                or r["remaining_tokens"] != r["allowance"] - r["total_tokens"]
                or r["remaining_tokens"] >= r["trial_reservation"]):
            raise ValueError("invalid usage or premature budget stopping in observation")
    budgets = []
    for budget in config.budgets:
        data = [r for r in rows if r["allowance"] == budget]
        summaries = {}
        task_means = {}
        task_tokens = {}
        for arm in arms:
            items = [r for r in data if r["arm"] == arm]
            by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in items:
                by_family[r["problem_id"].rsplit("_", 1)[0]].append(r)
            accuracy = {family: mean(float(r["exact"]) for r in rs) for family, rs in by_family.items()}
            usage = {family: mean(r["total_tokens"] for r in rs) for family, rs in by_family.items()}
            task_means[arm], task_tokens[arm] = accuracy, usage
            totals = {key: sum(r[key] for r in items) for key in
                ("prompt_tokens", "completion_tokens", "total_tokens", "calls", "invalid_calls",
                 "truncated_calls", "trials", "remaining_tokens", "reasoning_usage_calls")}
            summaries[arm] = {**totals, "episodes": len(items), "task_families": len(accuracy),
                "accuracy": mean(accuracy.values()),
                "accuracy_ci95": interval(list(accuracy.values()), seed=derived_seed(seed, budget, arm),
                                          samples=config.bootstrap_samples),
                "mean_tokens_per_episode": mean(r["total_tokens"] for r in items),
                "utilization": totals["total_tokens"] / (budget * len(items)),
                "reasoning_tokens": (sum(r["reasoning_tokens"] for r in items)
                                     if all(r["reasoning_tokens"] is not None for r in items) else None),
                "quality_pass": all(r["invalid_calls"] / r["calls"] <= config.max_invalid_fraction for r in items)}
        differences = [task_means["blackboard"][t] - task_means["voting"][t] for t in sorted(task_means["voting"])]
        token_differences = [task_tokens["blackboard"][t] - task_tokens["voting"][t] for t in sorted(task_tokens["voting"])]
        budgets.append({"allowance": budget, "primary": budget == config.primary_budget,
            "arms": summaries, "blackboard_minus_voting": {
                "accuracy_difference": mean(differences),
                "accuracy_difference_ci95": interval(differences, seed=derived_seed(seed, budget, "paired"),
                                                     samples=config.bootstrap_samples),
                "mean_token_difference": mean(token_differences),
                "token_difference_ci95": interval(token_differences, seed=derived_seed(seed, budget, "tokens"),
                                                 samples=config.bootstrap_samples)}})
    return {"protocol": config.protocol, "benchmark": config.benchmark, "primary_budget": config.primary_budget,
        "matching": "equal_predeclared_prompt_plus_completion_allowance",
        "consumption_exactly_matched": all(
            indexed[(b, pid, rep, "blackboard")]["total_tokens"] == indexed[(b, pid, rep, "voting")]["total_tokens"]
            for b in config.budgets for pid in expected_ids for rep in range(config.replicates)),
        "analysis": "paired percentile bootstrap of ARC task-family mean differences; two-sided 95% intervals",
        "weighting": "equal task-family weight; average test instances and replicates within family",
        "secondary_inference": "other budgets and controls are descriptive; intervals are not simultaneous",
        "reasoning_accounting": "subset of completion tokens, never added a second time; null means incomplete detail",
        "observations": len(rows), "budgets": budgets,
        "quality_pass": all(a["quality_pass"] for b in budgets for a in b["arms"].values()),
        "claim_scope": "accuracy at equal allowances in this frozen provider/model/benchmark condition; no guaranteed gain"}


def render_markdown(report: dict[str, Any]) -> str:
    """Human-readable consumption and inference, from the same published numbers."""
    def ci(value: list[float] | None, scale: float = 100) -> str:
        return "not estimable" if value is None else f"[{value[0] * scale:.2f}, {value[1] * scale:.2f}]"
    lines = ["# Token-budget confirmation", "",
        f"Data kind: `{report['data_kind']}`. Benchmark: `{report['benchmark']}`.", "",
        "Each arm received the same prompt-plus-completion token allowance. Realized consumption may differ.",
        "Reasoning tokens are included in completion tokens and are not added twice.", "",
        f"Protocol quality check: **{'passed' if report['quality_pass'] else 'FAILED'}**.", "",
        "| Allowance per episode | Arm | Accuracy (%) | 95% CI | Prompt tokens | Completion tokens | Total tokens | Utilization | Invalid / calls |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for budget in report["budgets"]:
        for arm, values in budget["arms"].items():
            lines.append(f"| {budget['allowance']} | {arm} | {100 * values['accuracy']:.2f} | "
                f"{ci(values['accuracy_ci95'])} | {values['prompt_tokens']} | {values['completion_tokens']} | "
                f"{values['total_tokens']} | {100 * values['utilization']:.1f}% | {values['invalid_calls']} / {values['calls']} |")
    primary = next(b for b in report["budgets"] if b["primary"])
    contrast = primary["blackboard_minus_voting"]
    lines += ["", f"Predeclared primary contrast at allowance {primary['allowance']}: blackboard − voting = "
        f"{100 * contrast['accuracy_difference']:.2f} percentage points; "
        f"95% CI {ci(contrast['accuracy_difference_ci95'])}.", "",
        "The paired bootstrap resamples task families; replicates and sibling test instances are averaged within each family.",
        "Other allowances and controls are descriptive; their intervals have no simultaneous adjustment.",
        "An interval containing zero does not establish superiority. A quality-check failure must be reported.", "",
        "Table subtotals cover all episodes in each arm. The JSON also reports mean consumption, "
        "remaining allowances, truncations, completed groups, and reasoning-counter coverage.", "",
        f"Fingerprint: `{report['fingerprint']}`.",
        f"Response hosts: `{', '.join(report['source_hosts'])}`.",
        f"Full artifact path: `{report['complete_artifact_path']}`.", ""]
    return "\n".join(lines)
