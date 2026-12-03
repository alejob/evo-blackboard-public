"""Exploratory A3 confirmation: champions and reference structures on FRESH blind pools.

All arms share every pool (common random numbers), so differences between arms come only
from how each structure uses the same proposals. Champion rule, frozen before any run:
the genotype with the highest pooled accuracy among those with at least MIN_EVALS
evaluations in that arm (ties: more evaluations, then lexical genotype).
"""
from __future__ import annotations

import argparse, json, pathlib, random, sys
from collections import defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.group_structure import (
    BUDGET, hand_written_structure, pure_sampling_structure)
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import (
    DEFAULT_EFFORT, DEFAULT_MODEL, FakeModel, LiveModel, draw_pools, evaluate)

MIN_EVALS = 48


def champion(run_dir: pathlib.Path, arm: str) -> tuple[dict, dict]:
    acc: dict[str, list[bool]] = defaultdict(list); genome: dict[str, dict] = {}
    for line in (run_dir / "evals.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["arm"] == arm:
            acc[e["genotype"]].append(bool(e["correct"])); genome[e["genotype"]] = e["genome"]
    ok = {k: v for k, v in acc.items() if len(v) >= MIN_EVALS} or acc
    best = sorted(ok, key=lambda k: (-sum(ok[k]) / len(ok[k]), -len(ok[k]), k))[0]
    return genome[best], {"genotype": best, "pooled_accuracy": round(sum(ok[best]) / len(ok[best]), 4),
                          "pooled_n": len(ok[best])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="A3 evolution run directories")
    ap.add_argument("--reps-per-task", type=int, default=10)
    ap.add_argument("--seed", type=int, default=79001)
    ap.add_argument("--split", default="runs/a2_replicates/split_12.json")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--call-concurrency", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[1]
    load_env(root)
    out = root / args.out; out.mkdir(parents=True, exist_ok=True)
    by_id = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    tasks = [by_id[i] for i in json.loads((root / args.split).read_text())["evolution_pool"]]
    arms: dict[str, dict] = {"hand_written_5plus5": {"genome": hand_written_structure().as_dict()},
                             "pure_sampling_10": {"genome": pure_sampling_structure().as_dict()}}
    for run in args.runs:
        tag = pathlib.Path(run.rstrip("/")).name.split("seed")[-1]
        for arm, label in (("selection", "champion_selection"), ("random_parents", "champion_control")):
            g, info = champion(root / run, arm)
            arms[f"{label}_seed{tag}"] = {"genome": g, **info}
    (out / "arms.json").write_text(json.dumps(arms, indent=2))
    model = FakeModel() if args.mode == "fake" else LiveModel(args.model, args.max_tokens)
    calls: list[dict] = []
    pools = draw_pools(model, tasks, args.reps_per_task, seed=args.seed, stage="confirm",
                       effort=args.effort, calls_log=calls, concurrency=args.call_concurrency)
    entries = [(name, 0, spec["genome"]) for name, spec in arms.items()]
    rows = evaluate(model, by_id, pools, entries, seed=args.seed, stage="confirm", effort=args.effort,
                    calls_log=calls, concurrency=args.call_concurrency)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    counted = [c for c in calls if not c.get("is_retry_source")]
    expected = len(pools) * BUDGET + sum(r["deliberator_calls"] for r in rows)
    summary = {"pools": len(pools), "reconciliation_ok": expected == len(counted),
               "failed_calls": sum(c["call_failed"] for c in counted),
               "accuracy": {a: round(sum(r["correct"] for r in rows if r["arm"] == a) / len(pools), 4) for a in arms},
               "cost_usd_at_luna_list_price": round(sum(c["prompt_tokens"] for c in calls) / 1e6 * 0.2
                                                    + sum(c["completion_tokens"] for c in calls) / 1e6 * 1.2, 2)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
