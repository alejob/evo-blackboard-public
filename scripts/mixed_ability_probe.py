"""Probe (exploratory, tiny): division of labour by reasoning effort. Shared pools per effort level.
  med10            10 medium blind workers, plurality
  med5+med5        5 medium propose, 5 medium deliberate (rationale+confidence shown)
  low5+high5       5 LOW propose, 5 HIGH deliberate   (cheap scouts, strong judges)
  high5+low5       5 HIGH propose, 5 LOW deliberate   (strong scouts, cheap judges)
Cost per arm is reported so equal-cost comparisons can be read off."""
from __future__ import annotations
import argparse, json, pathlib, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments.group_structure import (
    Structure, deliberator_schema, proposer_schema, render_deliberator_prompt, render_proposer_prompt)
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import DEFAULT_MODEL, FakeModel, LiveModel, one_call, stable_seed

S = Structure("5", "all", "deliberators", "proposal_rationale_confidence", "free")
ARMS = {"med5+med5": ("medium", "medium"), "low5+high5": ("low", "high"), "high5+low5": ("high", "low")}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--seed", type=int, default=83001)
    ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--concurrency", type=int, default=40)
    ap.add_argument("--split", default="runs/a2_replicates/split_12.json"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[1]; load_env(root)
    out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    by = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    ids = json.loads((root / a.split).read_text())["evolution_pool"]
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, 32768)
    calls: list[dict] = []
    need = {"medium": 10, "low": 5, "high": 5}
    pj = [(pid, r, e, s) for pid in ids for r in range(a.reps) for e, n in need.items() for s in range(n)]
    def propose(j):
        pid, r, e, s = j; t = by[pid]
        return j, one_call(model, t, render_proposer_prompt(t), proposer_schema(t), e, stable_seed("mix", a.seed, e, pid, r, s),
                           {"phase": f"propose_{e}", "rep": r, "slot": s, "effort": e}, calls)
    with ThreadPoolExecutor(a.concurrency) as ex: props = dict(ex.map(propose, pj))
    dj = [(pid, r, arm, j) for pid in ids for r in range(a.reps) for arm in ARMS for j in range(5)]
    def deliberate(j):
        pid, r, arm, k = j; t = by[pid]; pe, de = ARMS[arm]
        posted = [{"slot": s, **{f: props[(pid, r, pe, s)].get(f) for f in ("grid", "rationale", "confidence")}} for s in range(5)]
        return j, one_call(model, t, render_deliberator_prompt(t, posted, S), deliberator_schema(t, S), de,
                           stable_seed("mixd", a.seed, arm, pid, r, k), {"phase": arm, "rep": r, "slot": k, "effort": de}, calls)
    with ThreadPoolExecutor(a.concurrency) as ex: delib = dict(ex.map(deliberate, dj))
    def cost(recs): return sum(c["prompt_tokens"] * .2 + c["completion_tokens"] * 1.2 for c in recs) / 1e6
    rows = []; arm_cost = {k: 0.0 for k in ["med10", *ARMS]}
    for pid in ids:
        truth = by[pid].test_output
        for r in range(a.reps):
            med = [props[(pid, r, "medium", s)] for s in range(10)]
            row = {"problem_id": pid, "rep": r, "med10": plurality_vote([c["grid"] for c in med])[0] == truth}
            arm_cost["med10"] += cost(med)
            for arm, (pe, de) in ARMS.items():
                d = [delib[(pid, r, arm, k)] for k in range(5)]
                row[arm] = plurality_vote([c["grid"] for c in d])[0] == truth
                arm_cost[arm] += cost([props[(pid, r, pe, s)] for s in range(5)]) + cost(d)
            rows.append(row)
    n = len(rows)
    acc = lambda e, m: round(sum(props[(pid, r, e, s)]["grid"] == by[pid].test_output for pid in ids for r in range(a.reps) for s in range(m)) / (n * m), 3)
    summ = {"pools": n, "failed": sum(c["call_failed"] for c in calls if not c.get("is_retry_source")),
            "solo_accuracy": {"low": acc("low", 5), "medium": acc("medium", 10), "high": acc("high", 5)},
            "accuracy": {k: round(sum(x[k] for x in rows) / n, 3) for k in arm_cost},
            "cost_per_pool_usd": {k: round(v / n, 4) for k, v in arm_cost.items()}, "total_cost_usd": round(cost(calls), 2)}
    (out / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()
