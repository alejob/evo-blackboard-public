"""Probe (exploratory, tiny): fixed structures on fresh shared pools, any model.
Arms: pure sampling (10), hand-written 5+5 (grids), 5+5 showing rationale+confidence, 8+2 everyone (prc)."""
from __future__ import annotations
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.group_structure import BUDGET, Structure
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import DEFAULT_EFFORT, FakeModel, LiveModel, draw_pools, evaluate

ARMS = {"pure_sampling_10": Structure("10", "all", "everyone", "proposal", "free"),
        "5+5_grid": Structure("5", "all", "deliberators", "proposal", "free"),
        "5+5_prc": Structure("5", "all", "deliberators", "proposal_rationale_confidence", "free"),
        "8+2_everyone_prc": Structure("8", "all", "everyone", "proposal_rationale_confidence", "free")}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--effort", default=DEFAULT_EFFORT)
    ap.add_argument("--reps", type=int, default=4); ap.add_argument("--seed", type=int, default=82001)
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--price-in", type=float, default=0.2); ap.add_argument("--price-out", type=float, default=1.2)
    ap.add_argument("--split", default="runs/a2_replicates/split_12.json"); ap.add_argument("--out", required=True)
    ap.add_argument("--provider-json", default=None)
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[1]; load_env(root)
    out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    by = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    tasks = [by[i] for i in json.loads((root / a.split).read_text())["evolution_pool"]]
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, json.loads(a.provider_json) if a.provider_json else None)
    calls: list[dict] = []
    pools = draw_pools(model, tasks, a.reps, seed=a.seed, stage="probe", effort=a.effort, calls_log=calls, concurrency=a.concurrency)
    rows = evaluate(model, by, pools, [(n, 0, s.as_dict()) for n, s in ARMS.items()], seed=a.seed, stage="probe",
                    effort=a.effort, calls_log=calls, concurrency=a.concurrency)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    counted = [c for c in calls if not c.get("is_retry_source")]
    summ = {"model": a.model, "pools": len(pools), "calls": len(counted),
            "expected": len(pools) * BUDGET + sum(r["deliberator_calls"] for r in rows),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "parse_errors": sum(1 for c in counted if not c["call_failed"] and c["parse_errors"]),
            "blind_worker_accuracy": round(sum(c["exact"] for p in pools.values() for c in p) / (len(pools) * BUDGET), 3),
            "accuracy": {n: round(sum(r["correct"] for r in rows if r["arm"] == n) / len(pools), 3) for n in ARMS},
            "cost_usd": round(sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out, 2)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()
