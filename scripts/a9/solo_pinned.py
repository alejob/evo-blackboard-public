"""A9 step 1: where is pinned DeepSeek V4.1 Flash hard? Solo attempts in the curve's proposer format
(grid + reasons + confidence), pinned to one provider, on a hard candidate pool:
  - ARC-AGI-1 tasks that Luna's 5+5 board never solved (0 of 7; docs/task071_data/window_expansion_2026-09-11.json)
  - a seeded sample of ARC-AGI-2 evaluation items (never pooled with ARC-AGI-1; reported separately)
Writes per-call records and a per-task summary; used to pick tasks for the re-measured curve."""
from __future__ import annotations
import argparse, json, pathlib, random, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, stable_seed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    ap.add_argument("--provider-json", default='{"order":["coreweave/fp8"],"allow_fallbacks":false}')
    ap.add_argument("--max-tokens", type=int, default=65536); ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--n-a1", type=int, default=40); ap.add_argument("--n-a2", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=16); ap.add_argument("--seed", type=int, default=990001)
    ap.add_argument("--price-in", type=float, default=0.20); ap.add_argument("--price-out", type=float, default=0.65)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]; load_env(root)
    out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    never = json.loads((root / "scripts/a9/luna_never_solved_46.json").read_text())["never_0_of_7"]
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=root / "data/arc_agi_2")}
    rng = random.Random(a.seed)
    pick = [("arc1", i) for i in sorted(rng.sample(sorted(never), min(a.n_a1, len(never))))]
    pick += [("arc2", i) for i in sorted(rng.sample(sorted(a2), min(a.n_a2, len(a2))))]
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, json.loads(a.provider_json))
    calls: list[dict] = []
    def go(j):
        src, pid, k = j; t = (a1 if src == "arc1" else a2)[pid]; t0 = time.time()
        r = one_call(model, t, render_proposer_prompt(t), proposer_schema(t), "medium", stable_seed("a9solo", a.seed, src, pid, k),
                     {"source": src, "attempt": k}, calls)
        r["seconds"] = round(time.time() - t0, 1); return j, r
    jobs = [(s, p, k) for s, p in pick for k in range(a.attempts)]
    with ThreadPoolExecutor(a.concurrency) as ex: res = dict(ex.map(go, jobs))
    per = []
    for s, p in pick:
        rs = [res[(s, p, k)] for k in range(a.attempts)]
        ok = [r for r in rs if not r["call_failed"]]
        per.append({"source": s, "problem_id": p, "attempts": len(rs), "failed": len(rs) - len(ok), "exact": sum(r["exact"] for r in ok),
                    "solo_rate_of_ok": round(sum(r["exact"] for r in ok) / len(ok), 3) if ok else None,
                    "mean_completion": round(sum(r["completion_tokens"] for r in ok) / len(ok)) if ok else None})
    counted = [c for c in calls if not c.get("is_retry_source")]
    summ = {"model": a.model, "provider": a.provider_json, "max_tokens": a.max_tokens, "calls": len(counted),
            "failed_after_retry": sum(c["call_failed"] for c in counted),
            "cost_usd": round(sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out, 2)}
    for s in ("arc1", "arc2"):
        ps = [x for x in per if x["source"] == s and x["solo_rate_of_ok"] is not None]
        summ[s] = {"tasks": len(ps), "mean_solo": round(sum(x["solo_rate_of_ok"] for x in ps) / len(ps), 3) if ps else None,
                   "never": sum(1 for x in ps if x["exact"] == 0), "always": sum(1 for x in ps if x["exact"] == x["attempts"] - x["failed"]),
                   "in_between": sum(1 for x in ps if 0 < x["exact"] < x["attempts"] - x["failed"])}
    (out / "per_task.json").write_text(json.dumps(per, indent=1)); (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()
