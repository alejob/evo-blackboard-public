"""Tiny provider race for DeepSeek V4.1 Flash: the same 12 proposer calls (3 A8 tasks x 4 slots, fixed seeds)
pinned to each candidate provider with fallbacks disabled, all 12 in flight at once. Records wall time,
per-call seconds, failures, completion tokens and exactness."""
import json, pathlib, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import LiveModel, one_call, stable_seed
root = pathlib.Path(__file__).resolve().parents[2]; load_env(root)
by = {t.problem_id: t for t in load_arc_tasks("evaluation")}
tasks = ["0c9aba6e_00", "103eff5b_00", "0bb8deee_00"]
out = {}
for slug in sys.argv[1:]:
    model = LiveModel("deepseek/deepseek-v4.1-flash", 32768, {"order": [slug], "allow_fallbacks": False})
    calls = []; jobs = [(t, s) for t in tasks for s in range(4)]
    def go(j):
        t, s = j; task = by[t]; t0 = time.time()
        r = one_call(model, task, render_proposer_prompt(task), proposer_schema(task), "medium", stable_seed("race", t, s), {"slot": s}, calls, retries=0)
        return {"seconds": round(time.time() - t0, 1), "failed": r["call_failed"], "error": r.get("error", "")[:120], "exact": r["exact"], "completion": r["completion_tokens"]}
    t0 = time.time()
    with ThreadPoolExecutor(12) as ex: res = list(ex.map(go, jobs))
    ok = [r for r in res if not r["failed"]]
    out[slug] = {"wall_s": round(time.time() - t0, 1), "failed": len(res) - len(ok), "errors": sorted({r["error"] for r in res if r["failed"]})[:2],
                 "median_s": sorted(r["seconds"] for r in ok)[len(ok) // 2] if ok else None, "max_s": max((r["seconds"] for r in ok), default=None),
                 "exact": sum(r["exact"] for r in ok), "mean_completion": round(sum(r["completion"] for r in ok) / len(ok)) if ok else None}
    print(slug, out[slug], flush=True)
json.dump(out, open(root / "runs/probes/a8_provider_race.json", "w"), indent=1)
