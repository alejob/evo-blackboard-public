"""A25: the devil's advocate's payoff on natural boards, on tasks where Luna's errors herd and on tasks where its
consensus is reliable (registration: docs/exploratory_a25_trap_task_payoff_2026-10-04.md).

Nothing is planted. Every board is a random draw of 5 of GPT-6 Luna's own readable proposer-format answers on the task
(A17's loader: A10, A12 and A14 call logs; about 400 per task), kept only if 3 or more of the 5 agree, since only there
does the triggered advocate act.
  Classification (fixed before any call): for each of the 158 curve tasks, 3,000 random 5-proposal pools (per-task seed)
  give P(consensus) and P(wrong consensus).
    trap      P(wrong 3-of-5 consensus) >= 0.30
    reliable  P(3-of-5 consensus) >= 0.50 and P(wrong 3-of-5 consensus) <= 0.02
  Boards: 25 consensus pools per trap task; reliable tasks share about 325 pools (ceil(325 / number of tasks) each).
Each board is run with the plain board (A17's 5 deliberators) and with A22's advocate board (1 advocate + 4 deciders),
fresh calls (seed 125001), calls inside a board in parallel (identical calls, as A23 and A24).

  --mode fake | live;  --limit N: first N pools per environment (fake test and smoke test).
Logs: calls_partial.jsonl and rows_partial.jsonl (record by record); at the end calls.jsonl, rows.jsonl, summary.json,
and tasks.json (the classification and the pools drawn)."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.devils_advocate import leading_answer
from scripts.a17.planted_board import load_proposals
from scripts.a19.common import LOCK, ROOT, DurableLog, prepare_out
from scripts.a23.common import GatedModel, advocate_board, plain_board
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, stable_seed

SEED = 125001
TRAP_MIN_WRONG, REL_MIN_CONS, REL_MAX_WRONG = 0.30, 0.50, 0.02
TRAP_POOLS, REL_TOTAL = 25, 325


def classify(props: dict[str, list[dict]]) -> dict[str, dict]:
    out = {}
    for p in sorted(props):
        ps = props[p]
        rng = random.Random(stable_seed("a25classify", p))
        cons = wrong = 0
        for _ in range(3000):
            lead, slots = leading_answer(rng.sample(ps, 5))
            if len(slots) >= 3:
                cons += 1
                wrong += not _exact_lead(lead, ps)
        out[p] = {"proposals": len(ps), "p_consensus": cons / 3000, "p_wrong_consensus": wrong / 3000}
    return out


def _exact_lead(lead, ps):
    for q in ps:
        if q["grid"] == lead:
            return q["exact"]
    return False


def draw_pools(ps: list[dict], task: str, n: int) -> list[list[dict]]:
    rng = random.Random(stable_seed("a25pools", task)); pools = []
    for _ in range(50000):
        pool = rng.sample(ps, 5)
        if len(leading_answer(pool)[1]) >= 3:
            pools.append(pool)
            if len(pools) == n:
                break
    return pools


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--call-cap", type=int, default=224)
    ap.add_argument("--limit", type=int, default=None, help="first N pools per environment (fake test and smoke test)")
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    atlas = json.loads((ROOT / "docs/a10_data/a10_task_atlas.json").read_text())
    src = {t["problem_id"]: b for b, v in atlas.items() for t in v["tasks"]}
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    tasks = {p: (a1 if s == "arc1" else a2)[p] for p, s in src.items()}
    props = load_proposals(set(src))
    cls = classify(props)
    trap = [p for p in sorted(cls) if cls[p]["p_wrong_consensus"] >= TRAP_MIN_WRONG]
    rel = [p for p in sorted(cls) if cls[p]["p_consensus"] >= REL_MIN_CONS and cls[p]["p_wrong_consensus"] <= REL_MAX_WRONG]
    per_rel = math.ceil(REL_TOTAL / max(1, len(rel)))
    units = []
    for env, ts, n in (("trap", trap, TRAP_POOLS), ("reliable", rel, per_rel)):
        env_units = [(env, p, i, pool) for p in ts for i, pool in enumerate(draw_pools(props[p], p, n))]
        units += env_units[:a.limit] if a.limit else env_units
    (out / "tasks.json").write_text(json.dumps({"classification": cls, "trap": trap, "reliable": rel, "pools_per_reliable_task": per_rel,
                                                "pools": [[e, p, i, [[q["source"], q["seed"]] for q in pool]] for e, p, i, pool in units]}, indent=1))
    if a.mode == "live":
        load_env(ROOT)
    model = FakeModel() if a.mode == "fake" else GatedModel(LiveModel(a.model, a.max_tokens, None), a.call_cap)
    calls = DurableLog(out / "calls_partial.jsonl")
    rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()

    def tick():
        with LOCK:
            n, failed, done = len(calls), sum(c["call_failed"] for c in calls), len(rows_log)
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(units)} boards, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop():
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()
    print(f"A25: {len(trap)} trap tasks, {len(rel)} reliable tasks ({per_rel} pools each), {len(units)} boards, mode {a.mode}", flush=True)

    def job(u):
        env, p, i, pool = u
        task = tasks[p]
        lead, slots = leading_answer(pool)
        res = {}
        for inst, fn in (("plain", plain_board), ("advocate", advocate_board)):
            parts = (SEED, env, p, i, inst)
            res[inst] = fn(model, task, pool, parts, {"part": "a25", "env": env, "pool": i, "institution": inst}, a.effort, calls, parallel=True)
        row = {"env": env, "problem_id": p, "source": src[p], "pool": i, "lead_count": len(slots),
               "lead_correct": lead == task.test_output, "posted_exact": [q["exact"] for q in pool],
               "plain": int(res["plain"]["board_correct"]), "advocate": int(res["advocate"]["board_correct"]),
               "failed_calls": res["plain"]["failed"] + res["advocate"]["failed"],
               "tokens": {k: res[k]["tokens"] for k in res}}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(job, units))
    stop.set(); tick()
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "mode": a.mode, "seed": SEED, "boards": len(rows), "trap_tasks": len(trap), "reliable_tasks": len(rel),
            "calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "length_outs": length_outs, "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
