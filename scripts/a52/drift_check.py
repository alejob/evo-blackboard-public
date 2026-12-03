"""A52 pre-launch drift check: has Luna's judging changed since October? (registered with A52 before any call)

On every task of Middle, Trap and Easy, 10 fresh pools, each built exactly as the evolution run builds a board
(scripts/a52/middle_evolve.sample_boards): 10 of Luna's own banked answers on the task, the first 5 posted. Voting is the
plurality of the 10 (no calls); the plain board runs on every pool; the advocate board runs on consensus pools (3 or more of
the 5 posted answers agree) and equals the plain board elsewhere. The proposers are banked in the evolution run too, so only
the judging steps can drift, and those are what this measures.

Reported, task-clustered (10,000 draws): board minus voting on all pools, and advocate board minus plain board on consensus
pools, per environment, beside the reference: A28's October live payoffs for Trap and Easy (docs/a28_data/analysis.json),
the bank for Middle (docs/middle_env_power_and_price_2026-11-22.md).
Registered comparability rule (Trap and Easy only): the October runs stand as A52's comparison unless, for any of the four
payoffs (board minus voting and advocate minus board, on Trap and on Easy), October's point estimate lies more than
3 points outside the fresh 95% interval. If the rule flags, the Middle-only run is not launched and the three-environment
design goes back to Kevin and Alejandro. It is a drift check, not a test of the payoffs.

  --mode fake | live;  --pools 10;  --out DIR"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments.devils_advocate import leading_answer
from scripts.a19.common import LOCK, ROOT, DurableLog, prepare_out
from scripts.a23.common import GatedModel, advocate_board, plain_board
from scripts.a52.middle_evolve import N_POSTED, N_VOTERS, TAG, inputs
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, stable_seed

MARGIN = 0.03
OCTOBER = {"Trap": {"B_minus_V": 0.164, "A_minus_B": 0.104}, "Easy": {"B_minus_V": 0.004, "A_minus_B": -0.0025}}


def task_boot(pairs, B=10000, seed=20261128):
    per: dict = {}
    for t, x in pairs:
        per.setdefault(t, []).append(x)
    ts = sorted(per)
    if not ts:
        return None
    mean = lambda s: sum(sum(per[t]) for t in s) / sum(len(per[t]) for t in s)  # noqa: E731
    rng = random.Random(seed)
    d = sorted(mean([rng.choice(ts) for _ in ts]) for _ in range(B))
    return [round(mean(ts), 4), round(d[int(0.025 * B)], 4), round(d[int(0.975 * B)], 4)]


def october_reference() -> dict:
    """A28's live payoffs as stored (the constants above are their rounded values; the file is the record)."""
    a = json.loads((ROOT / "docs/a28_data/analysis.json").read_text())["live_payoff"]
    return {e: {"B_minus_V": a[e]["board_minus_voting"], "A_minus_B": a[e]["advocate_minus_board_on_consensus"]} for e in ("Trap", "Easy")}


def comparability(summary: dict, ref: dict) -> dict:
    flags = []
    for e in ("Trap", "Easy"):
        for k in ("B_minus_V", "A_minus_B"):
            est = ref[e][k][0]
            ci = summary[e][k]
            if ci is None:
                flags.append(f"{e} {k}: no fresh pools")
                continue
            lo, hi = ci[1] - MARGIN, ci[2] + MARGIN
            if not lo <= est <= hi:
                flags.append(f"{e} {k}: October {est:+.3f} outside fresh [{ci[1]:+.3f}, {ci[2]:+.3f}] by more than {MARGIN}")
    return {"rule": f"October comparable unless an October point estimate lies more than {MARGIN} outside the fresh 95% interval",
            "comparable": not flags, "flags": flags}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--pools", type=int, default=10)
    ap.add_argument("--envs", nargs="+", default=["Middle", "Trap", "Easy"])
    ap.add_argument("--limit-tasks", type=int, default=None, help="smoke test only")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--call-cap", type=int, default=320)
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    envs, tasks, props, src = inputs()
    if a.mode == "live":
        load_env(ROOT)
    model = FakeModel() if a.mode == "fake" else GatedModel(LiveModel(a.model, a.max_tokens, None), a.call_cap)
    calls = DurableLog(out / "calls_partial.jsonl")
    rows = DurableLog(out / "pools.jsonl")
    t0 = time.time()
    units = []
    for e in a.envs:
        for p in envs[e][: a.limit_tasks]:
            for k in range(a.pools):
                units.append((e, p, k))

    def one(u):
        e, p, k = u
        rng = random.Random(stable_seed("a52drift", e, p, k))
        ten = rng.sample(props[p], N_VOTERS)
        posted = ten[:N_POSTED]
        lead, slots = leading_answer(posted)
        task = tasks[p]
        cons = len(slots) >= 3
        meta = {"part": "a52_drift", "env": e, "problem_id": p, "pool": k}
        rec = {"env": e, "problem_id": p, "pool": k, "source": src[p], "consensus": cons, "lead_correct": lead == task.test_output,
               "V": int(plurality_vote([q["grid"] for q in ten])[0] == task.test_output), "ids": [[q["source"], q["seed"]] for q in ten]}
        r = plain_board(model, task, posted, (TAG, "drift", e, p, k, "B"), {**meta, "institution": "B"}, a.effort, calls, parallel=True)
        rec["B"] = int(r["board_correct"]); rec["failed_calls"] = r["failed"]; rec["tokens"] = {"B": r["tokens"]}
        if cons:
            r = advocate_board(model, task, posted, (TAG, "drift", e, p, k, "A"), {**meta, "institution": "A"}, a.effort, calls, parallel=True)
            rec["A"] = int(r["board_correct"]); rec["failed_calls"] += r["failed"]; rec["tokens"]["A"] = r["tokens"]
        else:
            rec["A"] = rec["B"]
        with LOCK:
            rows.append(rec)
        return rec
    print(f"A52 drift check: {len(units)} pools over {a.envs}, mode {a.mode}", flush=True)
    with ThreadPoolExecutor(a.concurrency) as ex:
        recs = list(ex.map(one, units))
    summ = {}
    for e in a.envs:
        R = [r for r in recs if r["env"] == e]
        summ[e] = {"pools": len(R), "tasks": len({r["problem_id"] for r in R}),
                   "consensus_share": round(sum(r["consensus"] for r in R) / max(1, len(R)), 3),
                   "V": task_boot([(r["problem_id"], r["V"]) for r in R]), "B": task_boot([(r["problem_id"], r["B"]) for r in R]),
                   "B_minus_V": task_boot([(r["problem_id"], r["B"] - r["V"]) for r in R]),
                   "A_minus_B": task_boot([(r["problem_id"], r["A"] - r["B"]) for r in R if r["consensus"]])}
    counted = [c for c in calls if not c.get("is_retry_source")]
    cost = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    res = {"part": "a52_drift", "mode": a.mode, "model": a.model, "pools_per_task": a.pools, "summary": summ,
           "reference": {"october_live": october_reference(),
                         "middle_bank_pp": {"B_minus_V": [8.6, -3.8, 21.0], "A_minus_B": [1.0, -1.9, 3.8]}},
           "calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted),
           "cost_usd_list": round(cost, 2), "elapsed_minutes": round((time.time() - t0) / 60, 1)}
    if all(e in summ for e in ("Trap", "Easy")):
        res["comparability"] = comparability(summ, res["reference"]["october_live"])
        if res["failed_after_retry"] > 0.01 * max(1, len(counted)):   # a failed judging call can lower a board's score
            res["comparability"]["comparable"] = None
            res["comparability"]["flags"].append(f"{res['failed_after_retry']} of {len(counted)} calls failed after retry (more than 1%): "
                                                 "the check is not interpretable and is rerun before any decision")
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    calls.close(); rows.close()


if __name__ == "__main__":
    main()
