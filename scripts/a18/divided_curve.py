"""A18 part 2: the divided board on the 10-agent reward curve (registered in docs/exploratory_a18_refuters_2026-10-02.md).

For every pool of Luna 6's 10-agent curve (A10: 158 tasks x 3 pools), the posted proposals are the pool's first five,
exactly as A10's boards posted them (read from A10's call logs, not re-asked). The pool's other five calls become
R refuters and 5 - R deciders (default 2 + 3) instead of five deliberators. Voting among 10 and the plain board
(5 + 5, reasons and confidence) come from A10's own rows for the same pools."""
from __future__ import annotations
import argparse, json, pathlib, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from scripts.a12.curve_n import Sized
from scripts.a18.common import decider_job, refuter_job
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import LOCK, FakeModel, LiveModel

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = (("runs/probes/a10_curve_arc1_luna6", "arc1"), ("runs/probes/a10_curve_arc1_mid_luna6", "arc1"),
        ("runs/probes/a10_curve_arc2_luna6", "arc2"))
N_POSTED = 5


def load_pools() -> tuple[dict, dict]:
    """(pid, rep) -> the five posted proposals as A10 posted them; and pid -> source."""
    props: dict = {}; src: dict = {}
    for d, s in RUNS:
        for line in open(ROOT / d / "calls.jsonl"):
            c = json.loads(line)
            if c.get("phase") != "propose" or c.get("is_retry_source") or c["slot"] >= N_POSTED:
                continue
            props[(c["problem_id"], c["rep"], c["slot"])] = {"grid": c.get("grid"), "rationale": c.get("rationale"),
                                                             "confidence": c.get("confidence"), "exact": bool(c.get("exact"))}
            src[c["problem_id"]] = s
    pools = {}
    for (pid, rep, slot) in props:
        pools.setdefault((pid, rep), {})[slot] = props[(pid, rep, slot)]
    return {k: [v[i] for i in range(N_POSTED)] for k, v in pools.items() if len(v) == N_POSTED}, src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True); ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--refuters", type=int, default=2); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--effort", default="medium"); ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--price-in", type=float, default=0.10); ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--limit-pools", type=int, default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load_env(ROOT); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    pools, src = load_pools()
    keys = sorted(pools)[: a.limit_pools] if a.limit_pools else sorted(pools)
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    tasks = {p: (a1 if src[p] == "arc1" else a2)[p] for p in {k[0] for k in keys}}
    s = Sized(N_POSTED, 2 * N_POSTED, "all", "deliberators", "proposal_rationale_confidence", "free")
    R, D = a.refuters, N_POSTED - a.refuters
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, None)
    calls: list[dict] = []; t_start = time.time(); stop = threading.Event()

    def checkpoint():
        with LOCK: snap = list(calls)
        (out / "calls_partial.jsonl").write_text("".join(json.dumps(c) + "\n" for c in snap))
        print(f"[{time.strftime('%H:%M:%S')}] {len(snap)} call records, {sum(c['call_failed'] for c in snap)} failed, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def ticker():
        while not stop.wait(60): checkpoint()
    threading.Thread(target=ticker, daemon=True).start()

    def posted_of(key):
        return [{"slot": n, "grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"]} for n, q in enumerate(pools[key])]

    def refute(job):
        key, r = job
        return job, refuter_job(model, tasks[key[0]], posted_of(key), r, (a.seed, R, "curve", key[0], key[1]), a.effort,
                                {"phase": "refute_curve", "rep": key[1]}, calls)

    with ThreadPoolExecutor(a.concurrency) as ex:
        ref = dict(ex.map(refute, [(k, r) for k in keys for r in range(R)]))

    def decide(job):
        key, j = job
        checks = [[ref[(key, r)][slot] for r in range(R)] for slot in range(N_POSTED)]
        return job, decider_job(model, tasks[key[0]], posted_of(key), checks, s, j, (a.seed, R, "curve", key[0], key[1]), a.effort,
                                {"phase": "decide_curve", "rep": key[1]}, calls)

    with ThreadPoolExecutor(a.concurrency) as ex:
        dec = dict(ex.map(decide, [(k, j) for k in keys for j in range(D)]))
    stop.set(); checkpoint()
    rows = []
    for key in keys:
        truth = tasks[key[0]].test_output
        d = [dec[(key, j)]["grid"] for j in range(D)]
        rows.append({"problem_id": key[0], "rep": key[1], "source": src[key[0]], "refuters": R, "deciders": D,
                     "posted_exact": [q["exact"] for q in pools[key]], "divided_correct": plurality_vote(d)[0] == truth,
                     "deciders_correct": [g == truth for g in d], "deciders_failed": [dec[(key, j)]["call_failed"] for j in range(D)],
                     "verdict_fits": [[(ref[(key, r)][slot] or {}).get("fits") for r in range(R)] for slot in range(N_POSTED)]})
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    refs = [c for c in counted if c.get("role") == "refuter"]
    summ = {"model": a.model, "refuters": R, "deciders": D, "pools": len(rows), "tasks": len({r["problem_id"] for r in rows}), "seed": a.seed,
            "calls": len(counted), "refuter_unreadable": sum(1 for c in refs if not c.get("verdicts")),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted), "length_outs": length_outs,
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
