"""A23 part 2: live evolution of the devil's advocate (registration: docs/exploratory_a23_advocate_evolution_2026-10-03.md).

One gene, the advocate (0 = plain board, 1 = advocate board; on these boards 3 or more posted answers always agree, so
the triggered advocate always acts). Two environments drawn from A17's planted ARC-AGI-1 consensus boards: Lo, where 4
of each generation's 36 boards have a wrong leader (0.11, about Luna's natural rate), and Hi, where 27 of 36 do (0.75).
A11's rules (scripts/a23/common.evolve): population 12, top 4 kept, 8 offspring by crossover, the gene flips with
probability 0.1 per offspring, ranking on the current generation, a random-parent control arm in lockstep on the same
boards, generation 0 without the advocate, 8 generations. Each genotype present in either arm is evaluated once per
board per generation (fresh calls), shared by its copies and both arms. Seeds 123101 to 123108, both environments.

  --mode fake   FakeModel (and fake advocate replies), no network;   --mode live   OpenRouter.
Logs, append-only and flushed record by record: calls_partial.jsonl, evals.jsonl (one record per genotype and board),
gens.jsonl (one record per environment, seed and generation); at the end calls.jsonl and summary.json."""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a19.common import LOCK, ROOT, DurableLog, prepare_out
from scripts.a23.common import GatedModel, adoption_D, advocate_board, board_key, consensus_boards, evolve, plain_board
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, stable_seed

TAG = 123100
ENVS = {"Lo": 4, "Hi": 27, "Lo0": 0}   # boards with a wrong leader, of BOARDS per generation (Lo0: A24)
BOARDS = 36
SEEDS = list(range(123101, 123109))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--envs", nargs="+", choices=list(ENVS), default=list(ENVS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--boards", type=int, default=BOARDS)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--initial", type=float, default=0.0, help="share of advocate groups in generation 0 (A23: 0; A24: 0.5)")
    ap.add_argument("--tag", type=int, default=TAG, help="call-seed tag (A23: 123100; A24: 124100)")
    ap.add_argument("--concurrency", type=int, default=256, help="board runs in flight across all populations")
    ap.add_argument("--call-cap", type=int, default=256, help="live: model calls in flight (each board runs its calls at once)")
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    right, wrong, tasks = consensus_boards()
    right.sort(key=board_key); wrong.sort(key=board_key)
    wrong_keys = {board_key(b) for b in wrong}
    if a.mode == "live":
        load_env(ROOT)
    model = FakeModel() if a.mode == "fake" else GatedModel(LiveModel(a.model, a.max_tokens, None), a.call_cap)
    calls = DurableLog(out / "calls_partial.jsonl")
    evals_log = DurableLog(out / "evals.jsonl")
    gens_log = DurableLog(out / "gens.jsonl")
    pool = ThreadPoolExecutor(a.concurrency)
    t_start = time.time(); stop = threading.Event()

    def tick():
        with LOCK:
            n, failed, ne, ng = len(calls), sum(c["call_failed"] for c in calls), len(evals_log), len(gens_log)
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {ne} evaluations, {ng} generation records, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop():
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()

    def population(env: str, seed: int) -> dict:
        w = round(ENVS[env] * a.boards / BOARDS)

        def sample(g):
            rng = random.Random(stable_seed("a23boards", seed, env, g))
            return rng.sample(wrong, w) + rng.sample(right, a.boards - w)

        def evaluate(g, boards, genotypes):
            def one(x):
                gt, b = x
                k = board_key(b)
                parts = (a.tag, env, seed, g, gt, *k)
                meta = {"part": "evolve", "env": env, "seed": seed, "gen": g, "genotype": gt,
                        "version": b["version"], "k": b["k"], "board": b["board"]}
                fn = advocate_board if gt == 1 else plain_board
                res = fn(model, tasks[b["problem_id"]], b["posted"], parts, meta, a.effort, calls, parallel=True)
                rec = {"env": env, "seed": seed, "gen": g, "genotype": gt, "version": b["version"], "problem_id": b["problem_id"],
                       "k": b["k"], "board": b["board"], "lead_wrong": k in wrong_keys, "correct": int(res["board_correct"]),
                       "failed_calls": res["failed"], "tokens": res["tokens"]}
                with LOCK:
                    evals_log.append(rec)
                return (gt, k), rec["correct"]
            jobs = [(gt, b) for gt in genotypes for b in boards]
            done = dict(pool.map(one, jobs))
            return {gt: [done[(gt, board_key(b))] for b in boards] for gt in genotypes}

        def breed_rng(g, arm):
            return random.Random(stable_seed("a23breed", seed, env, g, arm))

        hist = evolve(evaluate, sample, breed_rng, generations=a.generations, initial=a.initial)
        for h in hist:
            with LOCK:
                gens_log.append({"env": env, "seed": seed, **h})
        return {"env": env, "seed": seed, "D": adoption_D(hist), "final_share": hist[-1]["share"],
                "history_share": [h["share"] for h in hist]}

    print(f"A23 evolve: envs {a.envs}, seeds {a.seeds}, {a.boards} boards per generation, {a.generations} generations, "
          f"pools {len(right)} right and {len(wrong)} wrong consensus boards, mode {a.mode}", flush=True)
    with ThreadPoolExecutor(len(a.envs) * len(a.seeds)) as outer:
        results = list(outer.map(lambda es: population(*es), [(e, s) for e in a.envs for s in a.seeds]))
    pool.shutdown(wait=True)
    stop.set(); tick()
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "part": "evolve", "mode": a.mode, "envs": {e: ENVS[e] for e in a.envs}, "boards_per_generation": a.boards,
            "initial": a.initial, "tag": a.tag,
            "generations": a.generations, "seeds": a.seeds, "populations": results, "calls": len(counted),
            "evaluations": len(evals_log), "failed_after_retry": sum(c["call_failed"] for c in counted),
            "retried": len(calls) - len(counted), "length_outs": length_outs,
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps({k: v for k, v in summ.items() if k != "populations"}, indent=1))
    for log in (calls, evals_log, gens_log):
        log.close()


if __name__ == "__main__":
    main()
