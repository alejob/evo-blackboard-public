"""A27: evolution of the devil's advocate on natural boards (registration:
docs/exploratory_a27_natural_adversary_evolution_2026-10-05.md).

A24's adversary evolution with natural boards in place of planted ones. One gene, the advocate (0 = plain board, 1 =
advocate board; on these boards 3 or more posted answers always agree, so the triggered advocate always acts). Each
generation's 36 boards are natural consensus boards: a task drawn uniformly from the environment's tasks, then a fresh
random draw of 5 of GPT-6 Luna's own proposer-format answers on it (A17's loader), redrawn until 3 or more agree.
Nothing is planted. Two environments from A25's classification (docs/a25_data/tasks.json):
  Trap      the 13 tasks where Luna's wrong answers herd (P(wrong 3-of-5 consensus) >= 0.30);
  Reliable  the 42 tasks where its consensus is reliable (P(consensus) >= 0.50, P(wrong consensus) <= 0.02).
A11's rules (scripts/a23/common.evolve): population 12, top 4 kept, 8 offspring by crossover, the gene flips with
probability 0.1 per offspring, ranking on the current generation, a random-parent control arm in lockstep on the same
boards, half advocates at generation 0 (as A24) with generation 0's order shuffled per arm (A27's one change to A24's
rules: exact ties at generation 0 no longer all go to the advocates), 8 generations. Each genotype present in either arm
is evaluated once per board per generation (fresh calls), shared by its copies and both arms. Seeds 127101 to 127124.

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
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.devils_advocate import leading_answer
from scripts.a17.planted_board import load_proposals
from scripts.a19.common import LOCK, ROOT, DurableLog, prepare_out
from scripts.a23.common import GatedModel, adoption_D, advocate_board, evolve, plain_board
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, stable_seed

TAG = 127100
SEEDS = list(range(127101, 127125))
BOARDS = 36
ENV_KEYS = {"Trap": "trap", "Reliable": "reliable"}


def natural_inputs() -> tuple[dict, dict, dict, dict]:
    """(environment -> task ids, task id -> ArcTask, task id -> proposals, task id -> benchmark)."""
    meta = json.loads((ROOT / "docs/a25_data/tasks.json").read_text())
    envs = {e: list(meta[k]) for e, k in ENV_KEYS.items()}
    atlas = json.loads((ROOT / "docs/a10_data/a10_task_atlas.json").read_text())
    src = {t["problem_id"]: b for b, v in atlas.items() for t in v["tasks"]}
    ids = set(envs["Trap"]) | set(envs["Reliable"])
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    tasks = {p: (a1 if src[p] == "arc1" else a2)[p] for p in ids}
    return envs, tasks, load_proposals(ids), src


def consensus_pool(ps: list[dict], rng: random.Random) -> list[dict]:
    for _ in range(50000):
        pool = rng.sample(ps, 5)
        if len(leading_answer(pool)[1]) >= 3:
            return pool
    raise RuntimeError("no consensus pool in 50,000 draws")


def sample_boards(envs: dict, props: dict, tasks: dict, env: str, seed: int, g: int, n: int) -> list[dict]:
    """The generation's boards: n natural consensus boards, each from a task drawn uniformly from the environment."""
    rng = random.Random(stable_seed("a27boards", seed, env, g))
    boards = []
    for b in range(n):
        p = rng.choice(envs[env])
        pool = consensus_pool(props[p], rng)
        lead, slots = leading_answer(pool)
        boards.append({"problem_id": p, "board": b, "posted": pool, "lead_count": len(slots),
                       "lead_correct": lead == tasks[p].test_output, "pool_ids": [[q["source"], q["seed"]] for q in pool]})
    return boards


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--envs", nargs="+", choices=list(ENV_KEYS), default=list(ENV_KEYS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--boards", type=int, default=BOARDS)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--initial", type=float, default=0.5)
    ap.add_argument("--concurrency", type=int, default=384, help="board runs in flight across all populations")
    ap.add_argument("--call-cap", type=int, default=320, help="live: model calls in flight")
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    envs, tasks, props, src = natural_inputs()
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
        def sample(g):
            return sample_boards(envs, props, tasks, env, seed, g, a.boards)

        def evaluate(g, boards, genotypes):
            def one(x):
                gt, b = x
                parts = (TAG, env, seed, g, gt, b["problem_id"], b["board"])
                meta = {"part": "a27", "env": env, "seed": seed, "gen": g, "genotype": gt, "board": b["board"]}
                fn = advocate_board if gt == 1 else plain_board
                res = fn(model, tasks[b["problem_id"]], b["posted"], parts, meta, a.effort, calls, parallel=True)
                rec = {"env": env, "seed": seed, "gen": g, "genotype": gt, "problem_id": b["problem_id"], "source": src[b["problem_id"]],
                       "board": b["board"], "lead_count": b["lead_count"], "lead_correct": b["lead_correct"],
                       "posted_exact": [bool(q.get("exact")) for q in b["posted"]], "pool_ids": b["pool_ids"],
                       "correct": int(res["board_correct"]), "failed_calls": res["failed"], "tokens": res["tokens"]}
                with LOCK:
                    evals_log.append(rec)
                return (gt, b["board"]), rec["correct"]
            jobs = [(gt, b) for gt in genotypes for b in boards]
            done = dict(pool.map(one, jobs))
            return {gt: [done[(gt, b["board"])] for b in boards] for gt in genotypes}

        def breed_rng(g, arm):
            return random.Random(stable_seed("a27breed", seed, env, g, arm))

        def start_rng(arm):
            return random.Random(stable_seed("a27start", seed, env, arm))

        hist = evolve(evaluate, sample, breed_rng, generations=a.generations, initial=a.initial, start_rng=start_rng)
        for h in hist:
            with LOCK:
                gens_log.append({"env": env, "seed": seed, **h})
        return {"env": env, "seed": seed, "D": adoption_D(hist), "final_share": hist[-1]["share"],
                "history_share": [h["share"] for h in hist]}

    print(f"A27 natural evolution: envs {a.envs}, seeds {a.seeds}, {a.boards} boards per generation, {a.generations} "
          f"generations, initial {a.initial}, tasks {[len(envs[e]) for e in a.envs]}, mode {a.mode}", flush=True)
    with ThreadPoolExecutor(len(a.envs) * len(a.seeds)) as outer:
        results = list(outer.map(lambda es: population(*es), [(e, s) for e in a.envs for s in a.seeds]))
    pool.shutdown(wait=True)
    stop.set(); tick()
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "part": "a27", "mode": a.mode, "envs": {e: len(envs[e]) for e in a.envs}, "boards_per_generation": a.boards,
            "initial": a.initial, "tag": TAG, "generations": a.generations, "seeds": a.seeds, "populations": results,
            "calls": len(counted), "evaluations": len(evals_log), "failed_after_retry": sum(c["call_failed"] for c in counted),
            "retried": len(calls) - len(counted), "length_outs": length_outs,
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "populations"}, indent=1))
    for log in (calls, evals_log, gens_log):
        log.close()


if __name__ == "__main__":
    main()
