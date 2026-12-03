"""A28: the three roles evolving from pure voters in one run (registered before any full-run call:
docs/exploratory_a28_three_role_evolution_2026-10-06.md).

Two genes (scripts/a28/common.py): the board (5 proposers and 5 deliberators against 10 voters) and the advocate (A22's
devil's advocate and 4 deciders in place of the 5 deliberators, acting where 3 or more of the 5 posted answers agree; it
is silent in a voting group). Every group starts as a pure voter; mutation brings in both genes.
Environments, by Luna's solve rate over all its banked proposer answers on the task: Trap = A25's 13 trap tasks (where
its wrong answers herd); Easy = tasks it solves more than half the time (voting is already about 98% right there);
optionally Hill = 0.05 to 0.5 (not in the proposed design). Trap tasks are excluded from the others.
Boards: each generation's 36 boards draw a task uniformly from the environment, then 10 of Luna's own banked answers on
it (A17's loader). Voting is the plurality of the 10 (no calls); the board and the advocate board post the first 5. The
plain board runs where B is present (and where A is present without a consensus), the advocate board where A is present
and 3 or more posted answers agree; each runs once per board per generation, shared by its copies and both arms.
A11's rules with two genes, 12 generations, population 12, a random-parent control arm in lockstep. Seeds 128101 to
128124; call-seed tag 128100.

  --mode fake   FakeModel (and fake advocate replies), no network;   --mode live   OpenRouter.
  --start voters (default; the registered design)   --start mixed (smoke test only: 4 voters, 4 boards and 4 advocate
  boards at generation 0, so that every institution runs live).
Logs: calls_partial.jsonl, evals.jsonl (one record per board and generation, with every institution run on it),
gens.jsonl; at the end calls.jsonl and summary.json."""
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
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments.devils_advocate import leading_answer
from scripts.a17.planted_board import load_proposals
from scripts.a19.common import LOCK, ROOT, DurableLog, prepare_out
from scripts.a23.common import GatedModel, advocate_board, plain_board
from scripts.a28.common import S_advocate_given_board, S_board, evolve2
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, stable_seed

TAG = 128100
SEEDS = list(range(128101, 128125))
BOARDS, N_VOTERS, N_POSTED = 36, 10, 5
MIXED_START = [(0, 0)] * 4 + [(1, 0)] * 4 + [(1, 1)] * 4   # smoke test only


def inputs() -> tuple[dict, dict, dict, dict]:
    """(environment -> task ids, task id -> ArcTask, task id -> proposals, task id -> benchmark)."""
    atlas = json.loads((ROOT / "docs/a10_data/a10_task_atlas.json").read_text())
    src = {t["problem_id"]: b for b, v in atlas.items() for t in v["tasks"]}
    props = load_proposals(set(src))
    trap = set(json.loads((ROOT / "docs/a25_data/tasks.json").read_text())["trap"])
    solo = {p: sum(q["exact"] for q in ps) / len(ps) for p, ps in props.items()}
    envs = {"Trap": sorted(trap),
            "Easy": sorted(p for p in src if p not in trap and solo[p] > 0.5),
            "Hill": sorted(p for p in src if p not in trap and 0.05 <= solo[p] <= 0.5)}
    ids = set(envs["Trap"]) | set(envs["Easy"]) | set(envs["Hill"])
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    tasks = {p: (a1 if src[p] == "arc1" else a2)[p] for p in ids}
    return envs, tasks, props, src


def sample_boards(envs, props, tasks, env, seed, g, n) -> list[dict]:
    rng = random.Random(stable_seed("a28boards", seed, env, g))
    out = []
    for b in range(n):
        p = rng.choice(envs[env])
        ten = rng.sample(props[p], N_VOTERS)
        posted = ten[:N_POSTED]
        lead, slots = leading_answer(posted)
        out.append({"problem_id": p, "board": b, "ten": ten, "posted": posted, "consensus": len(slots) >= 3,
                    "lead_correct": lead == tasks[p].test_output,
                    "vote_correct": int(plurality_vote([q["grid"] for q in ten])[0] == tasks[p].test_output),
                    "ids": [[q["source"], q["seed"]] for q in ten]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--envs", nargs="+", choices=["Trap", "Easy", "Hill"], default=["Trap", "Easy"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--boards", type=int, default=BOARDS)
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--start", choices=["voters", "mixed"], default="voters")
    ap.add_argument("--concurrency", type=int, default=384)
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
    evals_log = DurableLog(out / "evals.jsonl")
    gens_log = DurableLog(out / "gens.jsonl")
    pool = ThreadPoolExecutor(a.concurrency)
    t_start = time.time(); stop = threading.Event()

    def tick():
        with LOCK:
            n, failed, ne, ng = len(calls), sum(c["call_failed"] for c in calls), len(evals_log), len(gens_log)
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {ne} board records, {ng} generation records, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop():
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()

    def population(env: str, seed: int) -> dict:
        def sample(g):
            return sample_boards(envs, props, tasks, env, seed, g, a.boards)

        def evaluate(g, boards, need):
            def one(b):
                task = tasks[b["problem_id"]]
                meta = {"part": "a28", "env": env, "seed": seed, "gen": g, "board": b["board"]}
                rec = {"env": env, "seed": seed, "gen": g, "board": b["board"], "problem_id": b["problem_id"],
                       "source": src[b["problem_id"]], "consensus": b["consensus"], "lead_correct": b["lead_correct"],
                       "posted_exact": [bool(q.get("exact")) for q in b["posted"]], "ids": b["ids"], "need": need,
                       "V": b["vote_correct"], "B": None, "A": None, "tokens": {}, "failed_calls": 0}
                if "B" in need or ("A" in need and not b["consensus"]):
                    r = plain_board(model, task, b["posted"], (TAG, env, seed, g, "B", b["problem_id"], b["board"]),
                                    {**meta, "institution": "B"}, a.effort, calls, parallel=True)
                    rec["B"] = int(r["board_correct"]); rec["tokens"]["B"] = r["tokens"]; rec["failed_calls"] += r["failed"]
                if "A" in need:
                    if b["consensus"]:
                        r = advocate_board(model, task, b["posted"], (TAG, env, seed, g, "A", b["problem_id"], b["board"]),
                                           {**meta, "institution": "A"}, a.effort, calls, parallel=True)
                        rec["A"] = int(r["board_correct"]); rec["tokens"]["A"] = r["tokens"]; rec["failed_calls"] += r["failed"]
                    else:
                        rec["A"] = rec["B"]   # no consensus: the triggered advocate stays silent and the plain board decides
                with LOCK:
                    evals_log.append(rec)
                return rec
            recs = list(pool.map(one, boards))
            return {ph: [r[ph] for r in recs] for ph in need}

        def breed_rng(g, arm):
            return random.Random(stable_seed("a28breed", seed, env, g, arm))

        hist = evolve2(evaluate, sample, breed_rng, generations=a.generations, start=MIXED_START if a.start == "mixed" else None)
        for h in hist:
            with LOCK:
                gens_log.append({"env": env, "seed": seed, **h})
        return {"env": env, "seed": seed, "S_board": S_board(hist), "S_advocate_given_board": S_advocate_given_board(hist),
                "final_share": hist[-1]["share"], "history_share": [h["share"] for h in hist]}

    print(f"A28 three-role evolution: envs {a.envs} (tasks {[len(envs[e]) for e in a.envs]}), seeds {a.seeds}, {a.boards} boards per "
          f"generation, {a.generations} generations, start {a.start}, mode {a.mode}", flush=True)
    with ThreadPoolExecutor(len(a.envs) * len(a.seeds)) as outer:
        results = list(outer.map(lambda es: population(*es), [(e, s) for e in a.envs for s in a.seeds]))
    pool.shutdown(wait=True)
    stop.set(); tick()
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "part": "a28", "mode": a.mode, "envs": {e: len(envs[e]) for e in a.envs}, "boards_per_generation": a.boards,
            "tag": TAG, "generations": a.generations, "start": a.start, "seeds": a.seeds, "populations": results, "calls": len(counted),
            "board_records": len(evals_log), "failed_after_retry": sum(c["call_failed"] for c in counted),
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
