"""A33: the three roles evolving from pure voters on Claude Haiku 5.5 (registration:
docs/exploratory_a33_haiku_three_role_evolution_2026-10-10.md). A28's experiment on a second model.

Unchanged from A28: the two-gene rules (scripts/a28/common.evolve2: the board gene and the advocate gene, population
12, every group a pure voter at generation 0, the top 4 kept, mutation 0.1 a gene, a random-parent control in
lockstep), the way boards are drawn (scripts/a28/three_role_evolve.sample_boards: a task drawn uniformly from the
environment, then 10 of the model's own banked answers on it, the first 5 posted), and the institutions
(scripts/a23/common.plain_board and advocate_board: voting is the plurality of the 10 and needs no call; the plain
board is 5 deliberators; the advocate board is A22's advocate and 4 deciders, run where 3 or more posted answers agree,
the plain board elsewhere).
Haiku's own: the answers (the 36,966 proposer answers on file from A30) and the environments (Trap and Easy from
docs/a32_data/haiku_task_classes.json, fixed before A32 ran). Seeds 133101 to 133124; call-seed tag 133100.

Transport: OpenRouter's Batch API with the answer cache. Every population is advanced from this one thread. In each
pass a population is replayed from generation 0, finished generations coming from memory; at the first generation whose
answers are not all in the cache it queues the calls it needs next (the plain boards' deliberators and the advocates;
on the following pass, the deciders, who must read the advocate's case) and stops. Then the wave goes out as batches
and the pass repeats. The calls are the ones a synchronous run would make, and the evolution is evolve2's own.

  --mode fake   FakeModel, no network;   --mode live   Haiku through the Batch API (needs --batch-json).
  --start mixed is for tests only (4 voters, 4 boards and 4 advocate boards at generation 0).
Logs: calls_partial.jsonl, evals.jsonl (one record per board and generation), gens.jsonl; at the end calls.jsonl and
summary.json (the same shape as A28's, so the same analysis reads it)."""
from __future__ import annotations

import argparse, json, pathlib, random, sys, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.experiments.group_structure import deliberator_schema, render_deliberator_prompt, select_visible
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a23.common import N_DELIB, RULES, STRUCTURE, advocate_board, plain_board
from scripts.a28.common import S_advocate_given_board, S_board, evolve2
from scripts.a28.three_role_evolve import MIXED_START, sample_boards
from scripts.a32.advocate_bank import queue_board
from scripts.a32.common import ROOT, arc_tasks, haiku_bank
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, stable_seed

TAG = 133100
SEEDS = list(range(133101, 133125))
MODEL = "anthropic/claude-haiku-5.5"
BOARDS = 36
MAX_PASSES = 120


class NotReady(Exception):
    """This population's next generation is waiting for answers."""


def inputs() -> tuple[dict, dict, dict, dict]:
    """(environment -> task ids, task id -> ArcTask, task id -> banked answers, task id -> benchmark)."""
    classes = json.loads((ROOT / "docs/a32_data/haiku_task_classes.json").read_text())
    src = {}
    for line in open(ROOT / "docs/a32_data/pool_bank.jsonl"):
        u = json.loads(line); src[u["problem_id"]] = u["source"]
    props = haiku_bank()
    on_file = sum(len(v) for v in props.values())
    if on_file != classes["proposals_on_file"]:
        raise SystemExit(f"{on_file} banked answers on disk, {classes['proposals_on_file']} when the task classes were fixed; refusing to run")
    envs = {e: sorted(p for p, x in classes["env"].items() if x == e) for e in ("Trap", "Easy", "Hill")}
    arc = arc_tasks()
    return envs, {p: arc[src[p]][p] for p in classes["env"]}, props, src


def queue_plain(model, task, posted: list[dict], parts: tuple, effort: str) -> int:
    """Queue the five deliberator calls of plain_board (its requests, line for line) and return how many were queued."""
    from evo_blackboard.agents.batch_client import Deferred
    shown = [{"slot": n, "grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"]} for n, q in enumerate(posted)]
    queued = 0; scratch: list = []
    for j in range(N_DELIB):
        vis = select_visible(shown, STRUCTURE, random.Random(stable_seed("a23vis", *parts, j)))
        try:
            one_call(model, task, render_deliberator_prompt(task, vis, STRUCTURE), deliberator_schema(task, STRUCTURE), effort,
                     stable_seed("a23del", *parts, j), {"role": "deliberator", "slot": j}, scratch)
        except Deferred:
            queued += 1
    return queued


def stop_if_breaker_open(client) -> None:
    """End the run if the batch circuit breaker has opened (too many requests came back without an answer). Once it is
    open nothing more is sent and every further call fails at once, so boards read after that would be read from
    failed calls; the run stops instead, before reading any."""
    if any(d.tripped for d in client._dispatchers.values()):
        raise SystemExit("the batch circuit breaker is open (too many requests came back without an answer); stopping before any board is read")


def run(model, envs: dict, tasks: dict, props: dict, src: dict, env_names: list[str], seeds: list[int], *, boards: int = BOARDS,
        generations: int = 12, effort: str = "medium", start: list | None = None, deferred: bool = False,
        calls: list | None = None, evals_log: list | None = None, gens_log: list | None = None, say=print) -> list[dict]:
    """Evolve every (environment, seed) population and return A28's per-population results. deferred: the model is a
    batch client in defer mode and populations advance by passes (see the module note); otherwise every call blocks."""
    calls = [] if calls is None else calls; evals_log = [] if evals_log is None else evals_log; gens_log = [] if gens_log is None else gens_log
    memo: dict = {}; state = {"queued": 0}

    def population(env: str, seed: int) -> dict:
        def sample(g):
            return sample_boards(envs, props, tasks, env, seed, g, boards)

        def evaluate(g, bs, need):
            if (env, seed, g) in memo:
                return memo[(env, seed, g)]
            wants = [(b, "B" in need or ("A" in need and not b["consensus"]), "A" in need and b["consensus"]) for b in bs]
            if deferred:
                stop_if_breaker_open(model.client)
                queued = 0
                for b, want_b, want_a in wants:
                    task = tasks[b["problem_id"]]
                    if want_b:
                        queued += queue_plain(model, task, b["posted"], (TAG, env, seed, g, "B", b["problem_id"], b["board"]), effort)
                    if want_a:
                        queued += queue_board(model, task, b["posted"], (TAG, env, seed, g, "A", b["problem_id"], b["board"]), effort, STRUCTURE, RULES)
                if queued:
                    state["queued"] += queued
                    raise NotReady
                stop_if_breaker_open(model.client)
            recs = []
            for b, want_b, want_a in wants:
                task = tasks[b["problem_id"]]
                meta = {"part": "a33", "env": env, "seed": seed, "gen": g, "board": b["board"]}
                rec = {"env": env, "seed": seed, "gen": g, "board": b["board"], "problem_id": b["problem_id"], "source": src[b["problem_id"]],
                       "consensus": b["consensus"], "lead_correct": b["lead_correct"], "posted_exact": [bool(q.get("exact")) for q in b["posted"]],
                       "ids": b["ids"], "need": need, "V": b["vote_correct"], "B": None, "A": None, "tokens": {}, "failed_calls": 0}
                if want_b:
                    r = plain_board(model, task, b["posted"], (TAG, env, seed, g, "B", b["problem_id"], b["board"]), {**meta, "institution": "B"}, effort, calls)
                    rec["B"] = int(r["board_correct"]); rec["tokens"]["B"] = r["tokens"]; rec["failed_calls"] += r["failed"]
                if "A" in need:
                    if want_a:
                        r = advocate_board(model, task, b["posted"], (TAG, env, seed, g, "A", b["problem_id"], b["board"]), {**meta, "institution": "A"}, effort, calls)
                        rec["A"] = int(r["board_correct"]); rec["tokens"]["A"] = r["tokens"]; rec["failed_calls"] += r["failed"]
                    else:
                        rec["A"] = rec["B"]   # no consensus: the triggered advocate stays silent and the plain board decides
                recs.append(rec)
            with LOCK:
                for rec in recs:
                    evals_log.append(rec)
            memo[(env, seed, g)] = {ph: [r[ph] for r in recs] for ph in need}
            return memo[(env, seed, g)]

        def breed_rng(g, arm):
            return random.Random(stable_seed("a28breed", seed, env, g, arm))

        hist = evolve2(evaluate, sample, breed_rng, generations=generations, start=start)
        with LOCK:
            for h in hist:
                gens_log.append({"env": env, "seed": seed, **h})
        return {"env": env, "seed": seed, "S_board": S_board(hist), "S_advocate_given_board": S_advocate_given_board(hist),
                "final_share": hist[-1]["share"], "history_share": [h["share"] for h in hist]}

    pops = [(e, s) for e in env_names for s in seeds]
    if not deferred:
        return [population(e, s) for e, s in pops]
    from evo_blackboard.agents.batch_client import Deferred
    client = model.client; done: dict = {}
    for n in range(1, MAX_PASSES + 1):
        stop_if_breaker_open(client)
        state["queued"] = 0; client.defer = True
        try:
            for k in pops:
                if k not in done:
                    try:
                        done[k] = population(*k)
                    except NotReady:
                        pass
                    except Deferred:      # a call the queueing step did not foresee: it is queued now, so wait for it too
                        state["queued"] += 1
        finally:
            client.defer = False
        gens_done = len(memo)
        if len(done) == len(pops):
            say(f"[{time.strftime('%H:%M:%S')}] pass {n}: all {len(pops)} populations finished ({gens_done} generations evaluated)")
            return [done[k] for k in pops]
        if not state["queued"]:
            raise SystemExit(f"pass {n}: {len(pops) - len(done)} populations unfinished and nothing queued; stopping")
        say(f"[{time.strftime('%H:%M:%S')}] pass {n}: {len(done)} of {len(pops)} populations finished, {gens_done} of {len(pops) * generations} "
            f"generations evaluated; {state['queued']} calls queued; waiting for the batches")
        say(f"[{time.strftime('%H:%M:%S')}] pass {n} back: {client.wait_deferred()}")
    raise SystemExit(f"{MAX_PASSES} passes without finishing; stopping")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default=MODEL); ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--extra-body-json", default='{"top_p":null,"seed":null}')
    ap.add_argument("--batch-json", default=None, help='live: {"provider":"anthropic","cache":...,"ledger":...,"sync_below":200}')
    ap.add_argument("--envs", nargs="+", choices=["Trap", "Easy", "Hill"], default=["Trap", "Easy"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--boards", type=int, default=BOARDS); ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--start", choices=["voters", "mixed"], default="voters")
    ap.add_argument("--price-in", type=float, default=0.05); ap.add_argument("--price-out", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    envs, tasks, props, src = inputs()
    if a.mode == "live":
        load_env(ROOT)
        if not a.batch_json:
            raise SystemExit("--mode live needs --batch-json (this run goes through the Batch API with an answer cache)")
        model = LiveModel(a.model, a.max_tokens, None, a.temperature, 1.0, extra_body=json.loads(a.extra_body_json), batch=json.loads(a.batch_json))
    else:
        model = FakeModel()
    calls = DurableLog(out / "calls_partial.jsonl"); evals_log = DurableLog(out / "evals.jsonl"); gens_log = DurableLog(out / "gens.jsonl")
    t_start = time.time()
    print(f"A33 three-role evolution on {a.model if a.mode == 'live' else 'FakeModel'}: envs {a.envs} (tasks {[len(envs[e]) for e in a.envs]}), "
          f"{len(a.seeds)} seeds, {a.boards} boards a generation, {a.generations} generations, start {a.start}, mode {a.mode}", flush=True)
    results = run(model, envs, tasks, props, src, a.envs, a.seeds, boards=a.boards, generations=a.generations, effort=a.effort,
                  start=MIXED_START if a.start == "mixed" else None, deferred=a.mode == "live", calls=calls, evals_log=evals_log, gens_log=gens_log,
                  say=lambda m: print(m, flush=True))
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model if a.mode == "live" else "fake", "part": "a33", "mode": a.mode, "envs": {e: len(envs[e]) for e in a.envs},
            "boards_per_generation": a.boards, "tag": TAG, "generations": a.generations, "start": a.start, "seeds": a.seeds, "populations": results,
            "calls": len(counted), "board_records": len(evals_log), "failed_after_retry": sum(c["call_failed"] for c in counted),
            "retried": len(calls) - len(counted), "length_outs": length_outs,
            "cost_usd_at_batch_price_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            **({"batch_json": a.batch_json} if a.batch_json else {}), "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "populations"}, indent=1))
    for log in (calls, evals_log, gens_log):
        log.close()


if __name__ == "__main__":
    main()
