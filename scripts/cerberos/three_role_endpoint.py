"""The three-role evolution (A28's design) for any model behind an --endpoint, with boards drawn from its answer bank.

What A33 did for Claude Haiku through the Batch API, for a local server: no solo call is made. Each generation's
boards are drawn from the model's banked answers (scripts/cerberos/bank.py), voting is read off the ten drawn answers,
and only the plain board's five deliberators and the advocate board's advocate and four deciders are called.

Unchanged from A28, imported: the two-gene rules (scripts/a28/common.evolve2), the board draw
(scripts/a28/three_role_evolve.sample_boards) and the institutions (scripts/a23/common.plain_board, advocate_board).
The model's own: the bank, its Trap and Easy tasks (the bank folder's task_classes.json), the seeds and the call-seed
tag, which a registration fixes before the run.

Calls block, as in every Luna run; --call-cap limits how many are in flight. Point --endpoint at
scripts/cerberos/proxy.py started with --cache and a stopped run can simply be started again with the same seeds and a
new --out: every answer already given comes back from the cache and only the missing calls reach a GPU.

  --mode fake   FakeModel, no network (the offline check);   --mode live   the model server.
  --start mixed is for tests only (4 voters, 4 boards and 4 advocate boards at generation 0).
Logs: calls_partial.jsonl, evals.jsonl, gens.jsonl; at the end calls.jsonl and summary.json, in A28's shape, so
scripts/a33/analyze_a33.analyze reads them (with thresholds from the model's own replay)."""
from __future__ import annotations

import argparse, json, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a23.common import GatedModel, advocate_board, plain_board
from scripts.a28.common import S_advocate_given_board, S_board, evolve2
from scripts.a28.three_role_evolve import MIXED_START, sample_boards
from scripts.cerberos import bank as bank_mod
from scripts.group_structure_evolution import FakeModel, LiveModel, check_local_sampling, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
BOARDS = 36


def inputs(bank_dir: pathlib.Path) -> tuple[dict, dict, dict, dict]:
    """(environment -> task ids, task id -> ArcTask, task id -> banked answers, task id -> benchmark)."""
    from scripts.a32.common import arc_tasks
    bank, cls = bank_mod.read(bank_dir)
    envs = {e: sorted(p for p, x in cls["env"].items() if x == e) for e in ("Trap", "Easy", "Hill")}
    arc = arc_tasks()
    return envs, {p: arc[cls["benchmark"][p]][p] for p in cls["env"]}, {p: bank[p] for p in cls["env"]}, cls["benchmark"]


def run(model, envs: dict, tasks: dict, props: dict, src: dict, env_names: list[str], seeds: list[int], *, tag: int,
        boards: int = BOARDS, generations: int = 12, effort: str = "medium", start: list | None = None, board_workers: int = 1,
        calls: list | None = None, evals_log: list | None = None, gens_log: list | None = None) -> list[dict]:
    """Evolve every (environment, seed) population; A28's per-population results. board_workers > 1 evaluates boards,
    and populations, side by side (the model wrapper limits the calls in flight)."""
    calls = [] if calls is None else calls; evals_log = [] if evals_log is None else evals_log; gens_log = [] if gens_log is None else gens_log
    parallel = board_workers > 1
    pool = ThreadPoolExecutor(board_workers) if parallel else None

    def population(env: str, seed: int) -> dict:
        def sample(g):
            return sample_boards(envs, props, tasks, env, seed, g, boards)

        def evaluate(g, bs, need):
            def one(b):
                task = tasks[b["problem_id"]]
                meta = {"part": "three_role", "env": env, "seed": seed, "gen": g, "board": b["board"]}
                rec = {"env": env, "seed": seed, "gen": g, "board": b["board"], "problem_id": b["problem_id"], "source": src[b["problem_id"]],
                       "consensus": b["consensus"], "lead_correct": b["lead_correct"], "posted_exact": [bool(q.get("exact")) for q in b["posted"]],
                       "ids": b["ids"], "need": need, "V": b["vote_correct"], "B": None, "A": None, "tokens": {}, "failed_calls": 0}
                if "B" in need or ("A" in need and not b["consensus"]):
                    r = plain_board(model, task, b["posted"], (tag, env, seed, g, "B", b["problem_id"], b["board"]), {**meta, "institution": "B"},
                                    effort, calls, parallel=parallel)
                    rec["B"] = int(r["board_correct"]); rec["tokens"]["B"] = r["tokens"]; rec["failed_calls"] += r["failed"]
                if "A" in need:
                    if b["consensus"]:
                        r = advocate_board(model, task, b["posted"], (tag, env, seed, g, "A", b["problem_id"], b["board"]), {**meta, "institution": "A"},
                                           effort, calls, parallel=parallel)
                        rec["A"] = int(r["board_correct"]); rec["tokens"]["A"] = r["tokens"]; rec["failed_calls"] += r["failed"]
                    else:
                        rec["A"] = rec["B"]   # no consensus: the triggered advocate stays silent and the plain board decides
                with LOCK:
                    evals_log.append(rec)
                return rec
            recs = list(pool.map(one, bs)) if parallel else [one(b) for b in bs]
            return {ph: [r[ph] for r in recs] for ph in need}

        def breed_rng(g, arm):
            return random.Random(stable_seed("a28breed", seed, env, g, arm))

        hist = evolve2(evaluate, sample, breed_rng, generations=generations, start=start)
        with LOCK:
            for h in hist:
                gens_log.append({"env": env, "seed": seed, **h})
        return {"env": env, "seed": seed, "S_board": S_board(hist), "S_advocate_given_board": S_advocate_given_board(hist),
                "final_share": hist[-1]["share"], "history_share": [h["share"] for h in hist]}

    pops = [(e, s) for e in env_names for s in seeds]
    try:
        if not parallel:
            return [population(e, s) for e, s in pops]
        with ThreadPoolExecutor(len(pops)) as outer:
            return list(outer.map(lambda k: population(*k), pops))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--bank", required=True, help="folder written by scripts/cerberos/bank.py")
    ap.add_argument("--model", default=None); ap.add_argument("--endpoint", default=None); ap.add_argument("--api-key-env", default="LOCAL_KEY")
    ap.add_argument("--extra-body-json", default=None); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--allow-temperature-zero", action="store_true")
    ap.add_argument("--effort", default="medium"); ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--envs", nargs="+", choices=["Trap", "Easy", "Hill"], default=["Trap", "Easy"])
    ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--tag", type=int, required=True, help="the call-seed tag fixed by the registration")
    ap.add_argument("--boards", type=int, default=BOARDS); ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--start", choices=["voters", "mixed"], default="voters")
    ap.add_argument("--call-cap", type=int, default=64, help="most model calls in flight")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    envs, tasks, props, src = inputs(ROOT / a.bank)
    short = [e for e in a.envs if len(envs[e]) < 2]
    if short:
        raise SystemExit(f"the bank has fewer than two tasks in {short}")
    if a.mode == "live":
        if not (a.model and a.endpoint):
            raise SystemExit("--mode live needs --model and --endpoint")
        check_local_sampling(a.endpoint, a.temperature, a.allow_temperature_zero)
        model = GatedModel(LiveModel(a.model, a.max_tokens, None, a.temperature, 1.0, endpoint=a.endpoint, api_key_env=a.api_key_env,
                                     extra_body=json.loads(a.extra_body_json) if a.extra_body_json else None), a.call_cap)
    else:
        model = FakeModel()
    calls = DurableLog(out / "calls_partial.jsonl"); evals_log = DurableLog(out / "evals.jsonl"); gens_log = DurableLog(out / "gens.jsonl")
    t_start = time.time(); stop = threading.Event()

    def ticker() -> None:
        while not stop.wait(60):
            with LOCK:
                n, failed, ne = len(calls), sum(c["call_failed"] for c in calls), len(evals_log)
            print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {ne} board records, {round((time.time() - t_start) / 60)} min", flush=True)
    threading.Thread(target=ticker, daemon=True).start()
    print(f"three-role evolution on {a.model if a.mode == 'live' else 'FakeModel'}: envs {a.envs} (tasks {[len(envs[e]) for e in a.envs]}), "
          f"{len(a.seeds)} seeds, {a.boards} boards a generation, {a.generations} generations, start {a.start}", flush=True)
    results = run(model, envs, tasks, props, src, a.envs, a.seeds, tag=a.tag, boards=a.boards, generations=a.generations, effort=a.effort,
                  start=MIXED_START if a.start == "mixed" else None, board_workers=a.call_cap if a.mode == "live" else 1,
                  calls=calls, evals_log=evals_log, gens_log=gens_log)
    stop.set()
    counted = [c for c in calls if not c.get("is_retry_source")]
    summ = {"model": a.model if a.mode == "live" else "fake", "part": "three_role_endpoint", "mode": a.mode, "bank": a.bank,
            "envs": {e: len(envs[e]) for e in a.envs}, "boards_per_generation": a.boards, "tag": a.tag, "generations": a.generations,
            "start": a.start, "seeds": a.seeds, "populations": results, "calls": len(counted), "board_records": len(evals_log),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "length_outs": sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or "")),
            "prompt_tokens": sum(c["prompt_tokens"] for c in calls), "completion_tokens": sum(c["completion_tokens"] for c in calls),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "populations"}, indent=1))
    for log in (calls, evals_log, gens_log):
        log.close()


if __name__ == "__main__":
    main()
