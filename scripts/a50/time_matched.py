"""A50 step 3: the main test, A49's design on the screened problems (registration:
docs/exploratory_a50_screened_time_matched_2026-10-30.md).

Identical to A49 (scripts/a49/time_matched.py, whose run_pool, conversation and summary are used unchanged): on each
pool, launched at one instant, the board (5 proposers, then 5 half_all_prc deliberators launched when all 5 proposers
have returned; T_B = the last deliberator's end) and the conversation (A48's prompts, reconsidering until its first
round that ends after T_B, at most 16 rounds; a round failing after its retry ends it). What differs is only the input:
the problems are docs/a50_data/tasks.json (ARC-AGI-1 evaluation and ARC-AGI-2 training), the pool order is
stable_seed("a50order", model), up to 4 pools per problem, and the seed salt is "a50" ("a50smoke" for the smoke test).
Stop rules as A49: ceiling with an in-flight allowance, more than 5% of finished calls failed after retry, STOP file."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a47.timed_replay import Ledger, make_client
from scripts.a48.end_to_end import CONTINUE, EFFORT, MAX_TOKENS, MODELS, fake_sender, live_sender, price_for, transport_for
from scripts.a49.time_matched import FAIL_LIMIT, FAIL_MIN_CALLS, MAX_ROUNDS, POOL_CONCURRENCY, Ctx, run_pool, summarize
from scripts.a50.screen import load_problems

ROOT = pathlib.Path(__file__).resolve().parents[2]
POOLS_MAX = 4


def registered(ms: str, path: str = "docs/a50_data/tasks.json") -> dict:
    return json.loads((ROOT / path).read_text())[ms]


def select(order: list[dict], per_task: int, smoke: int | None) -> list[dict]:
    return order[:smoke] if smoke else [p for p in order if p["pool"] < per_task]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(MODELS), required=True)
    ap.add_argument("--pools-per-task", type=int, default=POOLS_MAX)
    ap.add_argument("--smoke", type=int, default=None)
    ap.add_argument("--salt", default="a50")
    ap.add_argument("--concurrency", type=int, default=POOL_CONCURRENCY)
    ap.add_argument("--ceiling", type=float, default=None)
    ap.add_argument("--pool-allowance", type=float, default=0.0)
    ap.add_argument("--tasks", default="docs/a50_data/tasks.json")
    ap.add_argument("--fake-scale", type=float, default=2e-6)
    ap.add_argument("--fake-fail-every", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ms = a.model_set
    if not 3 <= a.pools_per_task <= POOLS_MAX and not a.smoke:
        raise SystemExit("--pools-per-task must be 3 or 4 (registration)")
    if a.mode == "live" and a.ceiling is None:
        raise SystemExit("a live run needs --ceiling")
    reg = registered(ms, a.tasks)
    if not reg["chosen"]:
        raise SystemExit(f"{ms}: {reg['status']}")
    out = prepare_out(ROOT, a.out)
    ctx = Ctx(); ctx.ms, ctx.mode, ctx.salt, ctx.effort = ms, a.mode, a.salt, EFFORT
    ctx.tasks = load_problems({p: v["source"] for p, v in reg["chosen"].items()}); ctx.source = {p: v["source"] for p, v in reg["chosen"].items()}
    ctx.picks = select(reg["pool_order"], a.pools_per_task, a.smoke)
    ctx.transport, ctx.price = transport_for(ms), price_for(ms)
    if a.mode == "live":
        from scripts.charter_evolution_arc import load_env
        load_env(ROOT)
        ctx.send = live_sender(make_client(), MODELS[ms]["model"], ctx.transport)
    else:
        ctx.send = fake_sender(ctx.price, a.fake_scale, a.fake_fail_every)
    ctx.ledger = Ledger(out / "attempts.jsonl", ctx.price)
    ctx.launches = DurableLog(out / "launches.jsonl"); ctx.calls = DurableLog(out / "calls_partial.jsonl")
    ctx.turns = DurableLog(out / "turns_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    ctx.lock = threading.Lock(); ctx.concurrency = a.concurrency
    state = {"in_flight": 0, "stop": None}; skipped: list[int] = []
    (out / "plan.json").write_text(json.dumps({"model_set": ms, "model": MODELS[ms]["model"], "pools_per_task": a.pools_per_task, "smoke": a.smoke,
                                               "salt": a.salt, "ceiling": a.ceiling, "pool_allowance": a.pool_allowance, "concurrency": a.concurrency,
                                               "effort": EFFORT, "max_tokens": MAX_TOKENS, "max_rounds": MAX_ROUNDS,
                                               "provider_routing": ctx.transport["provider"], "continue": CONTINUE,
                                               "pools": [[p["order"], p["problem_id"], p["pool"]] for p in ctx.picks]}, indent=0))
    t_start = time.time(); stop_loop = threading.Event()

    def loop() -> None:
        while not stop_loop.wait(60):
            with ctx.lock:
                fl = state["in_flight"]
            final = [c for c in list(ctx.calls) if not c.get("is_retry_source")]
            print(f"[{time.strftime('%H:%M:%S')}] {len(rows_log)} of {len(ctx.picks)} pools done, {fl} in flight, {ctx.ledger.attempts} attempts, "
                  f"{sum(c['call_failed'] for c in final)} failed after retry, spent {ctx.ledger.spent:.4f}, {round((time.time() - t_start) / 60, 1)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A50 {ms}: {len(ctx.picks)} pools, {a.concurrency} in flight, mode {a.mode}, salt {a.salt}, ceiling {a.ceiling}, allowance {a.pool_allowance}", flush=True)

    def gate() -> str | None:
        if (out / "STOP").exists():
            return "stop file"
        if a.ceiling is not None and ctx.ledger.spent + state["in_flight"] * a.pool_allowance >= a.ceiling:
            return "ceiling"
        final = [c for c in list(ctx.calls) if not c.get("is_retry_source")]
        if len(final) >= FAIL_MIN_CALLS and sum(c["call_failed"] for c in final) / len(final) > FAIL_LIMIT:
            return "failures"
        return None

    def job(i: int):
        pick = ctx.picks[i]
        with ctx.lock:
            why = state["stop"] or gate()
            if why:
                state["stop"] = why; skipped.append(i)
                return i, None
            state["in_flight"] += 1
        try:
            row = run_pool(ctx, pick)
        finally:
            with ctx.lock:
                state["in_flight"] -= 1
        with LOCK:
            rows_log.append(row)
        return i, row

    with ThreadPoolExecutor(a.concurrency) as ex:
        done = dict(ex.map(job, range(len(ctx.picks))))
    stop_loop.set()
    rows = [done[i] for i in range(len(ctx.picks)) if done.get(i) is not None]
    summ = summarize(ctx, rows, skipped, state["stop"], t_start)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1), flush=True)
    for log in (ctx.launches, ctx.calls, ctx.turns, rows_log):
        log.close()
    ctx.ledger.close()


if __name__ == "__main__":
    main()
