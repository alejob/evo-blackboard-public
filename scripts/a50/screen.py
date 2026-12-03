"""A50 step 1: the solve-rate screen (registration: docs/exploratory_a50_screened_time_matched_2026-10-30.md).

    python scripts/a50/screen.py --mode live --model-set luna --ceiling 6.70 --call-allowance 0.0024 --out runs/a50/screen_luna

Each candidate problem (docs/a50_data/candidates.json) is answered by the model alone, in A49's solver format and
settings (the curves' proposer prompt and schema, medium effort, 32,768 output tokens, A48's tier, provider and request
fields), staged:
  stage 1   3 attempts; a problem solved 3 of 3 is "above band (3 of 3)" and stops there
  stage 2   every other problem gets 3 more attempts; then solved 0 of 6: "below band"; 1 to 3: "in band"; 4 to 6: "above band"
An attempt is one call with one_call's single retry; a call that fails after its retry counts as not solved.
Seeds: stable_seed(<salt>, model set, problem, attempt index), salt "a50screen" (the main test uses "a50"). Screening
answers never enter the main test. Problems are submitted in a fixed shuffled order (stable_seed("a50screenorder",
model)), all stage-1 calls first; a problem's stage 2 is queued when its stage 1 has returned.
Stop rules, checked before each call starts (calls in flight finish): spend + calls in flight x --call-allowance >=
--ceiling; more than 5% of finished calls failed after retry (once at least 50 have finished); <out>/STOP exists. A
problem whose attempts were not all made is "unscreened" and cannot be selected.
Logs: attempts.jsonl (one timed record per attempt, A48's TimedCall), calls_partial.jsonl (one_call's records); at
the end results.json (per problem) and summary.json."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a47.timed_replay import Ledger, make_client
from scripts.a48.end_to_end import EFFORT, MAX_TOKENS, MODELS, TimedCall, fake_sender, live_sender, price_for, transport_for
from scripts.group_structure_evolution import one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCES = {"arc1": ("data/arc_agi_1", "evaluation"), "arc2t": ("data/arc_agi_2", "training")}
STAGE, FULL = 3, 6
CONCURRENCY = 64
FAIL_LIMIT, FAIL_MIN_CALLS = 0.05, 50


def load_problems(problems: dict[str, str]) -> dict:
    """{problem id: ArcTask} for the given {problem id: source}."""
    out = {}
    for src, (base, split) in SOURCES.items():
        want = {p for p, s in problems.items() if s == src}
        if want:
            for t in load_arc_tasks(split, data_root=ROOT / base):
                if t.problem_id in want:
                    out[t.problem_id] = t
    missing = sorted(set(problems) - set(out))
    if missing:
        raise SystemExit(f"{len(missing)} problems not found: {missing[:3]}")
    return out


def classify(results: list[dict]) -> str:
    """The screen class of one problem from its attempt results (each {k, solved, made})."""
    made = sorted((r for r in results if r["made"]), key=lambda r: r["k"])
    first = [r for r in made if r["k"] < STAGE]
    if len(first) < STAGE:
        return "unscreened"
    if all(r["solved"] for r in first):
        return "above_3of3"
    if len(made) < FULL:
        return "unscreened"
    n = sum(r["solved"] for r in made)
    return "below" if n == 0 else "band" if n <= 3 else "above"


def order(ms: str, pids: list[str]) -> list[str]:
    xs = sorted(pids); random.Random(stable_seed("a50screenorder", ms)).shuffle(xs)
    return xs


def run(ctx, pids: list[str], ceiling: float | None, allowance: float, out: pathlib.Path, concurrency: int) -> dict:
    """The staged screen. Returns {problem: [attempt results]}."""
    res: dict[str, list[dict]] = collections.defaultdict(list)
    lock = threading.Lock(); state = {"in_flight": 0, "outstanding": 0, "stop": None}; done = threading.Event()
    ex = ThreadPoolExecutor(concurrency)

    def gate() -> str | None:
        if (out / "STOP").exists():
            return "stop file"
        if ceiling is not None and ctx.ledger.spent + state["in_flight"] * allowance >= ceiling:
            return "ceiling"
        final = [c for c in list(ctx.calls) if not c.get("is_retry_source")]
        if len(final) >= FAIL_MIN_CALLS and sum(c["call_failed"] for c in final) / len(final) > FAIL_LIMIT:
            return "failures"
        return None

    def call(pid: str, k: int) -> None:
        with lock:
            why = state["stop"] or gate()
            if why:
                state["stop"] = why; res[pid].append({"k": k, "made": False, "solved": False, "failed": False}); return
            state["in_flight"] += 1
        task = ctx.tasks[pid]
        try:
            m = TimedCall(ctx.send, ctx.ledger, {"model_set": ctx.ms, "arm": "screen", "problem_id": pid, "screen_attempt": k}, None)
            rec = one_call(m, task, render_proposer_prompt(task), proposer_schema(task), EFFORT, stable_seed(ctx.salt, ctx.ms, pid, k),
                           {"phase": "screen", "screen_attempt": k}, ctx.calls)
            r = {"k": k, "made": True, "solved": bool(not rec["call_failed"] and rec["grid"] == task.test_output), "failed": bool(rec["call_failed"]),
                 "completion_tokens": rec.get("completion_tokens") or 0}
        except Exception as exc:  # noqa: BLE001 - one bad call must not end the screen
            r = {"k": k, "made": True, "solved": False, "failed": True, "error": f"{type(exc).__name__}: {exc}"[:200]}
        with lock:
            state["in_flight"] -= 1; res[pid].append(r)

    def submit(pid: str, k: int) -> None:
        with lock:
            state["outstanding"] += 1
        ex.submit(call, pid, k).add_done_callback(lambda f, pid=pid: finished(pid))

    queued: set[str] = set()   # problems whose stage 2 has been queued (two stage-1 calls can finish together)

    def finished(pid: str) -> None:
        with lock:
            rs = list(res[pid])
            stage2 = (pid not in queued and len(rs) == STAGE and all(r["made"] for r in rs) and not all(r["solved"] for r in rs)
                      and state["stop"] is None)
            if stage2:
                queued.add(pid)
        if stage2:
            for k in range(STAGE, FULL):
                submit(pid, k)
        with lock:
            state["outstanding"] -= 1
            if state["outstanding"] == 0:
                done.set()

    with lock:
        state["outstanding"] += 1   # a sentinel: the count cannot reach 0 while stage-1 calls are still being queued
    for pid in pids:
        for k in range(STAGE):
            submit(pid, k)
    with lock:
        state["outstanding"] -= 1
        if state["outstanding"] == 0:
            done.set()
    done.wait(); ex.shutdown(wait=True)
    ctx.stop = state["stop"]
    return res


class Ctx:
    pass


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(MODELS), required=True)
    ap.add_argument("--salt", default="a50screen")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY, help="calls in flight")
    ap.add_argument("--ceiling", type=float, default=None)
    ap.add_argument("--call-allowance", type=float, default=0.0, help="dollars per call in flight, added to spend for the ceiling")
    ap.add_argument("--limit", type=int, default=None, help="fake test: only the first N problems of the screen order")
    ap.add_argument("--candidates", default="docs/a50_data/candidates.json")
    ap.add_argument("--fake-scale", type=float, default=2e-6)
    ap.add_argument("--fake-fail-every", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.mode == "live" and a.ceiling is None:
        raise SystemExit("a live screen needs --ceiling")
    ms = a.model_set; out = prepare_out(ROOT, a.out)
    problems = json.loads((ROOT / a.candidates).read_text())["problems"]
    pids = order(ms, list(problems))[: a.limit] if a.limit else order(ms, list(problems))
    ctx = Ctx(); ctx.ms, ctx.salt = ms, a.salt
    ctx.tasks = load_problems({p: problems[p] for p in pids})
    transport, price = transport_for(ms), price_for(ms)
    if a.mode == "live":
        from scripts.charter_evolution_arc import load_env
        load_env(ROOT)
        ctx.send = live_sender(make_client(), MODELS[ms]["model"], transport)
    else:
        ctx.send = fake_sender(price, a.fake_scale, a.fake_fail_every)
    ctx.ledger = Ledger(out / "attempts.jsonl", price); ctx.calls = DurableLog(out / "calls_partial.jsonl")
    (out / "plan.json").write_text(json.dumps({"model_set": ms, "model": MODELS[ms]["model"], "salt": a.salt, "ceiling": a.ceiling,
                                               "call_allowance": a.call_allowance, "concurrency": a.concurrency, "effort": EFFORT,
                                               "max_tokens": MAX_TOKENS, "provider_routing": transport["provider"], "problems": len(pids)}))
    t_start = time.time(); stop_loop = threading.Event()

    def loop() -> None:
        while not stop_loop.wait(60):
            final = [c for c in list(ctx.calls) if not c.get("is_retry_source")]
            print(f"[{time.strftime('%H:%M:%S')}] {len(final)} calls done, {sum(c['call_failed'] for c in final)} failed after retry, "
                  f"spent {ctx.ledger.spent:.4f}, {round((time.time() - t_start) / 60, 1)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A50 screen {ms}: {len(pids)} problems, {a.concurrency} calls in flight, mode {a.mode}, ceiling {a.ceiling}", flush=True)
    res = run(ctx, pids, a.ceiling, a.call_allowance, out, a.concurrency)
    stop_loop.set()
    per = {}
    for pid in pids:
        rs = sorted(res[pid], key=lambda r: r["k"])
        per[pid] = {"source": problems[pid], "class": classify(rs), "attempts": sum(r["made"] for r in rs),
                    "solved": sum(r["solved"] for r in rs), "failed": sum(r["failed"] for r in rs), "results": rs}
    att = list(ctx.ledger.log); final = [c for c in ctx.calls if not c.get("is_retry_source")]
    counts = {src: dict(collections.Counter(v["class"] for v in per.values() if v["source"] == src)) for src in SOURCES}
    summ = {"model_set": ms, "model": MODELS[ms]["model"], "mode": a.mode, "salt": a.salt, "problems": len(pids), "why_stopped": ctx.stop,
            "classes": counts, "classes_all": dict(collections.Counter(v["class"] for v in per.values())),
            "calls_final": len(final), "failed_after_retry": sum(c["call_failed"] for c in final), "attempts": len(att),
            "attempts_failed": sum(not x["ok"] for x in att), "api_attempts_over_1": sum((x.get("api_attempts") or 1) > 1 for x in att),
            "spend_reported_usd": round(sum(x["cost"] for x in att if isinstance(x.get("cost"), (int, float))), 6),
            "spend_estimated_usd_unpriced": round(sum(x.get("cost_estimated") or 0 for x in att), 6),
            "cost_per_call_usd": round(sum((x.get("cost") or x.get("cost_estimated") or 0) for x in att) / max(1, len(final)), 6),
            "providers": dict(collections.Counter(str(x.get("provider")) for x in att)),
            "service_tiers": dict(collections.Counter(str(x.get("service_tier")) for x in att)),
            "elapsed_minutes": round((time.time() - t_start) / 60, 2)}
    (out / "results.json").write_text(json.dumps(per, indent=0))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1), flush=True)
    ctx.calls.close(); ctx.ledger.close()


if __name__ == "__main__":
    main()
