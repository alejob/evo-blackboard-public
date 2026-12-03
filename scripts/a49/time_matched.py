"""A49: the board against the continuing conversation at the board's finish time, on new tasks (registration:
docs/exploratory_a49_time_matched_2026-10-29.md).

In A48 (post hoc), when the board finished, its answer was better than the latest answer the continuing conversation had
reached by then, on the evolution (HILL) cells. A49 tests that claim, fixed in advance, on tasks chosen by solve rate
only, with every HILL cell of either model excluded.

On each pool (a task and a pool index), launched at one instant t0, both arms solving the raw ARC task from scratch, with
A48's model, effort, output limit, tier, provider, prompts and request fields:
  B   the board (the curves' half_all_prc at 10 agents): 5 proposers (solo calls in the proposer format), then 5
      deliberators, launched the moment all 5 proposers have returned (retries included), with the curves' deliberator
      prompt, schema, visibility rule and vote. T_B = the latest end among the deliberators' attempts - t0.
  C   one agent in one continuing conversation, A48's: round 1 a solo call in the proposer format; each later round carries
      every earlier round back (reasoning included) followed by A48's CONTINUE message. After each answered round: if
      the board has finished and that round ended after T_B, C stops; otherwise it starts another round. At most 16
      rounds; a round that fails after its one retry ends the conversation (A46, A48).
  No voting arm, no extra solvers.
Primary (per model): D = board accuracy minus the accuracy of C's latest round that ended at or before T_B; a pool where no
round of C had ended by T_B counts as no answer, scored wrong.
Seeds: stable_seed(<salt>, role, model set, task, pool, slot or round); salt "a49" for the registered run, "a49smoke" for
the smoke test (A48 used "a48" and "a48smoke", so no request repeats A48's). one_call's retry adds 50,021.
Stop rules, checked before each pool is launched (pools in flight finish):
  ceiling   measured spend + pools in flight x --pool-allowance >= --ceiling
  failures  more than 5% of finished calls failed after their retry (once at least 50 calls have finished)
  stop file <out>/STOP exists (the watcher writes it)

  --mode fake runs everything offline with A48's timed fake transport. Logs: attempts.jsonl (one timed record per
  attempt), launches.jsonl (one per pool), calls_partial.jsonl (one_call's records, with each answer's grid and
  correctness), turns_partial.jsonl (C's rounds), rows_partial.jsonl; at the end rows.jsonl and summary.json.
  --task-list <path> writes the registered task lists and pool order."""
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
from evo_blackboard.experiments.group_structure import (deliberator_schema, final_answer, proposer_schema,
                                                        render_deliberator_prompt, render_proposer_prompt, select_visible)
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a47.timed_replay import Ledger, make_client
from scripts.a48.end_to_end import (CONTINUE, EFFORT, MAX_TOKENS, MODELS, STRUCTURE, TimedCall, failed_rec, fake_sender,
                                    live_sender, price_for, transport_for)
from scripts.group_structure_evolution import one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
N_PROPOSERS, N_DELIBERATORS = 5, 5
MAX_ROUNDS = 16
POOLS_MAX = 8
POOL_CONCURRENCY = 14
FAIL_LIMIT, FAIL_MIN_CALLS = 0.05, 50
BAND = (0.05, 0.50)          # closed: A38's middle band (scripts/a38/curve_intervals.py, `middle`)
HAIKU_ARC2_MIN, HAIKU_TOTAL = 10, 16
SAMPLE_CAP = 24
# Each model's 10-agent reward-curve run (A10 for Luna, A30 for Haiku): rows with each pool's count of right proposals.
CURVES = {"luna": {"arc1": (["docs/a10_data/curve_rows/curve_arc1_rows.jsonl", "docs/a10_data/curve_rows/curve_arc1_mid_rows.jsonl"], "k10"),
                   "arc2": (["docs/a10_data/curve_rows/curve_arc2_rows.jsonl"], "k10")},
          "haiku": {"arc1": (["docs/a30_data/curve10_arc1/rows.jsonl", "docs/a30_data/curve10_arc1_mid/rows.jsonl"], "k_all"),
                    "arc2": (["docs/a30_data/curve10_arc2/rows.jsonl"], "k_all")}}
# Every HILL cell of either model (the cells chosen where the board pays most).
HILL_CELLS = ("scripts/a10/split_hill12.json", "scripts/a30/split_arc2_hill7.json", "scripts/a30/split_hill12.json")
DATA_ROOT = {"arc1": None, "arc2": "data/arc_agi_2"}


# ------------------------------------------------------------------------------------------------ tasks and pools

def middle_band(ms: str, src: str) -> dict[str, float]:
    """A38's middle band on that model's 10-agent curve run: tasks whose mean in-run single-agent rate over the curve's
    pools (right proposals / 10) is between .05 and .50, inclusive. Returns {task: rate}."""
    paths, key = CURVES[ms][src]
    per = collections.defaultdict(list)
    for p in paths:
        for line in (ROOT / p).read_text().splitlines():
            if line.strip():
                r = json.loads(line); per[r["problem_id"]].append(r[key] / 10)
    rates = {t: sum(xs) / len(xs) for t, xs in per.items()}
    return {t: x for t, x in sorted(rates.items()) if BAND[0] <= x <= BAND[1]}


def hill_tasks() -> set[str]:
    return set().union(*(set(json.loads((ROOT / f).read_text())["evolution_pool"]) for f in HILL_CELLS))


def eligible(ms: str) -> dict:
    """The registered task set: the middle band of the model's own benchmark (Luna ARC-AGI-1, Haiku ARC-AGI-2) minus every
    HILL cell; more than 24 eligible: a seeded sample of 24; Haiku with fewer than 10 on ARC-AGI-2: its eligible ARC-AGI-1
    middle-band tasks are added, a seeded sample if needed, up to 16 in all."""
    hill = hill_tasks()
    home = "arc1" if ms == "luna" else "arc2"
    band = middle_band(ms, home)
    el = {t: band[t] for t in band if t not in hill}
    chosen = {t: {"source": home, "solo": round(el[t], 4)} for t in el}
    if len(chosen) > SAMPLE_CAP:
        keep = random.Random(stable_seed("a49sample", ms, home)).sample(sorted(chosen), SAMPLE_CAP)
        chosen = {t: chosen[t] for t in sorted(keep)}
    added = {}
    if ms == "haiku" and len(chosen) < HAIKU_ARC2_MIN:
        b1 = middle_band(ms, "arc1"); e1 = sorted(t for t in b1 if t not in hill)
        need = HAIKU_TOTAL - len(chosen)
        pick = e1 if len(e1) <= need else sorted(random.Random(stable_seed("a49sample", ms, "arc1")).sample(e1, need))
        added = {"eligible_arc1": e1, "sampled_arc1": pick}
        chosen.update({t: {"source": "arc1", "solo": round(b1[t], 4)} for t in pick})
    return {"band_home": {t: round(x, 4) for t, x in band.items()}, "eligible_home": sorted(el), "chosen": chosen, **added}


def pool_list(ms: str, ids: list[str]) -> list[dict]:
    """Every (task, pool) up to POOLS_MAX per task, in a fixed shuffled order; a run with P pools per task takes the pools
    with index < P, in this order (nested)."""
    picks = [{"problem_id": p, "pool": k} for p in sorted(ids) for k in range(POOLS_MAX)]
    random.Random(stable_seed("a49order", ms)).shuffle(picks)
    return [{**p, "order": i} for i, p in enumerate(picks)]


def select(order: list[dict], per_task: int, smoke: int | None) -> list[dict]:
    return order[:smoke] if smoke else [p for p in order if p["pool"] < per_task]


def load_tasks(chosen: dict) -> dict:
    out = {}
    for src in ("arc1", "arc2"):
        ids = [t for t, v in chosen.items() if v["source"] == src]
        if ids:
            root = DATA_ROOT[src]
            by = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=(ROOT / root) if root else None)}
            missing = [i for i in ids if i not in by]
            if missing:
                raise SystemExit(f"{len(missing)} {src} task ids not in the loaded set: {missing[:3]}")
            out.update({i: by[i] for i in ids})
    return out


def registered(ms: str) -> dict:
    return json.loads((ROOT / "docs/a49_data/tasks.json").read_text())[ms]


# ------------------------------------------------------------------------------------------------ the board's clock

class BoardClock:
    """What C can know of B while both run: whether all 5 deliberators have returned and, once they have, T_B as a
    monotonic instant (the latest end among the deliberators' attempts)."""
    def __init__(self) -> None:
        self.lock = threading.Lock(); self.calls: list[TimedCall] = []; self.returned = 0; self.end_mono: float | None = None

    def returned_one(self) -> None:
        with self.lock:
            self.returned += 1
            if self.returned == N_DELIBERATORS:
                ends = [r["end_mono"] for m in self.calls for r in m.records]
                self.end_mono = max(ends) if ends else time.monotonic()

    def finished(self) -> float | None:
        with self.lock:
            return self.end_mono


def converse(new_model, task, effort: str, seed_of, meta: dict, calls: list, turns_log: list, clock: BoardClock,
             cont: str = CONTINUE, max_rounds: int = MAX_ROUNDS) -> dict:
    """C's rounds (A48's conversation). After each answered round: stop if the board has finished and the round ended
    after T_B; otherwise go on, up to max_rounds; a round that fails after its retry ends the conversation."""
    prompt = render_proposer_prompt(task); schema = proposer_schema(task)
    messages = [{"role": "user", "content": prompt}]
    turns, why = [], None
    for t in range(1, max_rounds + 1):
        m = new_model(list(messages))
        rec = one_call(m, task, prompt, schema, effort, seed_of(t), {**meta, "phase": "conversation", "turn": t}, calls)
        if rec["call_failed"]:
            why = "failed"; break
        end = max(r["end_mono"] for r in m.records if r["ok"])
        tb = clock.finished()
        turn = {**meta, "problem_id": task.problem_id, "turn": t, "grid": rec["grid"], "correct": rec["grid"] == task.test_output,
                "prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"], "end_mono": end,
                "board_finished_at_check": tb is not None, "reasoning_returned": bool(m.reasoning_details),
                "reasoning_tokens": (m.usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "cached_tokens": (m.usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "usage_cost": m.usage.get("cost")}
        with LOCK:
            turns_log.append(turn)
        turns.append(turn)
        if tb is not None and end > tb:
            why = "past_board"; break
        if t == max_rounds:
            why = "cap"; break
        asst = {"role": "assistant", "content": m.text}
        if m.reasoning_details:
            asst["reasoning_details"] = m.reasoning_details
        messages += [asst, {"role": "user", "content": cont}]
    return {"turns": turns, "stopped": why}


# ------------------------------------------------------------------------------------------------ one pool

def matched(turns: list[dict], tb_mono: float | None) -> dict | None:
    """C's latest answered round that ended at or before T_B (None if none had)."""
    if tb_mono is None:
        return None
    done = [t for t in turns if t["end_mono"] <= tb_mono]
    return done[-1] if done else None


def run_pool(ctx, pick: dict) -> dict:
    """Both arms on one pool, launched at one instant. Returns the pool's row."""
    pid, pool = pick["problem_id"], pick["pool"]; task = ctx.tasks[pid]; truth = task.test_output; salt = ctx.salt
    base = {"model_set": ctx.ms, "problem_id": pid, "pool": pool}
    calls, turns, made = [], [], []
    props: dict[int, dict] = {}; dels: dict[int, dict] = {}; conv: dict[str, dict] = {}
    clock = BoardClock(); lock = threading.Lock(); back = [0]; stamp: dict[str, float] = {}
    ready, go, proposers_back = threading.Barrier(N_PROPOSERS + 2), threading.Event(), threading.Event()

    def new(arm: str, extra: dict, messages):
        m = TimedCall(ctx.send, ctx.ledger, {**base, "arm": arm, **extra}, messages)
        with lock:
            made.append(m)
        return m

    def proposer(j: int) -> None:
        ready.wait(); go.wait()
        try:
            rec = one_call(new("solver", {"slot": j}, None), task, render_proposer_prompt(task), proposer_schema(task), ctx.effort,
                           stable_seed(salt, "cal", ctx.ms, pid, pool, j), {"phase": "solve", "pool": pool, "slot": j}, calls)
        except Exception as exc:  # noqa: BLE001 - never hang a pool
            rec = failed_rec(exc)
        props[j] = rec
        with lock:
            back[0] += 1
            if back[0] == N_PROPOSERS:
                stamp["proposers_back_mono"] = time.monotonic(); proposers_back.set()

    def deliberator(k: int) -> None:
        proposers_back.wait()
        try:
            posted = [{"slot": i, **{f: props[i].get(f) for f in ("grid", "rationale", "confidence")}} for i in range(N_PROPOSERS)]
            visible = select_visible(posted, STRUCTURE, random.Random(stable_seed(salt, "vis", ctx.ms, pid, pool, k)))
            m = new("deliberator", {"slot": k}, None)
            with clock.lock:
                clock.calls.append(m)
            rec = one_call(m, task, render_deliberator_prompt(task, visible, STRUCTURE), deliberator_schema(task, STRUCTURE), ctx.effort,
                           stable_seed(salt, "del", ctx.ms, pid, pool, k), {"phase": "half_all_prc", "pool": pool, "slot": k}, calls)
        except Exception as exc:  # noqa: BLE001
            rec = failed_rec(exc)
        dels[k] = rec; clock.returned_one()

    def conversation() -> None:
        ready.wait(); go.wait()
        try:
            conv["C"] = converse(lambda msgs: new("conversation", {}, msgs), task, ctx.effort,
                                 lambda t: stable_seed(salt, "seq", ctx.ms, pid, pool, t), {"pool": pool}, calls, turns, clock)
        except Exception as exc:  # noqa: BLE001
            conv["C"] = {"turns": [], "stopped": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}

    threads = ([threading.Thread(target=proposer, args=(j,), name=f"S{j}", daemon=True) for j in range(N_PROPOSERS)]
               + [threading.Thread(target=conversation, name="C", daemon=True)]
               + [threading.Thread(target=deliberator, args=(k,), name=f"D{k}", daemon=True) for k in range(N_DELIBERATORS)])
    for t in threads:
        t.start()
    ready.wait()
    t0, t0_wall = time.monotonic(), time.time()
    go.set()
    for t in threads:
        t.join()
    with LOCK:
        for c in calls:
            ctx.calls.append(c)
        for t in turns:
            ctx.turns.append(t)
    ctx.launches.append({**base, "order": pick["order"], "t0_mono": t0, "t0_wall": t0_wall,
                         "proposers_back_mono": stamp.get("proposers_back_mono"), "board_end_mono": clock.finished()})
    attempts = [r for m in made for r in m.records]
    by = lambda arm: [a for a in attempts if a["arm"] == arm]  # noqa: E731
    sol, dl, cv = by("solver"), by("deliberator"), by("conversation")
    tb_mono = max(a["end_mono"] for a in dl) if dl else None
    c = conv["C"]; answered = c["turns"]
    m_turn = matched(answered, tb_mono)
    p_out = [0 if props[j].get("call_failed") else props[j].get("completion_tokens") or 0 for j in range(N_PROPOSERS)]
    d_out = [0 if dels[k].get("call_failed") else dels[k].get("completion_tokens") or 0 for k in range(N_DELIBERATORS)]
    first_p = [a["dispatch_mono"] for a in sol if a["attempt"] == 0]; first_d = [a["dispatch_mono"] for a in dl if a["attempt"] == 0]
    p_end = max(a["end_mono"] for a in sol) if sol else None
    c_first = min((a["dispatch_mono"] for a in cv if a.get("turn") == 1 and a["attempt"] == 0), default=None)
    cost = lambda xs: sum((a.get("cost") or a.get("cost_estimated") or 0) for a in xs)  # noqa: E731
    p_grids = [props[j].get("grid") for j in range(N_PROPOSERS)]; d_grids = [dels[k].get("grid") for k in range(N_DELIBERATORS)]
    last_end = max((t["end_mono"] for t in answered), default=None)
    row = {**base, "order": pick["order"], "source": ctx.source[pid], "t0_wall": t0_wall,
           "T_B": None if tb_mono is None else tb_mono - t0, "T_P": None if p_end is None else p_end - t0,
           "T_C_stop": (last_end if last_end is not None else max((a["end_mono"] for a in cv), default=t0)) - t0,
           "b_correct": final_answer(STRUCTURE, p_grids, d_grids)[0] == truth,
           "c_tb_answered": m_turn is not None, "c_tb_round": m_turn["turn"] if m_turn else 0,
           "c_tb_correct": bool(m_turn and m_turn["correct"]),
           "c_final_correct": bool(answered) and answered[-1]["correct"], "c_rounds": len(answered), "c_stopped": c["stopped"],
           "c_round_end": [round(t["end_mono"] - t0, 4) for t in answered], "c_round_correct": [t["correct"] for t in answered],
           "c_round_completion": [t["completion_tokens"] for t in answered], "c_round_prompt": [t["prompt_tokens"] for t in answered],
           "c_reasoning_returned": [t["reasoning_returned"] for t in answered],
           "proposers_correct": [g == truth for g in p_grids], "deliberators_correct": [g == truth for g in d_grids],
           "proposer_completion": p_out, "deliberator_completion": d_out, "work_B": sum(p_out) + sum(d_out),
           "work_C_by_TB": sum(t["completion_tokens"] for t in answered if tb_mono is not None and t["end_mono"] <= tb_mono),
           "work_C_total": sum(t["completion_tokens"] for t in answered),
           "proposer_dispatch_skew": max(first_p) - min(first_p) if first_p else None,
           "c_offset": None if c_first is None else c_first - t0,
           "d_start_after_proposers": [min(first_d) - p_end, max(first_d) - p_end] if first_d and p_end is not None else None,
           "cost": {"proposers": cost(sol), "deliberators": cost(dl), "conversation": cost(cv), "pool": cost(attempts)},
           "retried": {arm: sum(a["attempt"] > 0 for a in by(arm)) for arm in ("solver", "deliberator", "conversation")},
           "failed_after_retry": {"solver": sum(bool(props[j].get("call_failed")) for j in range(N_PROPOSERS)),
                                  "deliberator": sum(bool(dels[k].get("call_failed")) for k in range(N_DELIBERATORS)),
                                  "conversation": int(c["stopped"] == "failed")},
           "providers": sorted({str(a.get("provider")) for a in attempts}), "conversation_error": c.get("error")}
    return row


# ------------------------------------------------------------------------------------------------ the run

class Ctx:
    pass


def summarize(ctx, rows: list[dict], skipped: list[int], why_stopped: str | None, t_start: float) -> dict:
    att = list(ctx.ledger.log)
    final = [c for c in ctx.calls if not c.get("is_retry_source")]
    n = max(1, len(rows))
    by_arm = {arm: [a for a in att if a["arm"] == arm] for arm in ("solver", "deliberator", "conversation")}
    return {"model_set": ctx.ms, "model": MODELS[ctx.ms]["model"], "effort": ctx.effort, "max_tokens": MAX_TOKENS, "salt": ctx.salt,
            "mode": ctx.mode, "provider_routing": ctx.transport["provider"], "price_per_million": list(ctx.price),
            "tasks": len({r["problem_id"] for r in rows}), "pools_planned": len(ctx.picks), "pools_run": len(rows), "pools_skipped": len(skipped),
            "why_stopped": why_stopped, "pool_concurrency": ctx.concurrency, "calls_final": len(final),
            "failed_after_retry": sum(c["call_failed"] for c in final), "attempts": len(att), "attempts_failed": sum(not a["ok"] for a in att),
            "api_attempts_over_1": sum((a.get("api_attempts") or 1) > 1 for a in att),
            "spend_reported_usd": round(sum(a["cost"] for a in att if isinstance(a.get("cost"), (int, float))), 6),
            "spend_estimated_usd_unpriced": round(sum(a.get("cost_estimated") or 0 for a in att), 6),
            "spend_by_arm_usd": {k: round(sum((a.get("cost") or a.get("cost_estimated") or 0) for a in v), 6) for k, v in by_arm.items()},
            "providers": {k: dict(collections.Counter(str(a.get("provider")) for a in v)) for k, v in by_arm.items()},
            "service_tiers": {k: dict(collections.Counter(str(a.get("service_tier")) for a in v)) for k, v in by_arm.items()},
            "accuracy": {k: round(sum(bool(r[k]) for r in rows) / n, 4) for k in ("b_correct", "c_tb_correct", "c_final_correct")},
            "D_point": round(sum(int(r["b_correct"]) - int(r["c_tb_correct"]) for r in rows) / n, 4) if rows else None,
            "pools_without_round_by_T_B": sum(not r["c_tb_answered"] for r in rows),
            "T_B_mean_s": round(sum(r["T_B"] or 0 for r in rows) / n, 2), "T_C_stop_mean_s": round(sum(r["T_C_stop"] for r in rows) / n, 2),
            "c_rounds_mean": round(sum(r["c_rounds"] for r in rows) / n, 2), "c_stopped": dict(collections.Counter(r["c_stopped"] for r in rows)),
            "proposer_dispatch_skew_max_s": max((r["proposer_dispatch_skew"] for r in rows if r["proposer_dispatch_skew"] is not None), default=None),
            "c_offset_max_s": max((r["c_offset"] for r in rows if r["c_offset"] is not None), default=None),
            "deliberator_start_after_proposers_max_s": max((r["d_start_after_proposers"][1] for r in rows if r["d_start_after_proposers"]), default=None),
            "elapsed_minutes": round((time.time() - t_start) / 60, 2)}


def write_task_list(path: pathlib.Path) -> dict:
    res = {}
    for ms in MODELS:
        e = eligible(ms)
        res[ms] = {**e, "pool_order": pool_list(ms, list(e["chosen"]))}
    path.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--task-list"]:
        res = write_task_list(ROOT / argv[1])
        print({ms: (len(v["band_home"]), len(v["eligible_home"]), len(v["chosen"]), collections.Counter(x["source"] for x in v["chosen"].values()))
               for ms, v in res.items()}); return
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(MODELS), required=True)
    ap.add_argument("--pools-per-task", type=int, default=3)
    ap.add_argument("--smoke", type=int, default=None, help="run only the first N pools of the registered order")
    ap.add_argument("--salt", default="a49", help='seed salt: "a49" for the registered run, "a49smoke" for the smoke test')
    ap.add_argument("--concurrency", type=int, default=POOL_CONCURRENCY, help="pools in flight")
    ap.add_argument("--ceiling", type=float, default=None)
    ap.add_argument("--pool-allowance", type=float, default=0.0)
    ap.add_argument("--fake-scale", type=float, default=2e-6)
    ap.add_argument("--fake-fail-every", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ms = a.model_set
    if not 1 <= a.pools_per_task <= POOLS_MAX:
        raise SystemExit(f"--pools-per-task must be 1 to {POOLS_MAX}")
    if a.mode == "live" and a.ceiling is None:
        raise SystemExit("a live run needs --ceiling")
    out = prepare_out(ROOT, a.out)
    reg = registered(ms)
    ctx = Ctx(); ctx.ms, ctx.mode, ctx.salt, ctx.effort = ms, a.mode, a.salt, EFFORT
    ctx.tasks = load_tasks(reg["chosen"]); ctx.source = {t: v["source"] for t, v in reg["chosen"].items()}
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
    (out / "plan.json").write_text(json.dumps({"model_set": ms, "model": MODELS[ms]["model"], "pools_per_task": a.pools_per_task,
                                               "smoke": a.smoke, "salt": a.salt, "ceiling": a.ceiling, "pool_allowance": a.pool_allowance,
                                               "concurrency": a.concurrency, "effort": EFFORT, "max_tokens": MAX_TOKENS, "max_rounds": MAX_ROUNDS,
                                               "provider_routing": ctx.transport["provider"], "continue": CONTINUE,
                                               "pools": [[p["order"], p["problem_id"], p["pool"]] for p in ctx.picks]}, indent=0))
    t_start = time.time(); stop_loop = threading.Event()

    def loop() -> None:
        while not stop_loop.wait(60):
            with ctx.lock:
                fl = state["in_flight"]
            final = [c for c in list(ctx.calls) if not c.get("is_retry_source")]
            print(f"[{time.strftime('%H:%M:%S')}] {len(rows_log)} of {len(ctx.picks)} pools done, {fl} in flight, "
                  f"{ctx.ledger.attempts} attempts, {sum(c['call_failed'] for c in final)} failed after retry, "
                  f"spent {ctx.ledger.spent:.4f}, {round((time.time() - t_start) / 60, 1)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A49 {ms}: {len(ctx.picks)} pools, {a.concurrency} in flight, mode {a.mode}, salt {a.salt}, "
          f"ceiling {a.ceiling}, allowance {a.pool_allowance}", flush=True)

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
