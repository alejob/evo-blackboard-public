"""A48: the evolved board, timed end to end from the raw task (registration:
docs/exploratory_a48_end_to_end_timed_2026-10-29.md).

A47 timed a judging stage with the proposals already posted. The board that evolves (A11, A13, A15; the curves'
`half_all_prc` arm at 10 agents) is two-stage: its deliberators must wait for its proposers. A48 times the whole thing
from the raw ARC task, against flat voting and against one agent reasoning in one continuing conversation.

On each pool (a task and a pool index), launched at one instant t0, every arm solving the raw task from scratch:
  solvers  10 independent solo calls in the proposer format (grid, reasons, confidence), exactly the reward curves' pool
           calls (scripts/a12/curve_n.py at --agents 10: render_proposer_prompt, proposer_schema)
  V        voting among the 10: plurality, ties to the earliest (A10's rule, plurality_vote)
  B        the board, 5 + 5 with reasons and confidence, deliberators decide (the curves' half_all_prc): the proposers are
           solvers 0 to 4; the 5 deliberator calls go out the moment those 5 have returned (retries included), without
           waiting for solvers 5 to 9, with the curves' deliberator prompt, schema, visibility rule and vote
  C        one agent in one continuing conversation: round 1 is a fresh solo call in the proposer format; each later round
           carries every earlier round back (reasoning included, as the provider returns it, A46's way), followed by
           CONTINUE below (A46's "reconsider" message with the reference to posted answers removed). It stops when its
           cumulative output tokens reach B's output tokens on that pool (5 proposers + 5 deliberators, answered calls),
           at 8 rounds, or at a round that fails after its one retry. Its answer is its last counted round.
  S        C's round 1 alone (a single solo call)
Timing (time.monotonic(), every attempt stamped at dispatch and at its end):
  T_V = latest end among the 10 solvers' attempts - t0
  T_B = latest end among the 5 deliberators' attempts - t0
  T_C = end of C's last counted round - t0;   T_S = end of C's round 1 - t0
B's output total is known only when its last call returns. While B is still running, C goes on to its next round
whenever its own total is below what B has written so far (a lower bound on B's total); when it has reached that
lower bound with B unfinished it also goes on, and the stop rule is applied afterwards with B's final total: a round
launched after the first round that reached the target is discarded (its cost is in the ledger; it is not in C's
answer, tokens or time).

Seeds: stable_seed(<salt>, role, model set, task, pool, slot or round); salt "a48" for the registered run, "a48smoke"
for the smoke test. one_call's retry adds 50,021 to the seed, as always. Luna's requests carry the seed; Haiku's carry
none (its request fields remove it).
Transport: synchronous through OpenRouter, never batch. Luna on OpenAI's standard tier (A47's routing); Haiku pinned to
Anthropic, no fallbacks, temperature 1.0, no top_p or seed (A29, A30, A46). Medium effort, 32,768 output tokens, as in
the curves. One retry per failed call (one_call); the HTTP client's own transport retry is unchanged and counted.
Spend: OpenRouter's reported cost per attempt, in this run's own ledger (attempts.jsonl).
Stop rules, checked before each pool is launched (pools in flight finish):
  ceiling   measured spend + pools in flight x --pool-allowance >= --ceiling
  failures  more than 10% of finished calls failed after their retry (once at least 50 calls have finished)
  stop file <out>/STOP exists (the watcher writes it)

  --mode fake runs everything offline with a timed fake transport. Logs: attempts.jsonl (one timed record per attempt),
  launches.jsonl (one per pool: t0 and the proposers' return), calls_partial.jsonl (one_call's records),
  turns_partial.jsonl (C's rounds), rows_partial.jsonl; at the end rows.jsonl and summary.json."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments.group_structure import (deliberator_schema, final_answer, proposer_schema,
                                                        render_deliberator_prompt, render_proposer_prompt, select_visible)
from scripts.a12.curve_n import arms_for
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a46.one_context import CONTINUE as A46_CONTINUE
from scripts.a46.one_context import TRANSPORT
from scripts.a47.timed_replay import HAIKU_PRICE, LUNA_TIERS, Ledger, make_client
from scripts.group_structure_evolution import one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
N_SOLVERS, N_PROPOSERS, N_DELIBERATORS = 10, 5, 5
STRUCTURE = arms_for(N_SOLVERS)["half_all_prc"]          # 5 propose, 5 deliberate, read all, reasons and confidence
EFFORT = "medium"
MAX_TOKENS = 32768
MAX_TURNS = 8
POOLS_MAX = 10
POOL_CONCURRENCY = 8
FAIL_LIMIT, FAIL_MIN_CALLS = 0.10, 50
# A46's "reconsider" message, adapted from judging to solving: there are no posted answers in a solo solve, so
# "another posted answer, or an answer no one posted," becomes "another answer". Nothing else changes.
CONTINUE = A46_CONTINUE.replace("another posted answer, or an answer no one posted,", "another answer")
MODELS = {
    "luna": {"model": "openai/gpt-6-luna", "split": "scripts/a10/split_hill12.json", "data_root": None,
             "cell": "HILL-12, ARC-AGI-1 (A10, A11)"},
    "haiku": {"model": "anthropic/claude-haiku-5.5", "split": "scripts/a30/split_arc2_hill7.json", "data_root": "data/arc_agi_2",
              "cell": "HILL-7, ARC-AGI-2 (A30)"},
}


# ------------------------------------------------------------------------------------------------ pools

def pool_list(ms: str, ids: list[str]) -> list[dict]:
    """Every (task, pool) up to POOLS_MAX per task, in a fixed shuffled order (the order of processing). A run with P
    pools per task takes the pools with index < P, in this order, so smaller samples are nested in larger ones."""
    picks = [{"problem_id": p, "pool": k} for p in sorted(ids) for k in range(POOLS_MAX)]
    random.Random(stable_seed("a48order", ms)).shuffle(picks)
    return [{**p, "order": i} for i, p in enumerate(picks)]


def select(order: list[dict], per_task: int, smoke: int | None) -> list[dict]:
    if smoke:
        return order[:smoke]
    return [p for p in order if p["pool"] < per_task]


def task_ids(ms: str) -> list[str]:
    return json.loads((ROOT / MODELS[ms]["split"]).read_text())["evolution_pool"]


def load_tasks(ms: str) -> dict:
    root = MODELS[ms]["data_root"]
    by = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=(ROOT / root) if root else None)}
    ids = task_ids(ms)
    missing = [i for i in ids if i not in by]
    if missing:
        raise SystemExit(f"{len(missing)} task ids not in the loaded set: {missing[:3]}")
    return {i: by[i] for i in ids}


# ------------------------------------------------------------------------------------------------ transport

def transport_for(ms: str) -> dict:
    t = dict(TRANSPORT[ms])
    if ms == "luna":
        t["provider"] = LUNA_TIERS["standard"]["provider"]
    return t


def price_for(ms: str) -> tuple[float, float]:
    return LUNA_TIERS["standard"]["price"] if ms == "luna" else HAIKU_PRICE


def live_sender(client, model_tag: str, transport: dict):
    """send(task, messages, seed, schema, effort) -> (text, body, api_attempts), A47's sender at the curves' 32,768
    output tokens. On a failure the exception carries the body, if one came back."""
    def send(task, messages, seed, schema, effort):
        local = type(client).local
        local.body = None; local.api_attempts = None
        try:
            text = client.complete_response(
                messages[0]["content"], model_tag=model_tag, temperature=transport["temperature"], top_p=transport["top_p"],
                seed=seed, num_predict=MAX_TOKENS, response_format=schema, reasoning_effort=effort,
                provider_routing=transport["provider"], extra_body={**transport["extra"], "messages": messages}).text
        except Exception as exc:  # noqa: BLE001
            exc.a47_body = local.body; exc.a47_api_attempts = local.api_attempts
            raise
        return text, local.body, local.api_attempts
    return send


def fake_sender(price: tuple[float, float], scale: float = 2e-6, fail_every: int = 0):
    """Offline transport with real (short) timing: duration = 0.01 s + scale x (input / 20 + output) tokens. A solo call
    writes 3,000 to 12,000 tokens, a deliberator 2,000 to 8,000, a later conversation round 800 to 2,200. Right with a
    task- and seed-dependent chance. `fail_every` > 0 makes every n-th call fail (an empty answer that reports usage)."""
    count = [0]; lock = threading.Lock()

    def send(task, messages, seed, schema, effort):
        with lock:
            count[0] += 1; n = count[0]
        turn = 1 + sum(m["role"] == "assistant" for m in messages)
        board = "## Proposal " in messages[0]["content"]
        rng = random.Random(seed)
        pt = sum(len(json.dumps(m)) // 4 for m in messages)
        ct = rng.randint(800, 2200) if turn > 1 else rng.randint(2000, 8000) if board else rng.randint(3000, 12000)
        time.sleep(0.01 + scale * (pt / 20 + ct))
        usage = {"prompt_tokens": pt, "completion_tokens": ct, "cost": (pt * price[0] + ct * price[1]) / 1e6,
                 "completion_tokens_details": {"reasoning_tokens": ct - 50}, "prompt_tokens_details": {"cached_tokens": 0}}
        body = {"id": f"gen-fake-{n}", "provider": "Fake", "model": "fake", "usage": usage,
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant"}}]}
        if fail_every and n % fail_every == 0:
            exc = RuntimeError("API completion returned empty message content (finish_reason='error')")
            exc.a47_body = body; exc.a47_api_attempts = 1
            raise exc
        p = 0.2 + (hashlib.sha256(task.problem_id.encode()).digest()[0] / 255) * 0.4 + 0.1 * board + 0.03 * turn
        grid = [list(r) for r in task.test_output]
        if rng.random() >= p:
            grid[0][0] = (grid[0][0] + 1 + seed % 3) % 10
        text = json.dumps({"output": grid, "rationale": f"fake {turn}", "confidence": "medium"})
        body["choices"][0]["message"] = {"role": "assistant", "content": text,
                                         "reasoning_details": [{"type": "reasoning.fake", "turn": turn}]}
        return text, body, 1
    return send


# ------------------------------------------------------------------------------------------------ the timed call

class TimedCall:
    """One solver, deliberator or conversation round, in one_call's model interface (and A46's turn attributes: text,
    reasoning_details, usage). A47's TimedCall without its seed salt (A48's seeds are salted where they are made). Each
    attempt is timed and written to the ledger."""
    def __init__(self, send, ledger: Ledger, meta: dict, messages: list[dict] | None) -> None:
        self.send, self.ledger, self.meta, self.messages = send, ledger, meta, messages
        self.text = None; self.reasoning_details = None; self.usage = {}; self.records: list[dict] = []

    def complete(self, task, prompt, seed, schema, effort):
        messages = self.messages if self.messages is not None else [{"role": "user", "content": prompt}]
        turn = 1 + sum(m["role"] == "assistant" for m in messages)
        rec = {**self.meta, **({"turn": turn} if self.meta["arm"] == "conversation" else {}), "attempt": len(self.records),
               "seed_sent": seed, "messages": len(messages)}
        body, api_attempts, err, text = None, None, None, None
        rec["dispatch_mono"], rec["dispatch_wall"] = time.monotonic(), time.time()
        try:
            text, body, api_attempts = self.send(task, messages, seed, schema, effort)
        except Exception as exc:  # noqa: BLE001 - recorded, then raised to one_call, which retries once
            err = exc; body = getattr(exc, "a47_body", None); api_attempts = getattr(exc, "a47_api_attempts", None)
        rec["end_mono"], rec["end_wall"] = time.monotonic(), time.time()
        rec["duration"] = rec["end_mono"] - rec["dispatch_mono"]
        usage = (body or {}).get("usage") or {}
        choice = ((body or {}).get("choices") or [{}])[0] if isinstance((body or {}).get("choices"), list) else {}
        msg = choice.get("message") or {}
        rd = msg.get("reasoning_details") if isinstance(msg, dict) else None
        rec.update(ok=err is None, error=None if err is None else f"{type(err).__name__}: {err}"[:240],
                   prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                   reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   cache_write_tokens=(usage.get("prompt_tokens_details") or {}).get("cache_write_tokens"),
                   cost=usage.get("cost"), provider=(body or {}).get("provider"), service_tier=(body or {}).get("service_tier"),
                   served_model=(body or {}).get("model"), generation_id=(body or {}).get("id"),
                   finish_reason=choice.get("finish_reason"), native_finish_reason=choice.get("native_finish_reason"),
                   api_attempts=api_attempts, reasoning_returned=bool(rd),
                   reasoning_types=sorted({str(d.get("type")) for d in (rd or []) if isinstance(d, dict)}),
                   body_keys=sorted(body) if isinstance(body, dict) else None)
        self.records.append(rec); self.ledger.add(rec)
        if err is not None:
            raise err
        self.text, self.reasoning_details, self.usage = text, rd, usage
        return text, usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0


# ------------------------------------------------------------------------------------------------ the conversation

class BoardProgress:
    """What C can know of B while both run: the output tokens of B's calls that have returned (5 proposers, 5
    deliberators; a call that failed after its retry counts 0) and whether all 10 have returned."""
    def __init__(self) -> None:
        self.lock = threading.Lock(); self.tokens = 0; self.returned = 0

    def add(self, rec: dict) -> None:
        with self.lock:
            self.tokens += 0 if rec.get("call_failed") else (rec.get("completion_tokens") or 0); self.returned += 1

    def snapshot(self) -> tuple[bool, int]:
        with self.lock:
            return self.returned >= N_PROPOSERS + N_DELIBERATORS, self.tokens


def converse(new_model, task, effort: str, seed_of, meta: dict, calls: list, turns_log: list, progress: BoardProgress,
             cont: str = CONTINUE, max_turns: int = MAX_TURNS) -> dict:
    """C's rounds, A46's conversation in the proposer format. Goes on while its output is below B's (B's total once B
    has returned; while B runs, what B has written so far, going on also when that lower bound is reached; the stop rule
    is applied afterwards by count_turns). Returns the answered rounds and why the loop ended."""
    prompt = render_proposer_prompt(task); schema = proposer_schema(task)
    messages = [{"role": "user", "content": prompt}]
    turns, done, why = [], 0, None
    for t in range(1, max_turns + 1):
        m = new_model(list(messages))
        rec = one_call(m, task, prompt, schema, effort, seed_of(t), {**meta, "phase": "conversation", "turn": t}, calls)
        if rec["call_failed"]:
            why = "failed"; break
        done += rec["completion_tokens"]
        b_done, b_tokens = progress.snapshot()
        turn = {**meta, "problem_id": task.problem_id, "turn": t, "grid": rec["grid"], "correct": rec["grid"] == task.test_output,
                "prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"], "cumulative_completion": done,
                "b_all_returned": b_done, "b_tokens_seen": b_tokens,
                "reasoning_tokens": (m.usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "cached_tokens": (m.usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "usage_cost": m.usage.get("cost"), "reasoning_returned": bool(m.reasoning_details),
                "reasoning_types": sorted({str(d.get("type")) for d in (m.reasoning_details or []) if isinstance(d, dict)})}
        with LOCK:
            turns_log.append(turn)
        turns.append(turn)
        if t == max_turns:
            why = "max_turns"; break
        if b_done and done >= b_tokens:
            why = "target"; break
        asst = {"role": "assistant", "content": m.text}
        if m.reasoning_details:
            asst["reasoning_details"] = m.reasoning_details
        messages += [asst, {"role": "user", "content": cont}]
    return {"turns": turns, "stopped_live": why}


def count_turns(turns: list[dict], target: int, stopped_live: str | None) -> tuple[list[dict], str | None, int]:
    """C's counted rounds under the registered rule, applied with B's final total: up to the first answered round whose
    cumulative output reaches the target; otherwise every answered round (the loop ended at 8 rounds or at a failed
    round). Returns (counted rounds, why C stopped, rounds discarded)."""
    for i, t in enumerate(turns):
        if t["cumulative_completion"] >= target:
            return turns[: i + 1], "target", len(turns) - (i + 1)
    return turns, stopped_live, 0


# ------------------------------------------------------------------------------------------------ one pool

def critical_paths(attempts: list[dict], t0: float, counted: list[int]) -> dict:
    """T_V, T_B, T_C, T_S and the proposer stage's end (T_P), from one pool's attempt records (monotonic seconds), with
    the launch offsets: the solvers' dispatch skew, C's offset from t0, and the deliberators' first dispatch after the
    last proposer's end (first and last of the five)."""
    sol = [a for a in attempts if a["arm"] == "solver"]; dl = [a for a in attempts if a["arm"] == "deliberator"]
    cv = [a for a in attempts if a["arm"] == "conversation"]
    first_sol = [a["dispatch_mono"] for a in sol if a["attempt"] == 0]
    first_dl = [a["dispatch_mono"] for a in dl if a["attempt"] == 0]
    c_first = min((a["dispatch_mono"] for a in cv if a["turn"] == 1 and a["attempt"] == 0), default=None)
    props = [a["end_mono"] for a in sol if a["slot"] < N_PROPOSERS]
    out = {"T_V": max(a["end_mono"] for a in sol) - t0 if sol else None,
           "T_P": max(props) - t0 if props else None,
           "T_B": max(a["end_mono"] for a in dl) - t0 if dl else None,
           "solver_dispatch_skew": max(first_sol) - min(first_sol) if first_sol else None,
           "c_offset": None if c_first is None else c_first - t0,
           "d_start_after_proposers": [min(first_dl) - max(props), max(first_dl) - max(props)] if first_dl and props else None}
    ok1 = [a["end_mono"] for a in cv if a["turn"] == 1 and a["ok"]]
    out["T_S"] = max(ok1) - t0 if ok1 else None
    if counted:
        out["T_C"] = max(a["end_mono"] for a in cv if a["turn"] == counted[-1] and a["ok"]) - t0; out["c_answered"] = True
    elif cv:   # no answered round: the time until the conversation gave up (flagged)
        out["T_C"] = max(a["end_mono"] for a in cv) - t0; out["c_answered"] = False
    else:
        out["T_C"] = None; out["c_answered"] = False
    return out


def failed_rec(exc: Exception) -> dict:
    return {"call_failed": True, "grid": None, "rationale": None, "confidence": None, "completion_tokens": 0, "prompt_tokens": 0,
            "error": f"{type(exc).__name__}: {exc}"[:200]}


def run_pool(ctx, pick: dict) -> dict:
    """Every arm on one pool, launched at one instant. Returns the pool's row."""
    pid, pool = pick["problem_id"], pick["pool"]; task = ctx.tasks[pid]; truth = task.test_output; salt = ctx.salt
    base = {"model_set": ctx.ms, "problem_id": pid, "pool": pool}
    calls, turns, made = [], [], []
    sol: dict[int, dict] = {}; dlb: dict[int, dict] = {}; conv: dict[str, dict] = {}
    progress = BoardProgress(); lock = threading.Lock(); back = [0]; stamp: dict[str, float] = {}
    ready, go, proposers_back = threading.Barrier(N_SOLVERS + 2), threading.Event(), threading.Event()

    def new(arm: str, extra: dict, messages):
        m = TimedCall(ctx.send, ctx.ledger, {**base, "arm": arm, **extra}, messages)
        with lock:
            made.append(m)
        return m

    def solver(j: int) -> None:
        ready.wait(); go.wait()
        try:
            rec = one_call(new("solver", {"slot": j}, None), task, render_proposer_prompt(task), proposer_schema(task), ctx.effort,
                           stable_seed(salt, "cal", ctx.ms, pid, pool, j), {"phase": "solve", "pool": pool, "slot": j}, calls)
        except Exception as exc:  # noqa: BLE001 - never hang a pool
            rec = failed_rec(exc)
        sol[j] = rec
        if j < N_PROPOSERS:
            progress.add(rec)
            with lock:
                back[0] += 1
                if back[0] == N_PROPOSERS:
                    stamp["proposers_back_mono"] = time.monotonic(); proposers_back.set()

    def deliberator(k: int) -> None:
        proposers_back.wait()
        try:
            posted = [{"slot": i, **{f: sol[i].get(f) for f in ("grid", "rationale", "confidence")}} for i in range(N_PROPOSERS)]
            visible = select_visible(posted, STRUCTURE, random.Random(stable_seed(salt, "vis", ctx.ms, pid, pool, k)))
            rec = one_call(new("deliberator", {"slot": k}, None), task, render_deliberator_prompt(task, visible, STRUCTURE),
                           deliberator_schema(task, STRUCTURE), ctx.effort, stable_seed(salt, "del", ctx.ms, pid, pool, k),
                           {"phase": "half_all_prc", "pool": pool, "slot": k}, calls)
        except Exception as exc:  # noqa: BLE001
            rec = failed_rec(exc)
        dlb[k] = rec; progress.add(rec)

    def conversation() -> None:
        ready.wait(); go.wait()
        try:
            conv["C"] = converse(lambda msgs: new("conversation", {}, msgs), task, ctx.effort,
                                 lambda t: stable_seed(salt, "seq", ctx.ms, pid, pool, t), {"pool": pool}, calls, turns, progress)
        except Exception as exc:  # noqa: BLE001
            conv["C"] = {"turns": [], "stopped_live": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}

    threads = ([threading.Thread(target=solver, args=(j,), name=f"S{j}", daemon=True) for j in range(N_SOLVERS)]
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
                         "proposers_back_mono": stamp.get("proposers_back_mono")})
    attempts = [r for m in made for r in m.records]
    s_grids = [sol[j].get("grid") for j in range(N_SOLVERS)]; d_grids = [dlb[k].get("grid") for k in range(N_DELIBERATORS)]
    s_out = [0 if sol[j].get("call_failed") else sol[j].get("completion_tokens") or 0 for j in range(N_SOLVERS)]
    d_out = [0 if dlb[k].get("call_failed") else dlb[k].get("completion_tokens") or 0 for k in range(N_DELIBERATORS)]
    target = sum(s_out[:N_PROPOSERS]) + sum(d_out)
    c = conv["C"]; answered = c["turns"]
    counted, stopped, discarded = count_turns(answered, target, c["stopped_live"])
    cp = critical_paths(attempts, t0, [t["turn"] for t in counted])
    by = lambda arm, f=None: [a for a in attempts if a["arm"] == arm and (f is None or f(a))]  # noqa: E731
    cost = lambda xs: sum((a.get("cost") or a.get("cost_estimated") or 0) for a in xs)  # noqa: E731
    out_all = lambda xs: sum((a.get("completion_tokens") or 0) for a in xs)  # noqa: E731
    counted_turns = {t["turn"] for t in counted}
    def end(xs: list[dict], n: int) -> list[float | None]:
        ends = [[a["end_mono"] for a in xs if a["slot"] == j] for j in range(n)]
        return [round(max(e) - t0, 4) if e else None for e in ends]
    row = {**base, "order": pick["order"], "t0_wall": t0_wall, **cp,
           "v_correct": plurality_vote(s_grids)[0] == truth,
           "b_correct": final_answer(STRUCTURE, s_grids[:N_PROPOSERS], d_grids)[0] == truth,
           "c_correct": bool(counted) and counted[-1]["correct"],
           "s_correct": bool(answered) and answered[0]["turn"] == 1 and answered[0]["correct"],
           "solvers_correct": [g == truth for g in s_grids], "deliberators_correct": [g == truth for g in d_grids],
           "c_turns_correct": [t["correct"] for t in counted],
           "solver_completion": s_out, "deliberator_completion": d_out,
           "c_turn_completion": [t["completion_tokens"] for t in counted], "c_turn_completion_run": [t["completion_tokens"] for t in answered],
           "c_turn_prompt": [t["prompt_tokens"] for t in counted],
           "work_V": sum(s_out), "work_B": target, "work_C": sum(t["completion_tokens"] for t in counted),
           "work_S": answered[0]["completion_tokens"] if answered and answered[0]["turn"] == 1 else 0,
           "work_all_attempts": {"solvers": out_all(by("solver")), "proposers": out_all(by("solver", lambda a: a["slot"] < N_PROPOSERS)),
                                 "deliberators": out_all(by("deliberator")), "conversation": out_all(by("conversation"))},
           "c_target": target, "c_rounds": len(counted), "c_rounds_answered": len(answered), "c_rounds_discarded": discarded,
           "c_stopped": stopped, "c_stopped_live": c["stopped_live"], "c_reached_target": bool(counted) and counted[-1]["cumulative_completion"] >= target,
           "c_reasoning_carried": all(t["reasoning_returned"] for t in counted[:-1]) if len(counted) > 1 else None,
           "solver_end": end(by("solver"), N_SOLVERS), "deliberator_end": end(by("deliberator"), N_DELIBERATORS),
           "cost": {"solvers": cost(by("solver")), "proposers": cost(by("solver", lambda a: a["slot"] < N_PROPOSERS)),
                    "deliberators": cost(by("deliberator")),
                    "conversation_counted": cost(by("conversation", lambda a: a["turn"] in counted_turns)),
                    "conversation_all": cost(by("conversation")), "pool": cost(attempts)},
           "retried": {arm: sum(a["attempt"] > 0 for a in by(arm)) for arm in ("solver", "deliberator", "conversation")},
           "failed_after_retry": {"solver": sum(bool(sol[j].get("call_failed")) for j in range(N_SOLVERS)),
                                  "deliberator": sum(bool(dlb[k].get("call_failed")) for k in range(N_DELIBERATORS)),
                                  "conversation": int(stopped == "failed")},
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
    tot = lambda k: sum(r[k] or 0 for r in rows)  # noqa: E731
    return {"model_set": ctx.ms, "model": MODELS[ctx.ms]["model"], "cell": MODELS[ctx.ms]["cell"], "effort": ctx.effort,
            "max_tokens": MAX_TOKENS, "salt": ctx.salt, "mode": ctx.mode, "provider_routing": ctx.transport["provider"],
            "price_per_million": list(ctx.price), "pools_planned": len(ctx.picks), "pools_run": len(rows), "pools_skipped": len(skipped),
            "why_stopped": why_stopped, "pool_concurrency": ctx.concurrency, "calls_final": len(final),
            "failed_after_retry": sum(c["call_failed"] for c in final), "attempts": len(att), "attempts_failed": sum(not a["ok"] for a in att),
            "api_attempts_over_1": sum((a.get("api_attempts") or 1) > 1 for a in att),
            "spend_reported_usd": round(sum(a["cost"] for a in att if isinstance(a.get("cost"), (int, float))), 6),
            "spend_estimated_usd_unpriced": round(sum(a.get("cost_estimated") or 0 for a in att), 6),
            "spend_by_arm_usd": {k: round(sum((a.get("cost") or a.get("cost_estimated") or 0) for a in v), 6) for k, v in by_arm.items()},
            "providers": {k: dict(collections.Counter(str(a.get("provider")) for a in v)) for k, v in by_arm.items()},
            "service_tiers": {k: dict(collections.Counter(str(a.get("service_tier")) for a in v)) for k, v in by_arm.items()},
            "accuracy": {k: round(sum(bool(r[k]) for r in rows) / n, 4) for k in ("v_correct", "b_correct", "c_correct", "s_correct")},
            "T_mean_s": {k: round(tot(k) / n, 2) for k in ("T_V", "T_B", "T_C", "T_S", "T_P")},
            "R_CB_point": round(tot("T_C") / tot("T_B"), 4) if rows and tot("T_B") else None,
            "R_BV_point": round(tot("T_B") / tot("T_V"), 4) if rows and tot("T_V") else None,
            "pools_without_answered_round": sum(not r["c_answered"] for r in rows),
            "c_stopped": dict(collections.Counter(r["c_stopped"] for r in rows)),
            "c_rounds_discarded": sum(r["c_rounds_discarded"] for r in rows),
            "solver_dispatch_skew_max_s": max((r["solver_dispatch_skew"] for r in rows), default=None),
            "c_offset_max_s": max((r["c_offset"] for r in rows if r["c_offset"] is not None), default=None),
            "deliberator_start_after_proposers_max_s": max((r["d_start_after_proposers"][1] for r in rows if r["d_start_after_proposers"]), default=None),
            "elapsed_minutes": round((time.time() - t_start) / 60, 2)}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--pool-list"]:
        res = {ms: pool_list(ms, task_ids(ms)) for ms in MODELS}
        path = ROOT / argv[1]
        path.write_text("{\n" + ",\n".join(f'"{ms}": [\n' + ",\n".join(json.dumps(p) for p in v) + "\n]" for ms, v in res.items()) + "\n}\n")
        print({ms: len(v) for ms, v in res.items()}); return
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(MODELS), required=True)
    ap.add_argument("--pools-per-task", type=int, default=POOLS_MAX)
    ap.add_argument("--smoke", type=int, default=None, help="run only the first N pools of the registered order")
    ap.add_argument("--salt", default="a48", help='seed salt: "a48" for the registered run, "a48smoke" for the smoke test')
    ap.add_argument("--concurrency", type=int, default=POOL_CONCURRENCY, help="pools in flight")
    ap.add_argument("--ceiling", type=float, default=None, help="dollars: no new pool once spend + in-flight allowance reaches it")
    ap.add_argument("--pool-allowance", type=float, default=0.0, help="dollars per pool in flight, added to spend for the ceiling")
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
    ctx = Ctx(); ctx.ms, ctx.mode, ctx.salt, ctx.effort = ms, a.mode, a.salt, EFFORT
    ctx.tasks = load_tasks(ms)
    ctx.picks = select(pool_list(ms, list(ctx.tasks)), a.pools_per_task, a.smoke)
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
                                               "concurrency": a.concurrency, "effort": EFFORT, "max_tokens": MAX_TOKENS,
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
    print(f"A48 {ms}: {len(ctx.picks)} pools, {a.concurrency} in flight, mode {a.mode}, salt {a.salt}, "
          f"ceiling {a.ceiling}, allowance {a.pool_allowance}", flush=True)

    def gate() -> str | None:
        """The stop rules, checked before a pool is launched. Returns why the run stops, or None."""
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
