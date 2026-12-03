"""A47: a timed replay of the group (A43's deep board) against the one-context judge (A46), in seconds
(registration: docs/exploratory_a47_timed_replay_2026-10-29.md).

A46 found one judge reconsidering in one conversation (up to 8 rounds) not distinguished in accuracy from five deep
judges voting (A43's deep board). A post hoc look at time used output tokens on the critical path as a proxy and never
measured seconds. A47 measures seconds: on a sample of A43's natural boards, both arms are run fresh and launched at the
same instant, and every call is timed.

On each board (A43's natural boards, which are A40's, redrawn by A40's code and checked against A40's boards.json):
  G  five deep judges: scripts/a43/deep_board.deep_judge for positions 0 to 4 (position 0's prompt is A41's long-judge
     prompt, which A43 took from A41's call log; positions 1 to 4 are A43's own new judges), at A43's setting (Luna
     effort "xhigh", Haiku "high"), 65,536 output tokens; the answer is their plurality (ties to the earliest judge)
  C  A46's one-context judge: scripts/a46/one_context.converse, unchanged (turn 1 = A41's long-judge prompt; then the
     "reconsider" message with every earlier turn and its reasoning carried back; stop at the board's A43 deep-board
     completion tokens, at 8 turns, or at a turn that fails after its one retry)
Launch: the five G calls and C's first round wait on one event, released at one instant (t0). Every attempt is timed
with time.monotonic() and time.time() at dispatch (just before the request is built and sent) and at its end.
  T_G(b) = latest end among G's attempts (retries included) - t0
  T_C(b) = end of C's last answered round - dispatch of C's first round
Seeds: the request seed is the one the reused code computes, salted (stable_seed("a47", seed)), so both arms are fresh
draws (Luna sends a seed; Haiku's request carries none).

Transport: synchronous through OpenRouter, never batch. Haiku pinned to Anthropic with A40's request fields (A46).
Luna on the tier chosen by the registered sizing rule (--tier: standard or flex), no fallbacks. One retry per failed
call (one_call), as in A43 and A46; no flex resend waits. The HTTP client's own transport retry (up to 4 attempts on
429/5xx and dropped connections, 1 to 4 s apart) is unchanged from A43 and A46; it is counted (api_attempts).

Spend: OpenRouter's reported cost per attempt (usage.cost), summed in this run's own ledger.
Stop rules, checked before each board is launched (boards already in flight finish):
  ceiling   measured spend + boards in flight x --board-allowance >= --ceiling
  failures  more than 10% of finished calls failed after their retry (once at least 50 calls have finished)
  stop file <out>/STOP exists (the watcher writes it)

  --mode fake runs everything offline with a timed fake transport. Logs (record by record): attempts.jsonl (one record
  per attempt, timed), launches.jsonl (one per board: t0), calls_partial.jsonl (one_call's records), turns_partial.jsonl
  (A46's turn records), rows_partial.jsonl; at the end rows.jsonl and summary.json."""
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
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a40.sequential import MODEL_SETS, natural_units, seed_parts
from scripts.a41.long_judge import FLEX, MAX_TOKENS, SETTINGS, check_boards
from scripts.a43.deep_board import SETTING, a41_long, deep_judge
from scripts.a46.one_context import CONTINUE, MAX_TURNS, TRANSPORT, Gate, a43_rows, board_row, converse
from scripts.group_structure_evolution import stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
N = 5
PICK_PER_TASK = 2
BOARD_CONCURRENCY = 16
FAIL_LIMIT, FAIL_MIN_CALLS = 0.10, 50
# Luna's tiers on OpenRouter (dollars per million, input / output, from OpenRouter's endpoint listing on 2026-10-29).
LUNA_TIERS = {"standard": {"provider": {"order": ["openai"], "allow_fallbacks": False}, "price": (0.10, 0.50)},
              "flex": {"provider": json.loads(FLEX), "price": (0.05, 0.25)}}
HAIKU_PRICE = (0.10, 0.50)


# ------------------------------------------------------------------------------------------------ boards

def board_key(u: dict) -> tuple:
    return (u["part"], u["problem_id"], str(u["board"]))


def sample_boards(ms: str, units: list[dict]) -> list[dict]:
    """The registered sample: per task (sorted), 2 of A43's natural boards drawn with a fixed seed (rank 0 and 1; the
    1-per-task sample is the rank-0 boards), then the whole list in a fixed shuffled order (the order of processing)."""
    by = collections.defaultdict(list)
    for u in units:
        if u["part"] == "natural":
            by[u["problem_id"]].append(u)
    picks = []
    for p in sorted(by):
        boards = sorted(by[p], key=lambda u: int(u["board"]))
        two = random.Random(stable_seed("a47pick", ms, p)).sample(boards, PICK_PER_TASK)
        picks += [{"unit": u, "rank": r} for r, u in enumerate(two)]
    random.Random(stable_seed("a47order", ms)).shuffle(picks)
    return [{**p, "order": i} for i, p in enumerate(picks)]


def board_list(ms: str) -> tuple[list[dict], dict]:
    """(sample, tasks): A43's natural boards redrawn and checked against A40's, then sampled."""
    units, tasks = natural_units(ms, MODEL_SETS[ms]["boards_per_task"])
    check_boards(ms, units)
    return sample_boards(ms, units), tasks


def select(sample: list[dict], per_task: int, smoke: int | None) -> list[dict]:
    """The boards a run processes, in the registered order: the first `smoke` boards of the 2-per-task order for a smoke
    test, else every board with rank < per_task."""
    if smoke:
        return sample[:smoke]
    return [p for p in sample if p["rank"] < per_task]


# ------------------------------------------------------------------------------------------------ transport

def make_client():
    """The usual synchronous client, keeping each thread's last response body and HTTP attempt count."""
    from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient

    class Client(OpenAICompatibleAPIClient):
        local = threading.local()

        def _post_payload(self, payload):
            body, n = super()._post_payload(payload)
            Client.local.api_attempts = n
            return body, n

        def _extract_text(self, body):
            Client.local.body = body
            return super()._extract_text(body)
    return Client(endpoint="https://openrouter.ai/api/v1/chat/completions", timeout=3600, api_key_env="OPENROUTER_API_KEY")


def transport_for(ms: str, tier: str | None) -> dict:
    t = dict(TRANSPORT[ms])
    if ms == "luna":
        t["provider"] = LUNA_TIERS[tier]["provider"]
    return t


def price_for(ms: str, tier: str | None) -> tuple[float, float]:
    return LUNA_TIERS[tier]["price"] if ms == "luna" else HAIKU_PRICE


def live_sender(client, ms: str, model_tag: str, transport: dict):
    """send(task, messages, seed, schema, effort) -> (text, body, api_attempts); raises as the client does. On a
    failure the exception carries the body, if one came back (an empty answer still reports usage and cost)."""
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
    """Offline transport with real (short) timing: duration = 0.01 s + scale x (input / 20 + output) tokens. Answers right
    with a task- and seed-dependent chance. First calls write 3,000 to 12,000 tokens; continuation turns about 1,500.
    `fail_every` > 0 makes every n-th call fail (an empty answer that still reports usage)."""
    count = [0]; lock = threading.Lock()

    def send(task, messages, seed, schema, effort):
        with lock:
            count[0] += 1; n = count[0]
        turn = 1 + sum(m["role"] == "assistant" for m in messages)
        rng = random.Random(seed)
        pt = sum(len(json.dumps(m)) // 4 for m in messages)
        ct = rng.randint(3000, 12000) if turn == 1 else rng.randint(800, 2200)
        time.sleep(0.01 + scale * (pt / 20 + ct))
        cost = (pt * price[0] + ct * price[1]) / 1e6
        usage = {"prompt_tokens": pt, "completion_tokens": ct, "cost": cost,
                 "completion_tokens_details": {"reasoning_tokens": ct - 50}, "prompt_tokens_details": {"cached_tokens": 0}}
        body = {"id": f"gen-fake-{n}", "provider": "Fake", "model": "fake", "usage": usage,
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant"}}]}
        if fail_every and n % fail_every == 0:
            exc = RuntimeError("API completion returned empty message content (finish_reason='error')")
            exc.a47_body = body; exc.a47_api_attempts = 1
            raise exc
        p = 0.25 + (hashlib.sha256(task.problem_id.encode()).digest()[0] / 255) * 0.5 + 0.03 * turn
        grid = [list(r) for r in task.test_output]
        if rng.random() >= p:
            grid[0][0] = (grid[0][0] + 1 + seed % 3) % 10
        text = json.dumps({"output": grid, "rationale": f"fake {turn}", "confidence": "medium"})
        body["choices"][0]["message"] = {"role": "assistant", "content": text,
                                         "reasoning_details": [{"type": "reasoning.fake", "turn": turn}]}
        return text, body, 1
    return send


# ------------------------------------------------------------------------------------------------ the timed call

class Ledger:
    """Every attempt's record, durable, with the run's spend (OpenRouter's reported cost) and counters."""
    def __init__(self, path: pathlib.Path | None, price: tuple[float, float]) -> None:
        self.log = DurableLog(path) if path else []
        self.lock = threading.Lock(); self.price = price
        self.spent = 0.0; self.attempts = 0; self.unpriced = 0

    def add(self, rec: dict) -> None:
        with self.lock:
            self.log.append(rec); self.attempts += 1
            if isinstance(rec.get("cost"), (int, float)):
                self.spent += rec["cost"]
            elif rec.get("prompt_tokens") or rec.get("completion_tokens"):
                est = ((rec.get("prompt_tokens") or 0) * self.price[0] + (rec.get("completion_tokens") or 0) * self.price[1]) / 1e6
                rec["cost_estimated"] = est; self.spent += est; self.unpriced += 1

    def close(self) -> None:
        if hasattr(self.log, "close"):
            self.log.close()


class TimedCall:
    """One G judge or one C turn, in one_call's model interface (and A46's TurnModel attributes: text,
    reasoning_details, usage). Each attempt is timed and written to the ledger."""
    def __init__(self, send, ledger: Ledger, meta: dict, messages: list[dict] | None) -> None:
        self.send, self.ledger, self.meta, self.messages = send, ledger, meta, messages
        self.text = None; self.reasoning_details = None; self.usage = {}; self.records: list[dict] = []

    def complete(self, task, prompt, seed, schema, effort):
        messages = self.messages if self.messages is not None else [{"role": "user", "content": prompt}]
        turn = 1 + sum(m["role"] == "assistant" for m in messages)
        sent = stable_seed("a47", seed)
        rec = {**self.meta, **({"turn": turn} if self.meta["arm"] == "C" else {}), "attempt": len(self.records),
               "seed_sent": sent, "messages": len(messages)}
        body, api_attempts, err, text = None, None, None, None
        rec["dispatch_mono"], rec["dispatch_wall"] = time.monotonic(), time.time()
        try:
            text, body, api_attempts = self.send(task, messages, sent, schema, effort)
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


# ------------------------------------------------------------------------------------------------ one board

def critical_paths(attempts: list[dict], t0: float, answered_turns: list[int]) -> dict:
    """T_G and T_C from one board's attempt records (monotonic seconds), with the launch offsets."""
    g = [a for a in attempts if a["arm"] == "G"]; c = [a for a in attempts if a["arm"] == "C"]
    first_g = [a["dispatch_mono"] for a in g if a["attempt"] == 0]
    c_first = min((a["dispatch_mono"] for a in c if a["turn"] == 1 and a["attempt"] == 0), default=None)
    out = {"T_G": max(a["end_mono"] for a in g) - t0 if g else None,
           "g_dispatch_skew": max(first_g) - min(first_g) if first_g else None,
           "g_offsets": [round(x - t0, 6) for x in sorted(first_g)],
           "c_offset": None if c_first is None else c_first - t0}
    if answered_turns and c_first is not None:
        last = max(answered_turns)
        out["T_C"] = max(a["end_mono"] for a in c if a["turn"] == last and a["ok"]) - c_first; out["c_answered"] = True
    elif c and c_first is not None:   # no answered turn: the time until the conversation gave up (flagged)
        out["T_C"] = max(a["end_mono"] for a in c) - c_first; out["c_answered"] = False
    else:
        out["T_C"] = None; out["c_answered"] = False
    return out


def run_board(ctx, pick: dict) -> dict:
    """Both arms on one board, launched at one instant. Returns the board's row."""
    u = pick["unit"]; key = board_key(u); task = ctx.tasks[u["problem_id"]]; parts = seed_parts(u)
    a43 = ctx.a43[key]; target = a43["deep_tokens"]["completion"]
    meta = {"part": u["part"], "board": u["board"]}
    base = {"model_set": ctx.ms, "part": u["part"], "problem_id": u["problem_id"], "board": u["board"]}
    calls_g, calls_c, turns, made, out = [], [], [], [], {}
    ready, go = threading.Barrier(N + 2), threading.Event()

    def new(arm: str, slot, messages):
        m = TimedCall(ctx.send, ctx.ledger, {**base, "arm": arm, **({"slot": slot} if arm == "G" else {})}, messages)
        with ctx.lock:
            made.append(m)
        return m

    def judge(j: int) -> None:
        ready.wait(); go.wait()
        try:
            out[("G", j)] = deep_judge(new("G", j, None), task, u["posted"], parts, j, ctx.effort, meta, calls_g)
        except Exception as exc:  # noqa: BLE001 - never hang a board
            out[("G", j)] = {"call_failed": True, "grid": None, "error": f"{type(exc).__name__}: {exc}"[:200]}

    def conversation() -> None:
        ready.wait(); go.wait()
        try:
            out["C"] = converse(lambda msgs: new("C", None, msgs), task, u["posted"], parts, ctx.effort, target, meta, calls_c, turns,
                                Gate(ctx.ms, None), CONTINUE, MAX_TURNS)
        except Exception as exc:  # noqa: BLE001
            out["C"] = {"turns": [], "stopped": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}

    threads = [threading.Thread(target=judge, args=(j,), daemon=True) for j in range(N)] + [threading.Thread(target=conversation, daemon=True)]
    for t in threads:
        t.start()
    ready.wait()
    t0, t0_wall = time.monotonic(), time.time()
    go.set()
    for t in threads:
        t.join()
    ctx.launches.append({**base, "order": pick["order"], "rank": pick["rank"], "t0_mono": t0, "t0_wall": t0_wall})
    with LOCK:
        for c in calls_g + calls_c:
            ctx.calls.append(c)
        for t in turns:
            ctx.turns.append(t)
    attempts = [r for m in made for r in m.records]
    conv = out["C"]
    cp = critical_paths(attempts, t0, [t["turn"] for t in conv["turns"]])
    row = board_row(ctx.ms, ctx.setting, u, task, conv, a43, ctx.a41.get(key), target)
    g = [out[("G", j)] for j in range(N)]; grids = [r.get("grid") for r in g]
    g_att = [a for a in attempts if a["arm"] == "G"]; c_att = [a for a in attempts if a["arm"] == "C"]
    g_ok = {a["slot"]: a for a in g_att if a["ok"]}
    judge_end = {j: max(a["end_mono"] for a in g_att if a["slot"] == j) - t0 for j in range(N) if any(a["slot"] == j for a in g_att)}
    row.update(order=pick["order"], rank=pick["rank"], t0_wall=t0_wall, **{k: v for k, v in cp.items()},
               g_vote_correct=plurality_vote(grids)[0] == task.test_output, g_judges_correct=[gr == task.test_output for gr in grids],
               g_failed=sum(bool(r.get("call_failed")) for r in g), g_distinct=len({json.dumps(x) for x in grids if x is not None}),
               g_completion=[(g_ok[j]["completion_tokens"] if j in g_ok else None) for j in range(N)],
               g_prompt=[(g_ok[j]["prompt_tokens"] if j in g_ok else None) for j in range(N)],
               g_judge_end=[round(judge_end[j], 4) if j in judge_end else None for j in range(N)],
               c_turn_completion=[t["completion_tokens"] for t in conv["turns"]],
               g_retried=sum(a["attempt"] > 0 for a in g_att), c_retried=sum(a["attempt"] > 0 for a in c_att),
               g_cost=sum((a.get("cost") or a.get("cost_estimated") or 0) for a in g_att),
               c_cost=sum((a.get("cost") or a.get("cost_estimated") or 0) for a in c_att),
               providers=sorted({str(a.get("provider")) for a in attempts}), conversation_error=conv.get("error"))
    return row


# ------------------------------------------------------------------------------------------------ the run

class Ctx:
    pass


def summarize(ctx, rows: list[dict], skipped: list[int], why_stopped: str | None, t_start: float) -> dict:
    att = list(ctx.ledger.log)
    final = [c for c in ctx.calls if not c.get("is_retry_source")]
    n = max(1, len(rows))
    mean = lambda k: round(sum(bool(r[k]) for r in rows) / n, 4)  # noqa: E731
    by_arm = {arm: [a for a in att if a["arm"] == arm] for arm in ("G", "C")}
    return {"model_set": ctx.ms, "setting": ctx.setting, "effort": ctx.effort, "tier": ctx.tier, "mode": ctx.mode,
            "provider_routing": ctx.transport["provider"], "price_per_million": list(ctx.price),
            "boards_planned": len(ctx.picks), "boards_run": len(rows), "boards_skipped": len(skipped), "why_stopped": why_stopped,
            "board_concurrency": ctx.concurrency, "calls_final": len(final), "failed_after_retry": sum(c["call_failed"] for c in final),
            "attempts": len(att), "attempts_failed": sum(not a["ok"] for a in att),
            "api_attempts_over_1": sum((a.get("api_attempts") or 1) > 1 for a in att),
            "spend_reported_usd": round(sum(a["cost"] for a in att if isinstance(a.get("cost"), (int, float))), 6),
            "spend_estimated_usd_unpriced": round(sum(a.get("cost_estimated") or 0 for a in att), 6),
            "spend_by_arm_usd": {k: round(sum((a.get("cost") or a.get("cost_estimated") or 0) for a in v), 6) for k, v in by_arm.items()},
            "providers": {k: dict(collections.Counter(str(a.get("provider")) for a in v)) for k, v in by_arm.items()},
            "service_tiers": {k: dict(collections.Counter(str(a.get("service_tier")) for a in v)) for k, v in by_arm.items()},
            "mean": {k: mean(k) for k in ("g_vote_correct", "final_correct", "turn1_correct", "deep_board_correct")},
            "T_G_mean_s": round(sum(r["T_G"] or 0 for r in rows) / n, 2), "T_C_mean_s": round(sum(r["T_C"] or 0 for r in rows) / n, 2),
            "R_seconds_point": round(sum(r["T_C"] or 0 for r in rows) / max(1e-9, sum(r["T_G"] or 0 for r in rows)), 4) if rows else None,
            "boards_without_answered_turn": sum(not r["c_answered"] for r in rows),
            "g_dispatch_skew_max_s": max((r["g_dispatch_skew"] for r in rows), default=None),
            "stopped": dict(collections.Counter(r["stopped"] for r in rows)),
            "elapsed_minutes": round((time.time() - t_start) / 60, 2)}


def write_board_list(path: pathlib.Path) -> dict:
    """The registered sample of both models, in processing order, with the A43 facts each board carries."""
    res = {}
    for ms in ("luna", "haiku"):
        sample, _ = board_list(ms); a43 = a43_rows(ms)
        res[ms] = [{"order": p["order"], "rank": p["rank"], "problem_id": p["unit"]["problem_id"], "board": p["unit"]["board"],
                    "source": p["unit"]["source"], "k_posted": a43[board_key(p["unit"])]["k_posted"],
                    "a43_deep_completion": a43[board_key(p["unit"])]["deep_tokens"]["completion"],
                    "posted_exact": [q["exact"] for q in p["unit"]["posted"]]} for p in sample]
    path.write_text("{\n" + ",\n".join(f'"{ms}": [\n' + ",\n".join(json.dumps(b) for b in v) + "\n]" for ms, v in res.items()) + "\n}\n")
    return res


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--board-list"]:
        res = write_board_list(ROOT / argv[1])
        print({ms: (len(v), sum(p["rank"] == 0 for p in v)) for ms, v in res.items()}); return
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(SETTING), required=True)
    ap.add_argument("--tier", choices=sorted(LUNA_TIERS), default=None, help="luna: standard or flex (the sizing rule decides)")
    ap.add_argument("--boards-per-task", type=int, choices=[1, 2], default=2)
    ap.add_argument("--smoke", type=int, default=None, help="run only the first N boards of the registered order")
    ap.add_argument("--limit", type=int, default=None, help="fake test: only the first N selected boards")
    ap.add_argument("--concurrency", type=int, default=BOARD_CONCURRENCY, help="boards in flight")
    ap.add_argument("--ceiling", type=float, default=None, help="dollars: no new board once spend + in-flight allowance reaches it")
    ap.add_argument("--board-allowance", type=float, default=0.0, help="dollars per board in flight, added to spend for the ceiling")
    ap.add_argument("--fake-scale", type=float, default=2e-6)
    ap.add_argument("--fake-fail-every", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ms = a.model_set
    if ms == "luna" and a.tier is None:
        raise SystemExit("luna needs --tier (standard or flex)")
    if ms == "haiku" and a.tier is not None:
        raise SystemExit("haiku has one transport (Anthropic, list price); no --tier")
    if a.mode == "live" and not a.smoke and a.ceiling is None:
        raise SystemExit("a live full run needs --ceiling")
    out = prepare_out(ROOT, a.out)
    ctx = Ctx(); ctx.ms, ctx.mode, ctx.tier = ms, a.mode, a.tier
    ctx.setting = SETTING[ms]; ctx.effort = SETTINGS[ms][ctx.setting]["effort"]
    sample, ctx.tasks = board_list(ms)
    picks = select(sample, a.boards_per_task, a.smoke)
    ctx.picks = picks[: a.limit] if a.limit else picks
    ctx.a43, ctx.a41 = a43_rows(ms), a41_long(ms)
    ctx.transport, ctx.price = transport_for(ms, a.tier), price_for(ms, a.tier)
    if a.mode == "live":
        from scripts.charter_evolution_arc import load_env
        load_env(ROOT)
        ctx.send = live_sender(make_client(), ms, MODEL_SETS[ms]["model"], ctx.transport)
    else:
        ctx.send = fake_sender(ctx.price, a.fake_scale, a.fake_fail_every)
    ctx.ledger = Ledger(out / "attempts.jsonl", ctx.price)
    ctx.launches = DurableLog(out / "launches.jsonl"); ctx.calls = DurableLog(out / "calls_partial.jsonl")
    ctx.turns = DurableLog(out / "turns_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    ctx.lock = threading.Lock(); ctx.concurrency = a.concurrency
    state = {"in_flight": 0, "stop": None}; skipped: list[int] = []
    (out / "plan.json").write_text(json.dumps({"model_set": ms, "tier": a.tier, "boards_per_task": a.boards_per_task, "smoke": a.smoke,
                                               "ceiling": a.ceiling, "board_allowance": a.board_allowance, "concurrency": a.concurrency,
                                               "boards": [[p["order"], p["rank"], *board_key(p["unit"])] for p in ctx.picks]}, indent=0))
    t_start = time.time(); stop_loop = threading.Event()

    def loop() -> None:
        while not stop_loop.wait(60):
            with ctx.lock:
                fl = state["in_flight"]
            final = [c for c in list(ctx.calls) if not c.get("is_retry_source")]
            print(f"[{time.strftime('%H:%M:%S')}] {len(rows_log)} of {len(ctx.picks)} boards done, {fl} in flight, "
                  f"{ctx.ledger.attempts} attempts, {sum(c['call_failed'] for c in final)} failed after retry, "
                  f"spent {ctx.ledger.spent:.4f}, {round((time.time() - t_start) / 60, 1)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A47 {ms} {ctx.setting} tier {a.tier}: {len(ctx.picks)} boards, {a.concurrency} in flight, mode {a.mode}, "
          f"ceiling {a.ceiling}, allowance {a.board_allowance}", flush=True)

    def gate() -> str | None:
        """The stop rules, checked before a board is launched. Returns why the run stops, or None."""
        if (out / "STOP").exists():
            return "stop file"
        if a.ceiling is not None and ctx.ledger.spent + state["in_flight"] * a.board_allowance >= a.ceiling:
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
            row = run_board(ctx, pick)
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
