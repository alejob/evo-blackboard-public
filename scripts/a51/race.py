"""A51 step 2: A50's race on Gemma 4 31B, on GPUs we own (registration: docs/exploratory_a51_owned_hardware_2026-11-05.md).

Two stages, each against vLLM servers on Cerberos GPUs (one server per GPU, started by scripts/a51/run_lanes.py):

  race          A50's race unchanged: A49's pool runner (scripts/a49/time_matched.py, run_pool) on each pool, launched at
                one instant: the board's 5 proposers, then its 5 half_all_prc deliberators the moment all 5 have
                returned, against one agent reconsidering in one conversation until its first round that ends after the
                board's finish (T_B), at most 16 rounds. What changes is the hardware: every board call goes to
                --board-endpoint and every conversation round to --conversation-endpoint, each a server on its own GPU,
                so neither arm slows the other, as on the commercial APIs, while the board's own calls share their GPU.
                --load L pools are in flight at once (a new pool starts when one has finished on both GPUs).
  conversation  the conversation alone on one GPU kept full: 16 conversations in flight (the October benchmark's
                recommended limit for one GPU), each running exactly the rounds it had answered by T_B in the race at
                load 1 (at least 1), with the same requests. It measures the tasks per GPU-hour the conversation
                finishes at a full queue.

Requests: the curves' Gemma request (scripts/a16_cerberos/curve.py, Call.payload): temperature and top_p 1, the call's
seed, 32,768 output tokens, the curves' response format, native thinking on, not streamed. A later conversation round
sends each earlier round's answer back; vLLM returns the thinking separately, and it is not sent back. Seeds:
stable_seed("a51", role, "gemma", problem, 0, slot or round), the same at every load, so every load sends the same
requests ("a51smoke" for the smoke test). A call fails on an HTTP error, an empty answer or the length limit, and one_call retries it once with seed +
50,021, as in A49 and A50. No transport timeout and no transport retry, as in the October benchmark.
Stop rules: <out>/STOP exists; more than 5% of finished calls failed after their retry (once 50 have finished).
Every 15 seconds both servers' counters (scripts/cerberos/vllm_metrics.py) and the client's calls in flight go to
metrics.jsonl. Logs as A49: attempts, launches, calls_partial, turns_partial and rows_partial (record by record); rows and
summary at the end. --skip-done <rows files> leaves out problems a stopped run already finished; --part i/k takes every
k-th problem from the i-th, so load 1 can be split over GPU pairs (one pool in flight on each).

    python scripts/a51/race.py --task-list                      (writes docs/a51_data/tasks.json, the registered order)
    python scripts/a51/race.py --stage race --load 1 --problems 40 --model <served name> \\
        --board-endpoint http://127.0.0.1:18421/v1/chat/completions \\
        --conversation-endpoint http://127.0.0.1:18422/v1/chat/completions --out runs/a51/race_L1
    python scripts/a51/race.py --stage conversation --problems 40 --rounds-from runs/a51/race_L1/rows.jsonl \\
        --model <served name> --conversation-endpoint http://127.0.0.1:18422/v1/chat/completions --out runs/a51/conversation
    --mode fake starts two stand-in servers (scripts/a51/fake_vllm.py) and runs offline."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.agents.schema_translation import build_response_format
from evo_blackboard.benchmarks.arc_agi import _render_grid
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a47.timed_replay import Ledger
from scripts.a48.end_to_end import TimedCall
from scripts.a49.time_matched import FAIL_LIMIT, FAIL_MIN_CALLS, MAX_ROUNDS, BoardClock, Ctx, converse, run_pool
from scripts.a50.screen import load_problems
from scripts.cerberos import vllm_metrics
from scripts.group_structure_evolution import stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
SALT, MODEL_SET, POOL = "a51", "gemma", 0
MAX_TOKENS = 32768
LOADS = (1, 3, 6)
CONVERSATIONS_IN_FLIGHT = 16
SAMPLE_SECONDS = 15.0
TASKS = "docs/a51_data/tasks.json"


# ------------------------------------------------------------------------------------------------ the problems

def task_order(a50_tasks: str = "docs/a50_data/tasks.json") -> dict:
    """The registered order: every problem A50 selected for either model (Luna's 60 and Haiku's 60; 107 distinct), shuffled
    by stable_seed("a51order"). A run with N problems takes the first N."""
    a50 = json.loads((ROOT / a50_tasks).read_text())
    chosen = {}
    for ms in ("luna", "haiku"):
        for p, v in a50[ms]["chosen"].items():
            chosen.setdefault(p, {"source": v["source"], "task": v["task"], "chosen_for": []})["chosen_for"].append(ms)
    ids = sorted(chosen)
    random.Random(stable_seed("a51order")).shuffle(ids)
    return {"from": a50_tasks, "rule": "A50's selections for Luna and Haiku pooled, shuffled by stable_seed('a51order')",
            "order": [{"order": i, "problem_id": p, **chosen[p]} for i, p in enumerate(ids)]}


def registered(n: int, path: str = TASKS) -> list[dict]:
    order = json.loads((ROOT / path).read_text())["order"]
    if not 1 <= n <= len(order):
        raise SystemExit(f"--problems must be 1 to {len(order)}")
    return order[:n]


# ------------------------------------------------------------------------------------------------ transport

def payload(model: str, messages: list[dict], seed: int, schema: dict) -> dict:
    """The curves' Gemma request (scripts/a16_cerberos/curve.py, Call.payload), with the conversation's messages."""
    response_format = build_response_format(schema)
    response_format.pop("_unenforced_server_side", None)
    return {"model": model, "messages": messages, "temperature": 1.0, "top_p": 1.0, "seed": seed, "max_tokens": MAX_TOKENS,
            "response_format": response_format, "chat_template_kwargs": {"enable_thinking": True}, "stream": False}


class Lane:
    """One GPU's vLLM server: send(task, messages, seed, schema, effort) -> (text, body, 1), the sender A49's TimedCall
    expects. Counts the client's requests in flight. A failed call raises with the body attached, if one came back."""

    def __init__(self, name: str, endpoint: str, model: str, timeout: float | None = None) -> None:
        self.name, self.endpoint, self.model, self.timeout = name, endpoint, model, timeout
        self.lock = threading.Lock(); self.inflight = 0; self.sent = 0

    def send(self, task, messages, seed, schema, effort):
        data = json.dumps(payload(self.model, messages, seed, schema)).encode()
        request = urllib.request.Request(self.endpoint, data=data, headers={"Content-Type": "application/json"}, method="POST")
        with self.lock:
            self.inflight += 1; self.sent += 1
        try:
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode()
            except urllib.error.HTTPError as error:
                raw = error.read().decode()
        finally:
            with self.lock:
                self.inflight -= 1
        body = json.loads(raw)
        body["provider"] = self.name          # the lane, so the ledger shows which GPU served each call
        choice = (body.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        if body.get("error") or not text.strip() or choice.get("finish_reason") == "length":
            exc = RuntimeError(f"local call failed: finish_reason={choice.get('finish_reason')!r}; "
                               f"error={body.get('error') or body.get('message')}"[:240])   # vLLM's errors carry `message`
            exc.a47_body = body; exc.a47_api_attempts = 1
            raise exc
        return text, body, 1


def route(board: Lane, conversation: Lane):
    """A49's run_pool runs the conversation in the thread named "C" and the board's calls in S0..S4 and D0..D4."""
    def send(*args):
        return (conversation if threading.current_thread().name == "C" else board).send(*args)
    return send


def sampler(lanes: list[Lane], log: DurableLog, stop: threading.Event, every: float) -> threading.Thread:
    def loop() -> None:
        while True:
            for lane in lanes:
                m = vllm_metrics.scrape(lane.endpoint)
                with LOCK:
                    log.append({"lane": lane.name, "t_mono": time.monotonic(), "t_wall": time.time(), "client_in_flight": lane.inflight,
                                "client_sent": lane.sent, **(m or {"unavailable": True})})
            if stop.wait(every):
                return
    t = threading.Thread(target=loop, daemon=True); t.start()
    return t


# ------------------------------------------------------------------------------------------------ the conversation alone

def conversation_alone(ctx, pick: dict, rounds: int) -> dict:
    """One conversation, exactly `rounds` rounds (fewer if a round fails after its retry), with the race's requests."""
    pid = pick["problem_id"]; task = ctx.tasks[pid]
    base = {"model_set": ctx.ms, "problem_id": pid, "pool": POOL}
    calls, turns, made = [], [], []
    clock = BoardClock()                       # never finishes: the round count alone stops the conversation

    def new(messages):
        m = TimedCall(ctx.send, ctx.ledger, {**base, "arm": "conversation"}, messages); made.append(m)
        return m
    t0, t0_wall = time.monotonic(), time.time()
    try:
        c = converse(new, task, ctx.effort, lambda t: stable_seed(ctx.salt, "seq", ctx.ms, pid, POOL, t), {"pool": POOL}, calls, turns,
                     clock, max_rounds=rounds)
    except Exception as exc:  # noqa: BLE001 - never hang the run
        c = {"turns": [], "stopped": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
    with LOCK:
        for x in calls:
            ctx.calls.append(x)
        for x in turns:
            ctx.turns.append(x)
    att = [r for m in made for r in m.records]
    answered = c["turns"]
    end = max((a["end_mono"] for a in att), default=t0)
    return {**base, "order": pick["order"], "source": pick["source"], "t0_mono": t0, "t0_wall": t0_wall, "end_mono": end,
            "T_C": end - t0, "rounds_planned": rounds, "c_rounds": len(answered), "c_stopped": c["stopped"],
            "c_round_end": [round(t["end_mono"] - t0, 4) for t in answered], "c_round_correct": [t["correct"] for t in answered],
            "c_round_completion": [t["completion_tokens"] for t in answered], "c_final_correct": bool(answered) and answered[-1]["correct"],
            "work_C_total": sum(t["completion_tokens"] for t in answered), "retried": sum(a["attempt"] > 0 for a in att),
            "conversation_error": c.get("error")}


def rounds_from(paths: list[str]) -> dict[str, int]:
    """Each problem's rounds answered by T_B in the race at load 1 (at least 1)."""
    out = {}
    for p in paths:
        for line in (ROOT / p).read_text().splitlines():
            if line.strip():
                r = json.loads(line); out[r["problem_id"]] = max(1, int(r["c_tb_round"]))
    return out


# ------------------------------------------------------------------------------------------------ the run

def summarize(ctx, stage: str, load: int | None, rows: list[dict], skipped: list, why: str | None, t_start: float) -> dict:
    att = list(ctx.ledger.log); final = [c for c in ctx.calls if not c.get("is_retry_source")]
    n = max(1, len(rows)); mean = lambda k: round(sum(r[k] or 0 for r in rows) / n, 4)  # noqa: E731
    out = {"stage": stage, "load": load, "model_set": ctx.ms, "model": ctx.model, "salt": ctx.salt, "mode": ctx.mode,
           "problems_planned": len(ctx.picks), "pools_run": len(rows), "pools_skipped": len(skipped), "why_stopped": why,
           "calls_final": len(final), "failed_after_retry": sum(c["call_failed"] for c in final), "attempts": len(att),
           "attempts_failed": sum(not a["ok"] for a in att), "length_outs": sum(a.get("finish_reason") == "length" for a in att),
           "lanes_by_arm": {arm: dict(collections.Counter(str(a.get("provider")) for a in att if a["arm"] == arm))
                            for arm in ("solver", "deliberator", "conversation")},
           "completion_tokens": sum(a.get("completion_tokens") or 0 for a in att),
           "elapsed_minutes": round((time.time() - t_start) / 60, 2)}
    if stage == "race":
        out.update(accuracy={k: mean(k) for k in ("b_correct", "c_tb_correct", "c_final_correct")},
                   D_point=round(sum(int(r["b_correct"]) - int(r["c_tb_correct"]) for r in rows) / n, 4) if rows else None,
                   T_B_mean_s=mean("T_B"), T_P_mean_s=mean("T_P"), c_tb_round_mean=mean("c_tb_round"), c_rounds_mean=mean("c_rounds"),
                   c_stopped=dict(collections.Counter(r["c_stopped"] for r in rows)), work_B_mean=mean("work_B"),
                   work_C_by_TB_mean=mean("work_C_by_TB"))
    else:
        out.update(T_C_mean_s=mean("T_C"), c_rounds_mean=mean("c_rounds"), c_final_correct=mean("c_final_correct"),
                   work_C_total_mean=mean("work_C_total"), c_stopped=dict(collections.Counter(r["c_stopped"] for r in rows)))
    return out


def fake_answer(tasks: dict):
    """For --mode fake: right with a chance that rises for a deliberator and a little with each round."""
    keys = [(_render_grid(t.test_input), t) for t in tasks.values()]

    def answer(body: dict, rng: random.Random) -> str:
        first = str(body["messages"][0]["content"]); task = next((t for k, t in keys if k in first), None)
        turn = 1 + sum(m["role"] == "assistant" for m in body["messages"])
        grid = [list(r) for r in task.test_output] if task else [[0]]
        if rng.random() >= 0.3 + 0.2 * ("## Proposal " in first) + 0.03 * turn:
            grid[0][0] = (grid[0][0] + 1) % 10
        return json.dumps({"output": grid, "rationale": "fake", "confidence": "medium"})
    return answer


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--task-list"]:
        res = task_order(); (ROOT / TASKS).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / TASKS).write_text(json.dumps(res, indent=1) + "\n")
        print(f"{len(res['order'])} problems from {len({p['task'] for p in res['order']})} tasks -> {TASKS}"); return
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["race", "conversation"], required=True)
    ap.add_argument("--mode", choices=["live", "fake"], default="live")
    ap.add_argument("--load", type=int, default=None, help="race: pools in flight (registered: 1, 3, 6)")
    ap.add_argument("--problems", type=int, required=True, help="the first N problems of the registered order")
    ap.add_argument("--part", default="1/1", help="i/k: this run takes every k-th of the N problems from the i-th (load 1 may be split over GPU pairs)")
    ap.add_argument("--salt", choices=[SALT, SALT + "smoke"], default=SALT, help='"a51smoke" for the smoke test')
    ap.add_argument("--rounds-from", nargs="*", default=None, help="conversation: the race-at-load-1 rows file(s)")
    ap.add_argument("--model", default="fake-gemma", help="the served model name")
    ap.add_argument("--board-endpoint", default=None); ap.add_argument("--conversation-endpoint", default=None)
    ap.add_argument("--timeout", type=float, default=None, help="transport timeout in seconds (registered: none)")
    ap.add_argument("--skip-done", nargs="*", default=[], help="rows files of a stopped run: their problems are left out")
    ap.add_argument("--sample-seconds", type=float, default=SAMPLE_SECONDS)
    ap.add_argument("--fake-speed", type=float, default=2000.0)
    ap.add_argument("--fake-fail-every", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.stage == "race" and (a.load is None or a.load < 1):
        raise SystemExit("the race needs --load >= 1")
    if a.stage == "conversation" and not a.rounds_from:
        raise SystemExit("the conversation stage needs --rounds-from (the race at load 1)")
    part, parts = (int(x) for x in a.part.split("/"))
    if not 1 <= part <= parts:
        raise SystemExit("--part must be i/k with 1 <= i <= k")
    picks = registered(a.problems)[part - 1::parts]
    done = set()
    for p in a.skip_done:
        done |= {json.loads(x)["problem_id"] for x in (ROOT / p).read_text().splitlines() if x.strip()}
    picks = [p for p in picks if p["problem_id"] not in done]
    out = prepare_out(ROOT, a.out)
    ctx = Ctx(); ctx.ms, ctx.mode, ctx.salt, ctx.effort, ctx.model = MODEL_SET, a.mode, a.salt, "native", a.model
    ctx.tasks = load_problems({p["problem_id"]: p["source"] for p in picks}); ctx.source = {p["problem_id"]: p["source"] for p in picks}
    ctx.picks = picks
    fakes = []
    if a.mode == "fake":
        from scripts.a51.fake_vllm import FakeServer
        fakes = [FakeServer(answer=fake_answer(ctx.tasks), speed=a.fake_speed, fail_every=a.fake_fail_every).start() for _ in range(2)]
        a.board_endpoint, a.conversation_endpoint = fakes[0].endpoint, fakes[1].endpoint
    if not a.conversation_endpoint or (a.stage == "race" and not a.board_endpoint):
        raise SystemExit("give --conversation-endpoint (and --board-endpoint for the race)")
    conv = Lane("conversation", a.conversation_endpoint, a.model, a.timeout)
    lanes = [conv]
    if a.stage == "race":
        board = Lane("board", a.board_endpoint, a.model, a.timeout); lanes.insert(0, board)
        ctx.send = route(board, conv); width = a.load
    else:
        rounds = rounds_from(a.rounds_from)
        missing = [p["problem_id"] for p in picks if p["problem_id"] not in rounds]
        if missing:
            raise SystemExit(f"{len(missing)} problems have no race-at-load-1 row: {missing[:3]}")
        ctx.send = conv.send; width = CONVERSATIONS_IN_FLIGHT
    ctx.ledger = Ledger(out / "attempts.jsonl", (0.0, 0.0))
    ctx.launches = DurableLog(out / "launches.jsonl"); ctx.calls = DurableLog(out / "calls_partial.jsonl")
    ctx.turns = DurableLog(out / "turns_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    metrics_log = DurableLog(out / "metrics.jsonl")
    ctx.lock = threading.Lock(); ctx.concurrency = width
    (out / "plan.json").write_text(json.dumps({"stage": a.stage, "load": a.load, "in_flight": width, "problems": a.problems, "part": a.part,
                                               "model": a.model, "salt": a.salt, "max_tokens": MAX_TOKENS, "max_rounds": MAX_ROUNDS, "mode": a.mode,
                                               "endpoints": {lane.name: lane.endpoint for lane in lanes}, "timeout": a.timeout,
                                               "skipped_as_done": sorted(done), "picks": [[p["order"], p["problem_id"]] for p in picks],
                                               **({"rounds": {p["problem_id"]: rounds[p["problem_id"]] for p in picks}} if a.stage == "conversation" else {})},
                                              indent=0))
    state = {"in_flight": 0, "stop": None}; skipped: list[int] = []; t_start = time.time()
    stop_sampling = threading.Event(); sample_thread = sampler(lanes, metrics_log, stop_sampling, a.sample_seconds)
    stop_loop = threading.Event()

    def progress() -> None:
        while not stop_loop.wait(60):
            final = [c for c in list(ctx.calls) if not c.get("is_retry_source")]
            print(f"[{time.strftime('%H:%M:%S')}] {len(rows_log)} of {len(picks)} done, {state['in_flight']} in flight, "
                  f"{ctx.ledger.attempts} attempts, {sum(c['call_failed'] for c in final)} failed after retry, "
                  f"{round((time.time() - t_start) / 60, 1)} min", flush=True)
    threading.Thread(target=progress, daemon=True).start()
    print(f"A51 {a.stage}: {len(picks)} problems, {width} in flight, mode {a.mode}", flush=True)

    def gate() -> str | None:
        if (out / "STOP").exists():
            return "stop file"
        final = [c for c in list(ctx.calls) if not c.get("is_retry_source")]
        if len(final) >= FAIL_MIN_CALLS and sum(c["call_failed"] for c in final) / len(final) > FAIL_LIMIT:
            return "failures"
        return None

    def job(i: int):
        pick = picks[i]
        with ctx.lock:
            why = state["stop"] or gate()
            if why:
                state["stop"] = why; skipped.append(i)
                return i, None
            state["in_flight"] += 1
        try:
            if a.stage == "race":
                row = {**run_pool(ctx, {"problem_id": pick["problem_id"], "pool": POOL, "order": pick["order"]}), "load": a.load, "part": a.part}
            else:
                row = {**conversation_alone(ctx, pick, rounds[pick["problem_id"]]), "part": a.part}
        finally:
            with ctx.lock:
                state["in_flight"] -= 1
        with LOCK:
            rows_log.append(row)
        return i, row

    try:
        with ThreadPoolExecutor(width) as ex:
            results = dict(ex.map(job, range(len(picks))))
    finally:
        stop_loop.set(); stop_sampling.set(); sample_thread.join(timeout=30)
        for f in fakes:
            f.close()
    rows = [results[i] for i in range(len(picks)) if results.get(i) is not None]
    summ = summarize(ctx, a.stage, a.load, rows, skipped, state["stop"], t_start)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1), flush=True)
    for log in (ctx.launches, ctx.calls, ctx.turns, rows_log, metrics_log):
        log.close()
    ctx.ledger.close()


if __name__ == "__main__":
    main()
