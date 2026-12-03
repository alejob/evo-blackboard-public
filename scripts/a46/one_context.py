"""A46: one judge, one context, at the deep board's budget (registration:
docs/exploratory_a46_one_context_at_group_budget_2026-10-29.md).

A43 found that five deep judges beat one deep judge (A41's long judge) on both models, but the five wrote about five
times the long judge's tokens, and a single call will not think that long on request (A41). A46 gives one judge the
deep board's budget in one conversation: it answers, is asked to reconsider from scratch, answers again, and so on,
until the conversation has written as many completion tokens as A43's deep board wrote on that board (cap: 8 turns).

On A43's boards (A40's boards, redrawn by A40's code and checked against A40's boards.json):
  turn 1      a fresh call with A41's long-judge prompt, schema and matched setting (Luna "xhigh", Haiku "high"),
              65,536 output tokens, seed a46seq
  turn t > 1  the same conversation: every earlier turn stays in context as an assistant message, including the
              model's reasoning as the provider returns it (`reasoning_details`: encrypted for Luna, signed text for
              Haiku; see the registration), followed by the fixed CONTINUE message below
  stop        when the conversation's completion tokens reach the board's A43 deep-board completion tokens, after 8
              turns, or when a turn fails after its retry
The judge's answer is its last answered turn. Also recorded: every turn's answer, the plurality over the turns.

Transport: Luna on OpenAI's flex tier through OpenRouter, synchronous, as A41 and A43. Haiku synchronously through
OpenRouter pinned to Anthropic, with A40's request fields (no top_p or seed), at list price: the Batch API's answer
cache keeps only the visible answer, and the next turn needs the reasoning too.

  --mode fake runs everything offline. Logs: calls_partial.jsonl, turns_partial.jsonl and rows_partial.jsonl (record
  by record); at the end calls.jsonl, rows.jsonl and summary.json."""
from __future__ import annotations

import argparse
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
from evo_blackboard.experiments.group_structure import deliberator_schema
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a23.common import STRUCTURE
from scripts.a40.sequential import MODEL_SETS, natural_units, planted_units, seed_parts
from scripts.a41.long_judge import FLEX, MAX_TOKENS, SETTINGS, check_boards, long_prompt
from scripts.a43.deep_board import SETTING, a41_long
from scripts.group_structure_evolution import one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAX_TURNS = 8
CONTINUE_TEXTS = {
    # Smoke test 1 (2026-10-29): later turns wrote about a quarter of the first turn's tokens, so no conversation came
    # near the target in 8 turns.
    "reconsider": ("Reconsider the task from scratch. Check the rule behind your answer against every worked example, cell by "
                   "cell. Consider whether another posted answer, or an answer no one posted, fits the worked examples better. "
                   "Then reply in the same JSON format as before, with your final answer for the test input."),
    "resolve": ("Now solve the task again from the beginning, as thoroughly as you did the first time, as if you had not seen "
                "your earlier answers. Work out the transformation rule independently from the worked examples, check it "
                "cell by cell against every one of them, and weigh each posted answer and any answer no one posted. Only "
                "then compare the result with your earlier answers and decide. Reply in the same JSON format as before, with "
                "your final answer for the test input."),
}
CONTINUE = CONTINUE_TEXTS["reconsider"]
PRICES = {"luna": (0.05, 0.25), "haiku": (0.10, 0.50)}   # dollars per million: Luna's flex tier; Haiku's list price
TRANSPORT = {"luna": {"provider": json.loads(FLEX), "temperature": 0.0, "top_p": 1.0, "extra": {}},
             "haiku": {"provider": {"order": ["anthropic"], "allow_fallbacks": False}, "temperature": 1.0, "top_p": 1.0,
                       "extra": {"top_p": None, "seed": None}}}


def a43_rows(ms: str) -> dict[tuple, dict]:
    path = ROOT / "docs/a43_data" / f"{ms}_rows.jsonl"
    return {(r["part"], r["problem_id"], str(r["board"])): r for r in map(json.loads, path.read_text().splitlines()) if r}


def make_client():
    """The usual synchronous client, keeping each thread's last response body so the reasoning can be read back."""
    from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient

    class Client(OpenAICompatibleAPIClient):
        local = threading.local()

        def _extract_text(self, body):
            Client.local.body = body
            return super()._extract_text(body)
    return Client(endpoint="https://openrouter.ai/api/v1/chat/completions", timeout=3600, api_key_env="OPENROUTER_API_KEY")


class TurnModel:
    """One turn of the conversation, in one_call's model interface. The request is the usual one (schema, effort,
    output limit, provider, request fields) with its messages replaced by the conversation so far."""
    def __init__(self, client, ms: str, model_tag: str, messages: list[dict], flex_tries: int = 6, wait: float = 30.0) -> None:
        self.client, self.ms, self.model_tag, self.messages = client, ms, model_tag, messages
        self.flex_tries, self.wait = flex_tries, wait
        self.text = None; self.reasoning_details = None; self.usage = {}

    def complete(self, task, prompt, seed, schema, effort):
        t = TRANSPORT[self.ms]
        for k in range(self.flex_tries):
            try:
                text = self.client.complete_response(
                    prompt, model_tag=self.model_tag, temperature=t["temperature"], top_p=t["top_p"], seed=seed,
                    num_predict=MAX_TOKENS, response_format=schema, reasoning_effort=effort, provider_routing=t["provider"],
                    extra_body={**t["extra"], "messages": self.messages}).text
                break
            except Exception as exc:  # noqa: BLE001 - A43's FlexRetry: wait and resend on flex's "temporarily unavailable"
                if "temporarily unavailable" not in str(exc) or k == self.flex_tries - 1:
                    raise
                time.sleep(self.wait * (k + 1))
        body = type(self.client).local.body
        msg = body["choices"][0].get("message") or {}
        self.text, self.reasoning_details, self.usage = text, msg.get("reasoning_details"), body.get("usage") or {}
        return text, self.usage.get("prompt_tokens") or 0, self.usage.get("completion_tokens") or 0


class FakeTurn:
    """Offline stand-in: right with a task-dependent chance that grows a little each turn; about a fifth of the
    target's tokens a turn, so the stop rule is exercised; a fake reasoning record to carry."""
    def __init__(self, messages: list[dict], target: int) -> None:
        self.messages, self.target = messages, target
        self.text = None; self.reasoning_details = None; self.usage = {}

    def complete(self, task, prompt, seed, schema, effort):
        turn = 1 + sum(m["role"] == "assistant" for m in self.messages)
        p = min(0.95, 0.2 + (hashlib.sha256(task.problem_id.encode()).digest()[0] / 255) * 0.5 + 0.03 * turn)
        grid = [list(r) for r in task.test_output]
        if random.Random(seed).random() >= p:
            grid[0][0] = (grid[0][0] + 1 + seed % 3) % 10
        self.text = json.dumps({"output": grid, "rationale": f"fake {turn}", "confidence": "medium"})
        self.reasoning_details = [{"type": "reasoning.fake", "turn": turn}]
        pt = 8000 + sum(len(json.dumps(m)) // 4 for m in self.messages)
        ct = max(500, self.target // 5 + seed % 700)
        self.usage = {"prompt_tokens": pt, "completion_tokens": ct}
        return self.text, pt, ct


class Gate:
    """In-process ceiling: spending from the usage of every answered call, at the registered prices."""
    def __init__(self, ms: str, ceiling: float | None) -> None:
        self.price, self.ceiling, self.spent, self.lock = PRICES[ms], ceiling, 0.0, threading.Lock()

    def add(self, usage: dict) -> None:
        with self.lock:
            self.spent += (usage.get("prompt_tokens") or 0) / 1e6 * self.price[0] + (usage.get("completion_tokens") or 0) / 1e6 * self.price[1]

    def closed(self) -> bool:
        return self.ceiling is not None and self.spent > self.ceiling


def converse(new_model, task, posted, parts, effort: str, target: int, meta: dict, calls: list, turns_log: list, gate: Gate,
             cont: str = CONTINUE, max_turns: int = MAX_TURNS) -> dict:
    """One board's conversation. Returns the per-turn records (answered turns only) and why it stopped."""
    prompt = long_prompt(task, posted, parts); schema = deliberator_schema(task, STRUCTURE)
    messages = [{"role": "user", "content": prompt}]
    turns, done, why = [], 0, "target"
    for t in range(1, max_turns + 1):
        if gate.closed():
            why = "ceiling"; break
        m = new_model(list(messages))
        rec = one_call(m, task, prompt, schema, effort, stable_seed("a46seq", *parts, t), {**meta, "role": "seq_judge", "turn": t}, calls)
        if rec["call_failed"]:
            why = "failed"; break
        gate.add(m.usage)
        carried = bool(m.reasoning_details)
        done += rec["completion_tokens"]
        turn = {**meta, "problem_id": task.problem_id, "turn": t, "grid": rec["grid"], "correct": rec["grid"] == task.test_output,
                "prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"], "cumulative_completion": done,
                "reasoning_tokens": ((m.usage.get("completion_tokens_details") or {}).get("reasoning_tokens")),
                "cached_tokens": ((m.usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
                "usage_cost": m.usage.get("cost"), "reasoning_returned": carried,
                "reasoning_types": sorted({str(d.get("type")) for d in (m.reasoning_details or []) if isinstance(d, dict)})}
        with LOCK:
            turns_log.append(turn)
        turns.append(turn)
        if done >= target:
            why = "target"; break
        if t == max_turns:
            why = "max_turns"; break
        asst = {"role": "assistant", "content": m.text}
        if m.reasoning_details:
            asst["reasoning_details"] = m.reasoning_details
        messages += [asst, {"role": "user", "content": cont}]
    return {"turns": turns, "stopped": why}


def board_row(ms: str, setting: str, u: dict, task, conv: dict, a43: dict, a41: dict, target: int) -> dict:
    turns = conv["turns"]; grids = [t["grid"] for t in turns]; ok = [t["correct"] for t in turns]
    keys = [json.dumps(g) for g in grids]
    changes = sum(1 for a, b in zip(keys, keys[1:]) if a != b)
    return {"model_set": ms, "setting": setting, "part": u["part"], "problem_id": u["problem_id"], "source": u["source"], "board": u["board"],
            "k_posted": a43["k_posted"], "target_completion": target, "turns": len(turns), "stopped": conv["stopped"],
            "completion_tokens": sum(t["completion_tokens"] for t in turns), "prompt_tokens": sum(t["prompt_tokens"] for t in turns),
            "reached_target": bool(turns) and turns[-1]["cumulative_completion"] >= target,
            "final_correct": bool(ok) and ok[-1], "turn1_correct": bool(ok) and ok[0],
            "plurality_correct": bool(grids) and plurality_vote(grids)[0] == task.test_output,
            "turns_correct": ok, "distinct_answers": len(set(k for k, g in zip(keys, grids) if g is not None)),
            "changes": changes, "right_to_wrong": sum(1 for a, b in zip(ok, ok[1:]) if a and not b),
            "wrong_to_right": sum(1 for a, b in zip(ok, ok[1:]) if not a and b),
            "reasoning_carried": all(t["reasoning_returned"] for t in turns[:-1]) if len(turns) > 1 else None,
            "seq_failed": conv["stopped"] == "failed",
            "deep_board_correct": a43["deep_board_correct"], "long_correct": a43["long_correct"], "board_correct": a43["board_correct"],
            "deep_tokens": a43["deep_tokens"], "a41_long_completion": (a41 or {}).get("completion_tokens")}


def spend_from_turns(path: pathlib.Path, ms: str) -> float:
    """Spending from the turns log at the registered prices (the watcher's stop rule)."""
    if not path.exists():
        return 0.0
    pi, po = PRICES[ms]; s = 0.0
    for line in path.read_text().splitlines():
        try:
            t = json.loads(line)
        except ValueError:
            continue
        s += t["prompt_tokens"] / 1e6 * pi + t["completion_tokens"] / 1e6 * po
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(SETTING), required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N boards of each part (fake test and smoke test)")
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--ceiling", type=float, default=None, help="dollars; no new turn starts above it")
    ap.add_argument("--continue-text", choices=sorted(CONTINUE_TEXTS), default="reconsider")
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ms = a.model_set; cfg = MODEL_SETS[ms]; setting = SETTING[ms]; effort = SETTINGS[ms][setting]["effort"]
    out = prepare_out(ROOT, a.out)
    units, tasks = [], {}
    for part in (["natural", "planted"] if ms == "luna" else ["natural"]):
        us, ts = natural_units(ms, cfg["boards_per_task"]) if part == "natural" else planted_units()
        units += us[: a.limit] if a.limit else us; tasks.update(ts)
    check_boards(ms, units)
    a43, a41 = a43_rows(ms), a41_long(ms)
    client = None
    if a.mode == "live":
        from scripts.charter_evolution_arc import load_env
        load_env(ROOT); client = make_client()
    calls = DurableLog(out / "calls_partial.jsonl"); turns_log = DurableLog(out / "turns_partial.jsonl")
    rows_log = DurableLog(out / "rows_partial.jsonl"); gate = Gate(ms, a.ceiling)
    t_start = time.time(); stop = threading.Event()

    def loop() -> None:
        while not stop.wait(60):
            with LOCK:
                n, failed, nt, nb = len(calls), sum(c["call_failed"] for c in calls), len(turns_log), len(rows_log)
            print(f"[{time.strftime('%H:%M:%S')}] {n} call records ({failed} failed), {nt} turns, {nb} of {len(units)} boards, "
                  f"spent {gate.spent:.2f}, {round((time.time() - t_start) / 60)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A46 {ms} {setting}: {len(units)} boards, {len(tasks)} tasks, mode {a.mode}, ceiling {a.ceiling}", flush=True)

    def job(i: int):
        u = units[i]; key = (u["part"], u["problem_id"], str(u["board"])); task = tasks[u["problem_id"]]
        target = a43[key]["deep_tokens"]["completion"]
        new_model = (lambda msgs: FakeTurn(msgs, target)) if a.mode == "fake" else (lambda msgs: TurnModel(client, ms, cfg["model"], msgs))
        conv = converse(new_model, task, u["posted"], seed_parts(u), effort, target, {"part": u["part"], "board": u["board"]}, calls, turns_log, gate,
                        CONTINUE_TEXTS[a.continue_text], a.max_turns)
        row = board_row(ms, setting, u, task, conv, a43[key], a41.get(key), target)
        with LOCK:
            rows_log.append(row)
        return i, row

    with ThreadPoolExecutor(a.concurrency if a.mode == "live" else 4) as ex:
        rows_by = dict(ex.map(job, range(len(units))))
    rows = [rows_by[i] for i in range(len(units))]
    stop.set()
    counted = [c for c in calls if not c.get("is_retry_source")]
    pi, po = PRICES[ms]
    turns = list(turns_log)
    cost = sum(t["prompt_tokens"] for t in turns) / 1e6 * pi + sum(t["completion_tokens"] for t in turns) / 1e6 * po
    reported = [t["usage_cost"] for t in turns if isinstance(t.get("usage_cost"), (int, float))]
    summ = {"model_set": ms, "setting": setting, "effort": effort, "max_tokens": MAX_TOKENS, "max_turns": MAX_TURNS, "mode": a.mode,
            "continue_text": a.continue_text, "max_turns_run": a.max_turns,
            "boards": len(rows), "tasks": len(tasks), "calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted),
            "retried": len(calls) - len(counted), "turns": len(turns),
            "stopped": {k: sum(r["stopped"] == k for r in rows) for k in ("target", "max_turns", "failed", "ceiling")},
            "mean": {k: round(sum(r[k] for r in rows) / max(1, len(rows)), 4)
                     for k in ("final_correct", "turn1_correct", "plurality_correct", "deep_board_correct", "long_correct", "turns", "reached_target")},
            "completion_tokens_per_board": round(sum(r["completion_tokens"] for r in rows) / max(1, len(rows))),
            "target_per_board": round(sum(r["target_completion"] for r in rows) / max(1, len(rows))),
            "prompt_tokens_per_board": round(sum(r["prompt_tokens"] for r in rows) / max(1, len(rows))),
            "reasoning_returned_share": round(sum(t["reasoning_returned"] for t in turns) / max(1, len(turns)), 4),
            "cost_usd_at_registered_prices": round(cost, 4), "cost_usd_reported_by_openrouter": round(sum(reported), 4) if reported else None,
            "price_per_million": [pi, po], "ceiling": a.ceiling, "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, turns_log, rows_log):
        log.close()


if __name__ == "__main__":
    main()
