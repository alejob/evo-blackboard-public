"""A32: the devil's advocate on Claude Haiku 5.5's banked natural pools (registration:
docs/exploratory_a32_haiku_advocate_bank_2026-10-10.md).

Haiku has 864 natural 10-agent pools from A30 (the reward curve and the confirmation pools). Voting among 10 and the
plain 5 + 5 board are already measured on every one. This run adds the third institution on the same pools: A22's
devil's advocate board, 1 advocate and 4 deciders on the pool's five posted answers (scripts/a22/advocate.run_board,
unchanged, with A22's prompts, order rule and seed rule). The advocate runs on every pool, as in A22's curve part, so
both the always-on and the triggered board (advocate where 3 or more posted answers agree) can be read afterwards.

Transport: OpenRouter's Batch API, two waves. The advocates are queued first, all at once; when they are back the
deciders are queued, all at once; then every board is read from the answer cache in the ordinary way. The calls are the
ones a synchronous run would make.
  --mode fake   offline: fake advocate replies and FakeModel deciders;   --mode live   Haiku through the Batch API."""
from __future__ import annotations

import argparse, json, pathlib, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import random

from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments.devils_advocate import leading_answer, render_advocate_decider_prompt, render_advocate_prompt
from evo_blackboard.experiments.group_structure import _board_rules, deliberator_schema
from scripts.a12.curve_n import Sized
from scripts.a19.common import LOCK, DurableLog, prepare_out, visible
from scripts.a22.advocate import N_DECIDERS, advocate_call, run_board
from scripts.a32.common import ROOT, haiku_pools
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, stable_seed

SEED = 132001
MODEL = "anthropic/claude-haiku-5.5"


def seed_parts(u: dict) -> tuple:
    return (SEED, u["set"], u["problem_id"], u["rep"])


def queue_board(model, task, posted: list[dict], parts: tuple, effort: str, s, rules) -> int:
    """Queue the calls this board needs next and return how many were queued. The requests are run_board's own, line
    for line (the shared shown order, the advocate's prompt and seed, then the four deciders' prompt and seeds): the
    test checks that run_board afterwards finds every answer and sends nothing. While the advocate's answer is not in
    the cache only the advocate is queued; once it is, the four deciders are."""
    from evo_blackboard.agents.batch_client import Deferred
    _, lead_slots = leading_answer(posted)
    order = list(range(len(posted)))
    random.Random(stable_seed("a22vis", *parts)).shuffle(order)
    shown = [visible(posted[i]) for i in order]
    lead_numbers = sorted(order.index(slot) + 1 for slot in lead_slots)
    scratch: list = []
    try:
        adv = advocate_call(model, task, render_advocate_prompt(task, shown, lead_numbers), len(posted), lead_numbers, effort,
                            stable_seed("a22adv", *parts), {"role": "advocate", "slot": 0}, scratch)
    except Deferred:
        return 1
    prompt = render_advocate_decider_prompt(task, shown, lead_numbers, adv.get("brief"), rules)
    queued = 0
    for j in range(N_DECIDERS):
        try:
            one_call(model, task, prompt, deliberator_schema(task, s), effort, stable_seed("a22dec", *parts, j), {"role": "decider", "slot": j}, scratch)
        except Deferred:
            queued += 1
    return queued


def queue_wave(model, units: list[dict], tasks: dict, effort: str, s, rules, label: str) -> None:
    """Queue, from this one thread, the calls every board needs next, and wait for them."""
    client = model.client; client.defer = True; queued = 0
    try:
        for u in units:
            queued += queue_board(model, tasks[u["problem_id"]], u["posted"], seed_parts(u), effort, s, rules)
    finally:
        client.defer = False
    print(f"[{time.strftime('%H:%M:%S')}] {label}: {queued} calls queued for {len(units)} boards; waiting for the batches", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] {label} back: {client.wait_deferred()}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default=MODEL); ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--extra-body-json", default='{"top_p":null,"seed":null}')
    ap.add_argument("--batch-json", default=None, help='live: {"provider":"anthropic","cache":...,"ledger":...,"sync_below":200}')
    ap.add_argument("--concurrency", type=int, default=64); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--price-in", type=float, default=0.05); ap.add_argument("--price-out", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    units, tasks = haiku_pools(limit=a.limit)
    s = Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free"); rules = _board_rules(s)
    if a.mode == "live":
        load_env(ROOT)
        if not a.batch_json:
            raise SystemExit("--mode live needs --batch-json (this run goes through the Batch API with an answer cache)")
        model = LiveModel(a.model, a.max_tokens, None, a.temperature, 1.0, extra_body=json.loads(a.extra_body_json), batch=json.loads(a.batch_json))
        queue_wave(model, units, tasks, a.effort, s, rules, "wave 1 (advocates)")
        queue_wave(model, units, tasks, a.effort, s, rules, "wave 2 (deciders)")
    else:
        model = FakeModel()
    calls = DurableLog(out / "calls_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()

    def loop() -> None:
        while not stop.wait(60):
            with LOCK:
                print(f"[{time.strftime('%H:%M:%S')}] {len(calls)} call records, {len(rows_log)} of {len(units)} boards", flush=True)
    threading.Thread(target=loop, daemon=True).start()

    def job(i: int) -> dict:
        u = units[i]; task = tasks[u["problem_id"]]
        res = run_board(model, task, u["posted"], seed_parts(u), {"set": u["set"], "unit": i, "rep": u["rep"]}, a.effort, s, rules, calls, parallel=True)
        row = {"unit": i, "set": u["set"], "problem_id": u["problem_id"], "rep": u["rep"], "source": u["source"],
               "posted_exact": [q["exact"] for q in u["posted"]],
               "vote5_correct": plurality_vote([q["grid"] for q in u["posted"]])[0] == task.test_output,
               "V": u["V"], "B": u["B"], **res}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(job, range(len(units))))
    stop.set()
    counted = [c for c in calls if not c.get("is_retry_source")]
    by_role = {r: [c for c in counted if c.get("role") == r] for r in ("advocate", "decider")}
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model if a.mode == "live" else "fake", "mode": a.mode, "seed": SEED, "boards": len(rows),
            "tasks": len({r["problem_id"] for r in rows}), "calls": len(counted), "calls_by_role": {r: len(v) for r, v in by_role.items()},
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted), "length_outs": length_outs,
            "advocate_unreadable": sum(1 for c in by_role["advocate"] if not c["call_failed"] and c.get("brief") is None),
            "consensus_boards": sum(r["lead_count"] >= 3 for r in rows),
            "mean_tokens": {r: {"prompt": round(sum(c["prompt_tokens"] for c in v) / max(1, len(v))),
                                "completion": round(sum(c["completion_tokens"] for c in v) / max(1, len(v)))} for r, v in by_role.items()},
            "cost_usd_at_batch_price_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            **({"batch_json": a.batch_json} if a.batch_json else {}), "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
