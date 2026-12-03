"""A22: the devil's advocate board (registration: docs/exploratory_a22_devils_advocate_2026-10-03.md).

Per board (calls matched to the plain board's 5 deliberators): 1 devil's advocate + 4 deciders.
  - The leading answer is the grid posted by the most of the 5 proposals (ties to the lowest board slot; unreadable
    proposals abstain); the advocate makes the strongest honest case against it and may name one posted proposal as the
    better answer, but never proposes a new one.
  - The 4 deciders see the proposals (rationale and confidence), the advocate's case and its named alternative, and answer
    in the board's reply format; the board's answer is their plurality (ties to the lowest index, as everywhere).
  - The advocate and the deciders of a board see the proposals in one shared seeded order (the advocate's case refers to
    proposal numbers).
The advocate runs on every board, whatever the consensus, so the analysis can compare the always-on advocate with the
triggered one (advocate where 3 or more of the 5 posted answers agree, the plain board elsewhere).

  --part planted   A17's 2,286 planted boards (A19's builder, checked against A17's committed rows)
  --part curve     A10's 474 curve pools (A19's builder, A18's loader, checked against A18's committed rows)
  --mode fake      offline: fake advocate replies (every parse path) and FakeModel deciders;  --mode live  OpenRouter.

Logs, append-only and flushed record by record: calls_partial.jsonl, rows_partial.jsonl; at the end calls.jsonl,
rows.jsonl (unit order) and summary.json."""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments.devils_advocate import (advocate_schema, leading_answer, parse_advocate,
                                                         render_advocate_decider_prompt, render_advocate_prompt)
from evo_blackboard.experiments.group_structure import _board_rules, deliberator_schema
from scripts.a12.curve_n import Sized
from scripts.a19.common import LOCK, ROOT, DurableLog, curve_pools, planted_boards, prepare_out, visible
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, stable_seed

N_DECIDERS = 4
SEED = 122001


def fake_advocate_reply(n: int, seed: int) -> str:
    rng = random.Random(seed)
    if rng.random() < 0.005:
        raise RuntimeError("fake transport failure")   # exercises the retry path
    r = rng.random()
    if r < 0.01:
        return "not json at all"
    if r < 0.02:
        return json.dumps({"case_against": "", "better_alternative": 0})
    return json.dumps({"case_against": f"fake case {seed % 97}: example {1 + seed % 3} is not reproduced.",
                       "better_alternative": rng.randrange(0, n + 1)})


def advocate_call(model, task, prompt: str, n: int, lead_numbers: list[int], effort: str, seed: int, meta: dict,
                  calls: list, retries: int = 1, attempt: int = 0) -> dict:
    """The advocate's call, with one_call's retry rule. Records the parsed case (or the raw text if unreadable)."""
    rec = {**meta, "problem_id": task.problem_id, "seed": seed, "attempt": attempt}
    try:
        if isinstance(model, FakeModel):
            text, p, c = fake_advocate_reply(n, seed), 900, 600
        else:
            text, p, c = model.complete(task, prompt, seed, advocate_schema(n), effort)
    except Exception as exc:  # noqa: BLE001 - one bad call must not end the run
        rec.update(call_failed=True, error=f"{type(exc).__name__}: {exc}"[:200], brief=None, parse_errors=["call failed"],
                   prompt_tokens=0, completion_tokens=0)
        if attempt < retries:
            rec["is_retry_source"] = True
            with LOCK:
                calls.append(rec)
            return advocate_call(model, task, prompt, n, lead_numbers, effort, seed + 50_021 * (attempt + 1), meta, calls,
                                 retries, attempt + 1)
    else:
        brief, errors = parse_advocate(text, n, lead_numbers)
        rec.update(call_failed=False, brief=brief, parse_errors=errors, prompt_tokens=p, completion_tokens=c,
                   completion_chars=len(text))
        if brief is None:
            rec["raw_text"] = text[:5000]
    with LOCK:
        calls.append(rec)
    return rec


def _tokens(recs: list[dict]) -> dict:
    return {"prompt": sum(r.get("prompt_tokens") or 0 for r in recs),
            "completion": sum(r.get("completion_tokens") or 0 for r in recs), "calls": len(recs)}


def run_board(model, task, posted: list[dict], seed_parts: tuple, meta: dict, effort: str, s, rules, calls: list,
              parallel: bool = False) -> dict:
    """parallel (A23, off by default): the 4 decider calls run at once; each call is the same as with parallel off."""
    lead, lead_slots = leading_answer(posted)
    order = list(range(len(posted)))
    random.Random(stable_seed("a22vis", *seed_parts)).shuffle(order)       # one shared order per board
    shown = [visible(posted[i]) for i in order]
    lead_numbers = sorted(order.index(slot) + 1 for slot in lead_slots)
    adv = advocate_call(model, task, render_advocate_prompt(task, shown, lead_numbers), len(posted), lead_numbers, effort,
                        stable_seed("a22adv", *seed_parts), {**meta, "role": "advocate", "slot": 0}, calls)
    brief = adv.get("brief")
    prompt = render_advocate_decider_prompt(task, shown, lead_numbers, brief, rules)
    decide = lambda j: one_call(model, task, prompt, deliberator_schema(task, s), effort, stable_seed("a22dec", *seed_parts, j),  # noqa: E731
                                {**meta, "role": "decider", "slot": j}, calls)
    if parallel:
        with ThreadPoolExecutor(N_DECIDERS) as ex:
            deciders = list(ex.map(decide, range(N_DECIDERS)))
    else:
        deciders = [decide(j) for j in range(N_DECIDERS)]
    truth = task.test_output
    grids = [d["grid"] for d in deciders]
    alt_slot = order[brief["alternative"] - 1] if brief and brief["alternative"] else None
    return {"lead_count": len(lead_slots), "lead_correct": lead is not None and lead == truth, "lead_slots": lead_slots,
            "order": order,
            "DA": {"board_correct": plurality_vote(grids)[0] == truth, "deciders_correct": [g == truth for g in grids],
                   "deciders_failed": [d["call_failed"] for d in deciders], "advocate_failed": adv["call_failed"],
                   "advocate_unreadable": not adv["call_failed"] and brief is None,
                   "alternative_slot": alt_slot,
                   "alternative_correct": None if alt_slot is None else bool(posted[alt_slot].get("exact")),
                   "case_chars": len(brief["case"]) if brief else 0,
                   "tokens": _tokens([adv] + deciders),
                   "tokens_by_role": {"advocate": _tokens([adv]), "decide": _tokens(deciders)}}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--part", choices=["planted", "curve"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=128, help="boards in flight, one model call each at a time")
    ap.add_argument("--limit", type=int, default=None, help="first N boards only (fake testing and the smoke test)")
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    if a.part == "planted":
        units, tasks = planted_boards(117001, ["A", "C"], 3, None, "docs/a17_data/rows.jsonl")
        parts = lambda u: (SEED, "planted", u["version"], u["problem_id"], u["k"], u["board"])  # noqa: E731
        metaf = lambda i, u: {"part": "planted", "unit": i, "version": u["version"], "k": u["k"], "board": u["board"]}  # noqa: E731
        keys = lambda u: {"version": u["version"], "k": u["k"], "board": u["board"]}  # noqa: E731
    else:
        units, tasks = curve_pools(None, "docs/a18_data/curve_rows.jsonl")
        parts = lambda u: (SEED, "curve", u["problem_id"], u["rep"])  # noqa: E731
        metaf = lambda i, u: {"part": "curve", "unit": i, "rep": u["rep"]}  # noqa: E731
        keys = lambda u: {"rep": u["rep"]}  # noqa: E731
    if a.limit:
        units = units[:a.limit]
    if a.mode == "live":
        load_env(ROOT)
    s = Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free")
    rules = _board_rules(s)
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, None)
    calls = DurableLog(out / "calls_partial.jsonl")
    rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()

    def tick():
        with LOCK:
            n, failed, done = len(calls), sum(c["call_failed"] for c in calls), len(rows_log)
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(units)} boards, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop():
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()
    print(f"A22 {a.part}: {len(units)} boards, mode {a.mode}", flush=True)

    def job(i):
        u = units[i]; task = tasks[u["problem_id"]]
        res = run_board(model, task, u["posted"], parts(u), metaf(i, u), a.effort, s, rules, calls)
        row = {"unit": i, "problem_id": u["problem_id"], "source": u["source"], **keys(u),
               "posted_exact": [q["exact"] for q in u["posted"]],
               "vote_correct": plurality_vote([q["grid"] for q in u["posted"]])[0] == task.test_output, **res}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(job, range(len(units))))
    stop.set(); tick()
    counted = [c for c in calls if not c.get("is_retry_source")]
    by_role = {r: [c for c in counted if c.get("role") == r] for r in ("advocate", "decider")}
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "part": a.part, "mode": a.mode, "boards": len(rows), "tasks": len({r["problem_id"] for r in rows}),
            "seed": SEED, "calls": len(counted), "calls_by_role": {r: len(v) for r, v in by_role.items()},
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "length_outs": length_outs,
            "advocate_unreadable": sum(1 for c in by_role["advocate"] if not c["call_failed"] and c.get("brief") is None),
            "advocate_named_alternative": sum(1 for r in rows if r["DA"]["alternative_slot"] is not None),
            "mean_tokens": {r: {"prompt": round(sum(c["prompt_tokens"] for c in v) / max(1, len(v))),
                                "completion": round(sum(c["completion_tokens"] for c in v) / max(1, len(v)))}
                            for r, v in by_role.items()},
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
