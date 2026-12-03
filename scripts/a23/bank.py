"""A23 part 1: the outcome bank (registration: docs/exploratory_a23_advocate_evolution_2026-10-03.md).

Two more independent draws of the plain board and of the advocate board on every ARC-AGI-1 consensus board (A17's
planted boards where 3 or more of the 5 posted answers agree: 1,060 boards), so that each board has three draws of each
institution: draw 0 is A17's plain board and A22's advocate board, draws 1 and 2 are new (seed 123001). The replay
(analyze_a23.py) evolves populations on these outcomes.

  --mode fake   FakeModel (and fake advocate replies), no network;   --mode live   OpenRouter.
Logs, append-only and flushed record by record: calls_partial.jsonl, rows_partial.jsonl; at the end calls.jsonl,
rows.jsonl and summary.json."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a19.common import LOCK, ROOT, DurableLog, prepare_out
from scripts.a23.common import advocate_board, board_key, consensus_boards, plain_board
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel

SEED = 123001


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--draws", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--concurrency", type=int, default=128, help="board runs in flight, one model call each at a time")
    ap.add_argument("--limit", type=int, default=None, help="first N boards only (fake testing and the smoke test)")
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    right, wrong, tasks = consensus_boards()
    boards = sorted(right + wrong, key=board_key)
    if a.limit:
        boards = boards[:a.limit]
    wrong_keys = {board_key(b) for b in wrong}
    if a.mode == "live":
        load_env(ROOT)
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, None)
    calls = DurableLog(out / "calls_partial.jsonl")
    rows_log = DurableLog(out / "rows_partial.jsonl")
    jobs = [(b, d, inst) for b in boards for d in a.draws for inst in ("plain", "advocate")]
    t_start = time.time(); stop = threading.Event()

    def tick():
        with LOCK:
            n, failed, done = len(calls), sum(c["call_failed"] for c in calls), len(rows_log)
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(jobs)} board runs, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop():
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()
    print(f"A23 bank: {len(boards)} boards ({sum(board_key(b) in wrong_keys for b in boards)} with a wrong leader), "
          f"{len(jobs)} board runs, mode {a.mode}", flush=True)

    def job(x):
        b, d, inst = x
        k = board_key(b); task = tasks[b["problem_id"]]
        parts = (SEED, "bank", d, inst, *k)
        meta = {"part": "bank", "draw": d, "institution": inst, "version": b["version"], "k": b["k"], "board": b["board"]}
        fn = plain_board if inst == "plain" else advocate_board
        res = fn(model, task, b["posted"], parts, meta, a.effort, calls)
        row = {"version": b["version"], "problem_id": b["problem_id"], "k": b["k"], "board": b["board"],
               "lead_correct": k not in wrong_keys, "draw": d, "institution": inst, "board_correct": res["board_correct"],
               "failed_calls": res["failed"], "tokens": res["tokens"]}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(job, jobs))
    stop.set(); tick()
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "part": "bank", "mode": a.mode, "boards": len(boards), "board_runs": len(rows), "draws": a.draws,
            "seed": SEED, "calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted),
            "retried": len(calls) - len(counted), "length_outs": length_outs,
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
