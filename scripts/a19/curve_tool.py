"""A19 part 2: the tool on the 10-agent reward curve (draft registration: docs/exploratory_a19_tool_two_by_two_2026-10-03.md).

For every pool of Luna 6's 10-agent curve (A10: 158 tasks x 3 pools), the posted proposals are the pool's first five,
read from A10's call logs with A18's own loader and checked against A18's committed rows. The pool's other five calls
(six for G1) become:
  S1  2 coders + 3 deciders (5 calls);
  G1  3 generalists, each a coding call then a decide call on its own tool report (6 calls).
Voting among 10 and the plain board (5 + 5, reasons and confidence) come from A10's rows, and the divided board (S0)
from A18's, for the same pools (scripts/a19/analyze_a19.py)."""
from __future__ import annotations
import argparse, json, pathlib, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments import rule_runner
from scripts.a12.curve_n import Sized
from scripts.a19.common import (LOCK, ROOT, DurableLog, add_common_args, cell_rows, curve_pools, prepare_out, run_unit,
                                start_box, summarize, ticker)
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--limit-pools", type=int, default=None, help="first N pools only (fake testing and smoke tests)")
    ap.add_argument("--a18-rows", default="docs/a18_data/curve_rows.jsonl")
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    start_box(a.box_parallel)
    rule_runner.install_stop_handlers()   # a stop rule's SIGTERM kills every running box first
    if a.mode == "live":
        load_env(ROOT)
    units, tasks = curve_pools(a.limit_pools, a.a18_rows)
    s = Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free")
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, None)
    calls = DurableLog(out / "calls_partial.jsonl")
    programs = DurableLog(out / "programs.jsonl")
    rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()
    tick = ticker(out, calls, programs, stop, t_start)
    print(f"A19 part 2: {len(units)} pools, cells {a.cells}, mode {a.mode}", flush=True)

    def job(i):
        u = units[i]; task = tasks[u["problem_id"]]
        meta = {"part": "curve", "unit": i, "rep": u["rep"]}
        res = run_unit(model, task, u, a.cells, s, (a.seed, "curve", u["problem_id"], u["rep"]), meta, a.effort, calls,
                       programs, a.box_timeout)
        truth = task.test_output
        row = {"unit": i, "problem_id": u["problem_id"], "rep": u["rep"], "source": u["source"],
               "posted_exact": [q["exact"] for q in u["posted"]],
               "vote_correct": plurality_vote([q["grid"] for q in u["posted"]])[0] == truth, **cell_rows(res, truth)}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(job, range(len(units))))
    stop.set(); tick()
    summ = summarize(calls, programs, a, {"part": "curve", "pools": len(rows), "tasks": len({r["problem_id"] for r in rows})},
                     t_start)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, programs, rows_log):
        log.close()


if __name__ == "__main__":
    main()
