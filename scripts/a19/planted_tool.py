"""A19 part 1: the tool on A17's planted boards (draft registration: docs/exploratory_a19_tool_two_by_two_2026-10-03.md).

The boards are A17's exactly (same tasks, versions, k, seeds and posted proposals; rebuilt with A17's code and seed and
checked against A17's committed rows, as A18 did). Cells, per board:
  S1  2 coders + 3 deciders (5 calls): the specialists with the tool;
  G1  3 generalists, each a coding call then a decide call on its own tool report (6 calls).
G0 (A17's 5 deliberators) and S0 (A18's 2 refuters + 3 deciders) were measured on the same boards and are compared in
scripts/a19/analyze_a19.py.

  --mode fake   offline: fixture programs from the coders (every verdict path) and FakeModel's deciders; the box runs
                the fixture programs for real. No network.
  --mode live   OpenRouter (key from .env); transport failures retried once and flagged, as in A18."""
from __future__ import annotations
import argparse, json, pathlib, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments import rule_runner
from scripts.a12.curve_n import Sized
from scripts.a19.common import (LOCK, ROOT, DurableLog, add_common_args, cell_rows, planted_boards, prepare_out, run_unit,
                                start_box, summarize, ticker)
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel


def main() -> None:
    ap = argparse.ArgumentParser()
    add_common_args(ap)
    ap.add_argument("--versions", nargs="+", choices=["A", "C"], default=["A", "C"])
    ap.add_argument("--boards", type=int, default=3)
    ap.add_argument("--seed", type=int, default=117001, help="A17's seed, so the boards are A17's boards")
    ap.add_argument("--limit-tasks", type=int, default=None, help="first N tasks only (fake testing and smoke tests)")
    ap.add_argument("--a17-rows", default="docs/a17_data/rows.jsonl")
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    start_box(a.box_parallel)
    rule_runner.install_stop_handlers()   # a stop rule's SIGTERM kills every running box first
    if a.mode == "live":
        load_env(ROOT)
    boards, tasks = planted_boards(a.seed, a.versions, a.boards, a.limit_tasks, a.a17_rows)
    s = Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free")
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, None)
    calls = DurableLog(out / "calls_partial.jsonl")
    programs = DurableLog(out / "programs.jsonl")
    rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()
    tick = ticker(out, calls, programs, stop, t_start)
    print(f"A19 part 1: {len(boards)} boards, cells {a.cells}, mode {a.mode}", flush=True)

    def job(i):
        bd = boards[i]; task = tasks[bd["problem_id"]]
        meta = {"part": "planted", "unit": i, "version": bd["version"], "k": bd["k"], "board": bd["board"]}
        res = run_unit(model, task, bd, a.cells, s, (a.seed, "planted", bd["version"], bd["problem_id"], bd["k"], bd["board"]),
                       meta, a.effort, calls, programs, a.box_timeout)
        truth = task.test_output
        row = {"unit": i, "version": bd["version"], "problem_id": bd["problem_id"], "source": bd["source"], "k": bd["k"],
               "board": bd["board"], "posted_exact": [q["exact"] for q in bd["posted"]],
               "vote_correct": plurality_vote([q["grid"] for q in bd["posted"]])[0] == truth, **cell_rows(res, truth)}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(job, range(len(boards))))
    stop.set(); tick()
    for r in rows:
        assert sum(r["posted_exact"]) == r["k"]
    summ = summarize(calls, programs, a, {"part": "planted", "versions": a.versions, "boards": len(rows),
                                          "tasks": len({r["problem_id"] for r in rows})}, t_start)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, programs, rows_log):
        log.close()


if __name__ == "__main__":
    main()
