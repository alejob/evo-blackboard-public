"""A21: A19's specialists' deciders again, on the same boards, programs and tool reports, with a calibrated report
(registration: docs/exploratory_a21_calibrated_report_2026-10-03.md).

Only the decider calls are redrawn. Everything a decider sees is rebuilt exactly as A19 showed it, except one paragraph:
  - the board's posted proposals, with A19's own builders (A17's boards; A10's curve pools as A18 read them);
  - both coders' tool reports, re-judged from A19's logged program outputs with A19's judge, and required to match A19's
    logged verdicts, reasons, fidelity and example results, and the verdicts in A19's rows; the run refuses to start on
    any mismatch;
  - each decider's proposal order, from A19's seed;
  - the paragraph that explains the verdicts: A19's TOOL_RULE_TEXT is replaced by calibrated_rule_text() with the rates
    measured on the OTHER part of A19, for the same benchmark (CALIBRATION, recomputed from A19's rows at start).
Call seeds are new ("a21dec"). The board's answer is the plurality of its 3 deciders, as in A19.

  --part planted   A19 part 1's 2,286 boards, shown part 2's rates
  --part curve     A19 part 2's 474 pools, shown part 1 version A's rates
  --mode fake      FakeModel deciders, no network;   --mode live   OpenRouter (key from .env), one retry per call.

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
from evo_blackboard.experiments.group_structure import _board_rules, deliberator_schema
from evo_blackboard.experiments.rule_runner import judge
from evo_blackboard.experiments.tool_roles import calibrated_rule_text, render_specialist_decider_prompt
from scripts.a12.curve_n import Sized
from scripts.a19.common import (LOCK, N_CODERS, N_DECIDERS, ROOT, DurableLog, curve_pools, planted_boards, prepare_out,
                                unpack, visible)
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, stable_seed

VERDICTS = ("FITS", "FAILS", "COULD NOT VERIFY")
A19_SEEDS = {"planted": 117001, "curve": 119002}
A19_RUNS = {"planted": "runs/a19/planted", "curve": "runs/a19/curve"}
A19_ROWS = {"planted": "docs/a19_data/planted_rows.jsonl", "curve": "docs/a19_data/curve_rows.jsonl"}
# verdict -> (percent of S1's programs on correct proposals, percent on wrong proposals), rounded half up; fixed at
# registration and recomputed from A19's committed rows at start (measured_calibration)
CALIBRATION = {
    "planted": {   # shown on part 1's boards: measured on A19 part 2 (the curve), same benchmark
        "arc1": {"FITS": (79, 3), "FAILS": (9, 22), "COULD NOT VERIFY": (11, 75)},
        "arc2": {"FITS": (42, 2), "FAILS": (27, 21), "COULD NOT VERIFY": (32, 77)},
    },
    "curve": {     # shown on part 2's pools: measured on A19 part 1, version A (natural wrong answers), same benchmark
        "arc1": {"FITS": (59, 4), "FAILS": (22, 26), "COULD NOT VERIFY": (19, 70)},
        "arc2": {"FITS": (29, 4), "FAILS": (21, 18), "COULD NOT VERIFY": (50, 78)},
    },
}


class MismatchError(SystemExit):
    pass


def _rates(rows_path: pathlib.Path, keep) -> dict:
    counts: dict = {}
    for r in map(json.loads, open(rows_path)):
        if keep(r):
            for slot, ex in enumerate(r["posted_exact"]):
                for v in r["S1"]["verdicts"][slot]:
                    c = counts.setdefault(r["source"], {})
                    c[(ex, v)] = c.get((ex, v), 0) + 1
    out = {}
    for src, c in counts.items():
        n = {ex: sum(x for (e, _), x in c.items() if e == ex) for ex in (True, False)}
        out[src] = {v: tuple(int(100 * c.get((ex, v), 0) / n[ex] + 0.5) for ex in (True, False)) for v in VERDICTS}
    return out


def measured_calibration(root: pathlib.Path = ROOT) -> dict:
    """CALIBRATION recomputed from A19's committed rows: part 1's boards get the curve's rates, the curve's pools get
    part 1 version A's."""
    return {"planted": _rates(root / A19_ROWS["curve"], lambda r: True),
            "curve": _rates(root / A19_ROWS["planted"], lambda r: r["version"] == "A")}


def _norm(x):
    return json.loads(json.dumps(x))


def rebuild_check(prog: dict, task, posted_grid) -> dict:
    """A19's check for one program on one proposal, re-judged from the logged outputs; must equal the logged one."""
    expected = [p.output for p in task.train_pairs]
    if prog.get("status") is None:   # A19's check_program: no program first, then an unreadable proposal
        check = judge(None, posted_grid, expected,
                      no_program_reason="the proposal is unreadable" if prog.get("code_sha") and posted_grid is None else None)
    else:
        run = {"status": prog["status"],
               "outputs": [{"ok": o["ok"], "grid": unpack(o["grid"]), "error": o["error"]} for o in prog["outputs"]]}
        check = judge(run, posted_grid, expected)
    for f in ("verdict", "reason", "reproduces_posted", "examples", "constant_output"):
        if _norm(check[f]) != prog[f]:
            raise MismatchError(f"rebuilt check differs from A19's log at {f} (unit {prog['unit']}, coder {prog['agent']}, "
                                f"slot {prog['slot']}); refusing to run")
    return check


def load_units(part: str, limit: int | None):
    """A19's units for this part, in A19's order, with their seed parts and meta; each must match A19's row."""
    rows = [json.loads(line) for line in open(ROOT / A19_RUNS[part] / "rows.jsonl")]
    seed = A19_SEEDS[part]
    if json.loads((ROOT / A19_RUNS[part] / "summary.json").read_text())["seed"] != seed:
        raise SystemExit("A19's summary carries a different seed; refusing to run")
    if part == "planted":
        units, tasks = planted_boards(seed, ["A", "C"], 3, None, "docs/a17_data/rows.jsonl")
        keyf = lambda u: (u["version"], u["problem_id"], u["k"], u["board"])  # noqa: E731
        parts = lambda u: (seed, "planted", u["version"], u["problem_id"], u["k"], u["board"])  # noqa: E731
        metaf = lambda i, u: {"part": "planted", "unit": i, "version": u["version"], "k": u["k"], "board": u["board"]}  # noqa: E731
    else:
        units, tasks = curve_pools(None, "docs/a18_data/curve_rows.jsonl")
        keyf = lambda u: (u["problem_id"], u["rep"])  # noqa: E731
        parts = lambda u: (seed, "curve", u["problem_id"], u["rep"])  # noqa: E731
        metaf = lambda i, u: {"part": "curve", "unit": i, "rep": u["rep"]}  # noqa: E731
    if len(rows) != len(units):
        raise SystemExit(f"A19 has {len(rows)} rows for {part}, the builders give {len(units)}; refusing to run")
    for i, (u, r) in enumerate(zip(units, rows)):
        if r["unit"] != i or keyf(r) != keyf(u) or r["posted_exact"] != [q["exact"] for q in u["posted"]]:
            raise SystemExit(f"unit {i} differs from A19's row; refusing to run")
    n = limit if limit else len(units)
    return [(i, units[i], rows[i], parts(units[i]), metaf(i, units[i])) for i in range(n)], tasks


def build_reports(part: str, units: list, tasks: dict) -> dict:
    """reports[unit][slot][coder] for every unit, re-judged and checked against A19's programs log and rows."""
    want = {i for i, *_ in units}
    progs: dict = {}
    with open(ROOT / A19_RUNS[part] / "programs.jsonl") as f:
        for line in f:
            p = json.loads(line)
            if p.get("cell") == "S1" and p["unit"] in want:
                k = (p["unit"], p["agent"], p["slot"])
                if k in progs:
                    raise SystemExit(f"duplicate A19 program record {k}; refusing to run")
                progs[k] = p
    reports = {}
    for i, u, row, _, _ in units:
        task = tasks[u["problem_id"]]
        rep = []
        for slot, q in enumerate(u["posted"]):
            checks = []
            for c in range(N_CODERS):
                p = progs.get((i, c, slot))
                if p is None:
                    raise SystemExit(f"A19 has no S1 program record for unit {i}, coder {c}, slot {slot}; refusing to run")
                checks.append(rebuild_check(p, task, q["grid"]))
            if [chk["verdict"] for chk in checks] != row["S1"]["verdicts"][slot]:
                raise SystemExit(f"rebuilt verdicts differ from A19's row at unit {i}, slot {slot}; refusing to run")
            rep.append(checks)
        reports[i] = rep
    return reports


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--part", choices=["planted", "curve"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=128, help="units in flight, one model call each at a time")
    ap.add_argument("--limit", type=int, default=None, help="first N units only (fake testing and the smoke test)")
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    if measured_calibration() != {p: {s: {v: tuple(x) for v, x in d.items()} for s, d in c.items()} for p, c in CALIBRATION.items()}:
        raise SystemExit("CALIBRATION differs from the rates recomputed from A19's rows; refusing to run")
    units, tasks = load_units(a.part, a.limit)
    reports = build_reports(a.part, units, tasks)
    texts = {src: calibrated_rule_text(r) for src, r in CALIBRATION[a.part].items()}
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
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(units)} units, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop():
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()
    print(f"A21 {a.part}: {len(units)} units, every A19 check rebuilt and matched, mode {a.mode}", flush=True)

    def job(x):
        i, u, a19row, seed_parts, meta = x
        task = tasks[u["problem_id"]]; posted = u["posted"]; rep = reports[i]
        deciders = []
        for j in range(N_DECIDERS):
            order = list(range(len(posted)))
            random.Random(stable_seed("a19decvis", *seed_parts, "S1", j)).shuffle(order)   # A19's order
            prompt = render_specialist_decider_prompt(task, [visible(posted[o]) for o in order], [rep[o] for o in order],
                                                      rules, rule_text=texts[u["source"]])
            deciders.append(one_call(model, task, prompt, deliberator_schema(task, s), a.effort,
                                     stable_seed("a21dec", *seed_parts, "S1", j),
                                     {**meta, "cell": "S1cal", "role": "decider", "slot": j}, calls))
        truth = task.test_output
        grids = [d["grid"] for d in deciders]
        keys = ({"version": u["version"], "k": u["k"], "board": u["board"]} if a.part == "planted" else {"rep": u["rep"]})
        row = {"unit": i, "problem_id": u["problem_id"], "source": u["source"], **keys,
               "posted_exact": [q["exact"] for q in posted], "vote_correct": a19row["vote_correct"],
               "S1cal": {"board_correct": plurality_vote(grids)[0] == truth, "deciders_correct": [g == truth for g in grids],
                         "deciders_failed": [d["call_failed"] for d in deciders],
                         "tokens": {"prompt": sum(d.get("prompt_tokens") or 0 for d in deciders),
                                    "completion": sum(d.get("completion_tokens") or 0 for d in deciders),
                                    "calls": len(deciders)}}}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(job, units))
    stop.set(); tick()
    counted = [c for c in calls if not c.get("is_retry_source")]
    ok = [c for c in counted if not c["call_failed"]]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "part": a.part, "mode": a.mode, "units": len(rows), "tasks": len({r["problem_id"] for r in rows}),
            "a19_seed": A19_SEEDS[a.part], "calibration_shown": CALIBRATION[a.part], "calls": len(counted),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "length_outs": length_outs,
            "mean_prompt_tokens": round(sum(c["prompt_tokens"] for c in ok) / max(1, len(ok))),
            "mean_completion_tokens": round(sum(c["completion_tokens"] for c in ok) / max(1, len(ok))),
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
