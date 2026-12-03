"""A19 shared pieces (draft registration: docs/exploratory_a19_tool_two_by_two_2026-10-03.md).

Cells (calls per board):
  S1  2 coders + 3 deciders (5): each coder writes one program per posted proposal; the box runs them; each decider
      sees every proposal with both coders' tool reports; the deciders' plurality is the board's answer.
  G1  3 generalists (6): each makes one coding call (the coder prompt), its programs run in the box, then the same
      agent makes one decide call seeing only its own tool report; the plurality of the 3 decisions is the answer.
Each worker thread takes one board (or pool) through its whole pipeline, so finished boards accumulate in order.

Logging, all append-only and flushed record by record (a crash or a stop rule loses nothing that finished):
  calls_partial.jsonl   every model call (coder calls carry the programs they returned), as A18's call logs;
  programs.jsonl        every program: its validator result, its box outcome per input (grids packed as digit rows
                        joined by '/'), and the verdict, so the analysis can recompute every verdict;
  rows_partial.jsonl    one row per finished board.
At the end calls.jsonl, rows.jsonl (board order) and summary.json are written, as in A18."""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random
import sys
import threading
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments import rule_runner
from evo_blackboard.experiments.group_structure import _board_rules, deliberator_schema
from evo_blackboard.experiments.rule_runner import CNV, check_program
from evo_blackboard.experiments.tool_roles import (coder_schema, parse_programs, render_coder_prompt,
                                                   render_generalist_decider_prompt, render_specialist_decider_prompt)
from scripts.group_structure_evolution import LOCK, FakeModel, one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
N_POSTED, N_CODERS, N_DECIDERS, N_GENERALISTS = 5, 2, 3, 3
PAIRS = ((0, 1), (0, 2), (1, 2))
CELLS = ("S1", "G1")
ABORT = threading.Event()


class RunAborted(RuntimeError):
    pass


class DurableLog(list):
    """A list of records that also appends each record to a JSONL file and flushes it. Callers append under LOCK
    (one_call does), so lines never interleave."""

    def __init__(self, path: pathlib.Path) -> None:
        super().__init__()
        self._f = open(path, "w")

    def append(self, rec: dict) -> None:   # type: ignore[override]
        super().append(rec)
        self._f.write(json.dumps(rec) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def visible(prop: dict) -> dict:
    """What a worker may see of a posted proposal: never its correctness."""
    return {"grid": prop.get("grid"), "rationale": prop.get("rationale"), "confidence": prop.get("confidence")}


def pack(grid) -> str | None:
    return None if grid is None else "/".join("".join(str(c) for c in row) for row in grid)


def unpack(s: str | None):
    return None if s is None else [[int(ch) for ch in row] for row in s.split("/")]


def prepare_out(root: pathlib.Path, out_arg: str) -> pathlib.Path:
    """Fail closed rather than overwrite a paid run's logs."""
    out = root / out_arg
    taken = [f for f in ("calls_partial.jsonl", "programs.jsonl", "rows_partial.jsonl", "rows.jsonl") if (out / f).exists()]
    if taken:
        raise SystemExit(f"{out} already holds {taken}; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    return out


def start_box(parallel: int) -> None:
    """Fail closed: no model call is made unless the box works on this machine."""
    rule_runner.set_parallel(parallel)
    try:
        rule_runner.self_check()
    except RuntimeError as e:
        raise SystemExit(f"refusing to run: {e}")


# ------------------------------------------------------------------------------------------------ boards and pools

def arc_tasks() -> tuple[dict, dict]:
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    return a1, a2


def planted_boards(seed: int, versions: list[str], boards_per: int, limit_tasks: int | None, a17_rows: str):
    """A17's boards exactly (rebuilt with A17's code and seed, as A18 did); every board's posted proposals must match
    A17's committed rows (sources, seeds and correctness), or the run refuses to start."""
    from scripts.a17.planted_board import CELLS as A17_CELLS, build_board, eligible, load_proposals
    src = {t: s for f, s in A17_CELLS for t in json.loads((ROOT / f"scripts/a10/{f}.json").read_text())["evolution_pool"]}
    a1, a2 = arc_tasks()
    tasks = {p: (a1 if s == "arc1" else a2)[p] for p, s in src.items()}
    ids = sorted(tasks)[:limit_tasks] if limit_tasks else sorted(tasks)
    props = load_proposals(set(ids))
    a17 = {(r["version"], r["problem_id"], r["k"], r["board"]): r for r in map(json.loads, open(ROOT / a17_rows))}
    boards = []
    for v in versions:
        for p in [p for p in ids if eligible(props[p], v)]:
            for k in range(N_POSTED + 1):
                for b in range(boards_per):
                    posted = build_board(props[p], v, k, random.Random(stable_seed("a17board", seed, v, p, k, b)))
                    ref = a17.get((v, p, k, b))
                    if (ref is None or ref["posted_from"] != [[q["source"], q["seed"]] for q in posted]
                            or ref["posted_exact"] != [q["exact"] for q in posted]):
                        raise SystemExit(f"board {(v, p, k, b)} does not match A17's committed rows; refusing to run")
                    boards.append({"version": v, "problem_id": p, "source": src[p], "k": k, "board": b,
                                   "posted": [{"grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"],
                                               "exact": q["exact"]} for q in posted]})
    return boards, tasks


def curve_pools(limit_pools: int | None, a18_rows: str):
    """A10's 10-agent curve pools, read exactly as A18 part 2 read them (its own loader); the pool set and every pool's
    posted correctness must match A18's committed rows, or the run refuses to start."""
    from scripts.a18.divided_curve import load_pools
    pools, src = load_pools()
    a18 = {(r["problem_id"], r["rep"]): r for r in map(json.loads, open(ROOT / a18_rows))}
    if set(a18) != set(pools):
        raise SystemExit(f"pools differ from A18's committed rows ({len(pools)} here, {len(a18)} there); refusing to run")
    keys = sorted(pools)[:limit_pools] if limit_pools else sorted(pools)
    for key in keys:
        if a18[key]["posted_exact"] != [q["exact"] for q in pools[key]] or a18[key]["source"] != src[key[0]]:
            raise SystemExit(f"pool {key} does not match A18's committed rows; refusing to run")
    a1, a2 = arc_tasks()
    tasks = {p: (a1 if src[p] == "arc1" else a2)[p] for p in {k[0] for k in keys}}
    units = [{"problem_id": pid, "rep": rep, "source": src[pid],
              "posted": [{"grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"], "exact": q["exact"]}
                         for q in pools[(pid, rep)]]} for pid, rep in keys]
    return units, tasks


# ------------------------------------------------------------------------------------------- fake coder (offline)

FAKE_HELPERS = ("D = '0123456789'\n"
                "def pack(g):\n    return '/'.join(''.join(D[c] for c in row) for row in g)\n"
                "def unpack(s):\n    return [[int(ch) for ch in row] for row in s.split('/')]\n")
FAKE_KINDS = (("fits", 300), ("fails", 250), ("identity", 140), ("crash", 100), ("rejected", 80), ("invalid", 70),
              ("missing", 58), ("timeout", 2))


def fake_program(kind: str, task, posted_grid) -> str:
    """Fixture programs that drive every verdict path: a lookup table that reproduces the posted answer and every
    example (FITS), the posted answer on the test input and identity elsewhere (FAILS), identity, a crash, an import
    the validator rejects, an invalid grid, an endless loop."""
    if kind in ("fits", "fails") and posted_grid is not None:
        table = {pack(task.test_input): pack(posted_grid)}
        if kind == "fits":
            table.update({pack(p.input): pack(p.output) for p in task.train_pairs})
            table[pack(task.test_input)] = pack(posted_grid)
        return (FAKE_HELPERS + f"TABLE = {table!r}\n"
                "def transform(grid):\n    key = pack(grid)\n"
                "    return unpack(TABLE[key]) if key in TABLE else [row[:] for row in grid]\n")
    return {"crash": "def transform(grid):\n    return grid[99][99]\n",
            "rejected": "import os\ndef transform(grid):\n    return grid\n",
            "invalid": "def transform(grid):\n    return [[10]]\n",
            "timeout": "def transform(grid):\n    while True:\n        pass\n"}.get(kind, "def transform(grid):\n    return [row[:] for row in grid]\n")


def fake_coder_reply(task, shown: list[dict], seed: int) -> str:
    rng = random.Random(seed)
    if rng.random() < 0.005:
        raise RuntimeError("fake transport failure")   # exercises the retry path
    if rng.random() < 0.01:
        return "not json at all"
    entries = []
    for i, prop in enumerate(shown, start=1):
        kind = rng.choices([k for k, _ in FAKE_KINDS], [w for _, w in FAKE_KINDS])[0]
        if kind != "missing":
            entries.append({"proposal": i, "code": fake_program(kind, task, prop.get("grid"))})
    return json.dumps({"programs": entries})


# ------------------------------------------------------------------------------------------------- calls and boxes

class BoxMonitor:
    """Counts box outcomes; aborts the run if the box itself (not the programs) keeps failing."""

    def __init__(self) -> None:
        self.status: collections.Counter = collections.Counter()
        self.verdicts: collections.Counter = collections.Counter()
        self.seconds = 0.0

    def record(self, cell: str, run: dict | None, check: dict) -> None:
        with LOCK:
            self.verdicts[(cell, check["verdict"])] += 1
            if run is None:
                return
            self.status[run["status"]] += 1
            self.seconds += run.get("seconds") or 0.0
            failures = sum(self.status[s] for s in rule_runner.BOX_FAILURES)
            if failures >= 20 and failures > 0.02 * sum(self.status.values()):
                ABORT.set()


MONITOR = BoxMonitor()


def _check_abort() -> None:
    if ABORT.is_set():
        raise RunAborted("the box is failing; run aborted (see programs.jsonl)")


def code_call(model, task, prompt: str, schema: dict, effort: str, seed: int, shown: list[dict], meta: dict,
              calls: list, retries: int = 1, attempt: int = 0) -> dict:
    """One coding call, with the same retry rule as one_call. Records the programs returned (or the raw text if the
    reply could not be read)."""
    _check_abort()
    rec = {**meta, "problem_id": task.problem_id, "seed": seed, "attempt": attempt}
    try:
        if isinstance(model, FakeModel):
            text, p, c = fake_coder_reply(task, shown, seed), 900, 1800
        else:
            text, p, c = model.complete(task, prompt, seed, schema, effort)
    except Exception as exc:  # noqa: BLE001 - one bad call must not end the run
        rec.update(call_failed=True, error=f"{type(exc).__name__}: {exc}"[:200], programs=None, parse_errors=["call failed"],
                   prompt_tokens=0, completion_tokens=0)
        if attempt < retries:
            rec["is_retry_source"] = True
            with LOCK:
                calls.append(rec)
            return code_call(model, task, prompt, schema, effort, seed + 50_021 * (attempt + 1), shown, meta, calls,
                             retries, attempt + 1)
    else:
        programs, errors = parse_programs(text, len(shown))
        rec.update(call_failed=False, programs={str(k): v for k, v in programs.items()} if programs else None,
                   parse_errors=errors, prompt_tokens=p, completion_tokens=c, completion_chars=len(text))
        if programs is None:
            rec["raw_text"] = text[:20000]
    with LOCK:
        calls.append(rec)
    return rec


def coder_job(model, task, posted: list[dict], cell: str, agent: int, role: str, seed_parts: tuple, effort: str,
              meta: dict, calls: list, programs: list, box_timeout: float) -> tuple[list, dict]:
    """One agent's coding call on one board: it sees the posted proposals in its own seeded order and writes one program
    per proposal; each program then runs in the box and is judged against that proposal. Returns (one check per board
    slot, the call record)."""
    order = list(range(len(posted)))
    random.Random(stable_seed("a19codevis", *seed_parts, cell, agent)).shuffle(order)
    shown = [visible(posted[i]) for i in order]
    rec = code_call(model, task, render_coder_prompt(task, shown), coder_schema(len(shown)), effort,
                    stable_seed("a19code", *seed_parts, cell, agent), shown, {**meta, "cell": cell, "role": role, "slot": agent},
                    calls)
    checks: list = [None] * len(posted)
    for shown_i, slot in enumerate(order, start=1):
        code = (rec.get("programs") or {}).get(str(shown_i))
        run, check = check_program(code, task.train_pairs, task.test_input, posted[slot]["grid"], box_timeout)
        MONITOR.record(cell, run, check)
        prog = {**meta, "cell": cell, "role": role, "agent": agent, "slot": slot, "shown_as": shown_i,
                "problem_id": task.problem_id, "posted_exact": bool(posted[slot].get("exact")),
                "code_chars": len(code) if code else 0,
                "code_sha": hashlib.sha256(code.encode()).hexdigest()[:16] if code else None,
                "verdict": check["verdict"], "reason": check["reason"], "reproduces_posted": check["reproduces_posted"],
                "examples": check["examples"], "constant_output": check["constant_output"],
                "status": run["status"] if run else None}
        if run is not None:
            prog.update(validator_errors=run["validator_errors"], error=run["error"], seconds=run["seconds"],
                        peak_mb=run["peak_mb"], outputs=[{"ok": o["ok"], "grid": pack(o["grid"]), "error": o["error"]}
                                                         for o in run["outputs"]])
        with LOCK:
            programs.append(prog)
        checks[slot] = check
    _check_abort()
    return checks, rec


def _decide(model, task, prompt: str, s, effort: str, seed: int, meta: dict, calls: list) -> dict:
    _check_abort()
    return one_call(model, task, prompt, deliberator_schema(task, s), effort, seed, meta, calls)


def run_unit(model, task, unit: dict, cells: list[str], s, seed_parts: tuple, meta: dict, effort: str, calls: list,
             programs: list, box_timeout: float) -> dict:
    """Everything one board needs, in order: S1 (2 coding calls, the box, 3 decider calls), then G1 (3 x coding call,
    box, decide call). Returns the call records and checks per cell."""
    posted = unit["posted"]
    rules = _board_rules(s)
    out: dict[str, Any] = {}
    if "S1" in cells:
        coded = [coder_job(model, task, posted, "S1", c, "coder", seed_parts, effort, meta, calls, programs, box_timeout)
                 for c in range(N_CODERS)]
        reports = [[coded[c][0][slot] for c in range(N_CODERS)] for slot in range(len(posted))]
        deciders = []
        for j in range(N_DECIDERS):
            order = list(range(len(posted)))
            random.Random(stable_seed("a19decvis", *seed_parts, "S1", j)).shuffle(order)
            prompt = render_specialist_decider_prompt(task, [visible(posted[i]) for i in order], [reports[i] for i in order], rules)
            deciders.append(_decide(model, task, prompt, s, effort, stable_seed("a19dec", *seed_parts, "S1", j),
                                    {**meta, "cell": "S1", "role": "decider", "slot": j}, calls))
        out["S1"] = {"coders": [c[1] for c in coded], "checks": reports, "deciders": deciders}
    if "G1" in cells:
        coded, decides = [], []
        for g in range(N_GENERALISTS):
            checks, rec = coder_job(model, task, posted, "G1", g, "generalist_code", seed_parts, effort, meta, calls,
                                    programs, box_timeout)
            order = list(range(len(posted)))
            random.Random(stable_seed("a19decvis", *seed_parts, "G1", g)).shuffle(order)
            prompt = render_generalist_decider_prompt(task, [visible(posted[i]) for i in order], [checks[i] for i in order], rules)
            decides.append(_decide(model, task, prompt, s, effort, stable_seed("a19dec", *seed_parts, "G1", g),
                                   {**meta, "cell": "G1", "role": "generalist_decide", "slot": g}, calls))
            coded.append((checks, rec))
        out["G1"] = {"coders": [c[1] for c in coded],
                     "checks": [[coded[g][0][slot] for g in range(N_GENERALISTS)] for slot in range(len(posted))],
                     "deciders": decides}
    return out


def _tokens(recs: list[dict]) -> dict:
    return {"prompt": sum(r.get("prompt_tokens") or 0 for r in recs),
            "completion": sum(r.get("completion_tokens") or 0 for r in recs), "calls": len(recs)}


def cell_rows(res: dict, truth) -> dict:
    """Per cell: the board's answer (plurality of its deciders), each decider, the verdicts and fidelity per slot, and
    the cell's tokens on this board (final attempts; failed attempts carry no tokens)."""
    rows = {}
    for cell, r in res.items():
        grids = [d["grid"] for d in r["deciders"]]
        row = {"board_correct": plurality_vote(grids)[0] == truth, "deciders_correct": [g == truth for g in grids],
               "deciders_failed": [d["call_failed"] for d in r["deciders"]],
               "coders_failed": [c["call_failed"] for c in r["coders"]],
               "coders_unreadable": [not c["call_failed"] and not c.get("programs") for c in r["coders"]],
               "verdicts": [[(chk or {}).get("verdict", CNV) for chk in slot] for slot in r["checks"]],
               "fidelity": [[(chk or {}).get("reproduces_posted") for chk in slot] for slot in r["checks"]],
               "tokens": _tokens(r["coders"] + r["deciders"]),
               "tokens_by_role": {"code": _tokens(r["coders"]), "decide": _tokens(r["deciders"])}}
        if cell == "G1":
            row["pairs_correct"] = [plurality_vote([grids[x], grids[y]])[0] == truth for x, y in PAIRS]
        rows[cell] = row
    return rows


# --------------------------------------------------------------------------------------------- the run as a whole

def ticker(out: pathlib.Path, calls: list, programs: list, stop: threading.Event, t_start: float) -> None:
    def tick():
        with LOCK:
            n, failed, progs = len(calls), sum(c["call_failed"] for c in calls), len(programs)
            status = dict(MONITOR.status)
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {progs} programs boxed {status}, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop():
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()
    return tick


def summarize(calls: list, programs: list, a, extra: dict, t_start: float) -> dict:
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = (sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in
            + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out)
    coders = [c for c in counted if c.get("role") in ("coder", "generalist_code")]
    roles = collections.Counter(f"{c.get('cell')}/{c.get('role')}" for c in counted)
    verdicts: dict = {}
    for (cell, v), n in sorted(MONITOR.verdicts.items()):
        verdicts.setdefault(cell, {})[v] = n
    return {"model": a.model, **extra, "cells": a.cells, "seed": a.seed, "calls": len(counted), "calls_by_role": dict(roles),
            "coder_unreadable": sum(1 for c in coders if not c["call_failed"] and not c.get("programs")),
            "coder_incomplete": sum(1 for c in coders if c.get("programs") and len(c["programs"]) < N_POSTED),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "length_outs": length_outs, "programs": len(programs), "box_status": dict(MONITOR.status),
            "verdicts": verdicts, "box_seconds": round(MONITOR.seconds, 1),
            "box_peak_mb_max": max((p.get("peak_mb") or 0 for p in programs), default=0),
            "box_timeout_s": a.box_timeout, "box_parallel": a.box_parallel,
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}


def add_common_args(ap) -> None:
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--cells", nargs="+", choices=list(CELLS), default=list(CELLS))
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=128, help="boards in flight, one model call each at a time")
    ap.add_argument("--box-parallel", type=int, default=rule_runner.DEFAULT_PARALLEL, help="programs running at once (default 8)")
    ap.add_argument("--box-timeout", type=float, default=rule_runner.DEFAULT_TIMEOUT_S, help="seconds per program (default 6)")
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
