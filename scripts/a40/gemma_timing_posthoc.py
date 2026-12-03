"""Post hoc: how long the board's judging step and the sequential chain take, on A40's Gemma boards (no new calls).

    python scripts/a40/gemma_timing_posthoc.py --csv docs/a40_data/gemma_call_timing.csv \
        --out docs/a40_data/gemma_timing_posthoc.json

Input: Alejandro's per-call export (PR #57): 592 boards, five judges (slots 0-4) and four reviewers (slots 1-4) each;
judge 0 is also the chain's first verdict. The measures are the ones proposed on 2 November, before the export
existed, and restated in its README:
  board  the slowest of the five judges' durations (the judges run at once, so the step lasts as long as the slowest)
  chain  judge 0's duration plus reviewers 1-4 (each reviewer needs the verdict before it)
R = sum of chain times / sum of board times, with a 95% interval from 4,000 bootstrap draws clustered on ARC task.
The same ratio is computed from completion tokens (slowest judge's against the chain's total), which removes the
load the run was under. Durations come from a run that shared GPUs with other boards, so they are not a race."""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import statistics
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED, DRAWS = 20261026, 4000
JUDGES, REVIEWERS = range(5), range(1, 5)


def boards(path: pathlib.Path) -> list[dict]:
    calls = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            calls[(r["problem_id"], int(r["board"]))][(r["role"], int(r["slot"]))] = {
                "dur": float(r["duration_seconds"]), "out": int(r["completion_tokens"]),
                "start": float(r["started_unix"]), "end": float(r["received_unix"])}
    out = []
    for (pid, b), c in sorted(calls.items()):
        js = [c[("judge", i)] for i in JUDGES]
        chain = [c[("judge", 0)]] + [c[("reviewer", i)] for i in REVIEWERS]
        out.append({"task": pid[:8], "problem_id": pid, "board": b,
                    "board_s": max(j["dur"] for j in js), "chain_s": sum(x["dur"] for x in chain),
                    "board_tok": max(j["out"] for j in js), "chain_tok": sum(x["out"] for x in chain),
                    "board_work_tok": sum(j["out"] for j in js),
                    # clock spans as run, waits included: first judge sent to last judge back; judge 0 sent to reviewer 4 back
                    "board_span": max(j["end"] for j in js) - min(j["start"] for j in js),
                    "chain_span": c[("reviewer", 4)]["end"] - c[("judge", 0)]["start"]})
    return out


def ratio(rows: list[dict], num: str, den: str) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append((r[num], r[den]))
    tasks = sorted(by); rng = random.Random(SEED); est = []
    for _ in range(DRAWS):
        pick = [x for _ in tasks for x in by[tasks[rng.randrange(len(tasks))]]]
        est.append(sum(n for n, _ in pick) / sum(d for _, d in pick))
    est.sort()
    point = sum(r[num] for r in rows) / sum(r[den] for r in rows)
    per = [r[num] / r[den] for r in rows]
    return {"ratio_of_sums": round(point, 3), "ci95": [round(est[int(0.025 * DRAWS)], 3), round(est[int(0.975 * DRAWS) - 1], 3)],
            "median_per_board": round(statistics.median(per), 3), "boards_chain_slower": sum(p > 1 for p in per)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "docs/a40_data/gemma_call_timing.csv"))
    ap.add_argument("--out", default=str(ROOT / "docs/a40_data/gemma_timing_posthoc.json"))
    a = ap.parse_args()
    rows = boards(pathlib.Path(a.csv))
    mean = lambda k: round(statistics.mean(r[k] for r in rows), 1)  # noqa: E731
    median = lambda k: round(statistics.median(r[k] for r in rows), 1)  # noqa: E731
    out = {"boards": len(rows), "problems": len({r["problem_id"] for r in rows}), "tasks": len({r["task"] for r in rows}),
           "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "ARC task (8-character id)"},
           "seconds": {"board_mean": mean("board_s"), "chain_mean": mean("chain_s"),
                       "board_median": median("board_s"), "chain_median": median("chain_s")},
           "R_seconds": ratio(rows, "chain_s", "board_s"),
           "R_tokens": ratio(rows, "chain_tok", "board_tok"),
           "tokens": {"board_slowest_judge_mean": mean("board_tok"), "chain_total_mean": mean("chain_tok"),
                      "board_all_judges_mean": mean("board_work_tok")},
           "R_clock_span_as_run": ratio(rows, "chain_span", "board_span")}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
