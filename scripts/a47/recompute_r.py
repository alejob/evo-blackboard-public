"""A47 check: the primary R recomputed from the raw records only, by code that shares nothing with the runner or the
analysis (not the rows, not their T_G and T_C).

    python scripts/a47/recompute_r.py --runs runs/a47/luna runs/a47/haiku --analysis docs/a47_data/analysis.json \
        --out docs/a47_data/recompute_r.json

From launches.jsonl (each board's launch instant t0, monotonic) and attempts.jsonl (each attempt's dispatch and end,
monotonic), per board:
  group         latest end over every G attempt (failed ones and retries included) minus t0
  conversation  the last C turn with a successful attempt: that attempt's end, minus the dispatch of C's first attempt
R = sum of the conversation times / sum of the group times. Compared with the analysis's R (to 4 decimals)."""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]


def read(path: pathlib.Path) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def board_times(launches: list[dict], attempts: list[dict]) -> dict:
    t0 = {(x["problem_id"], str(x["board"])): x["t0_mono"] for x in launches}
    grouped = defaultdict(list)
    for x in attempts:
        grouped[(x["problem_id"], str(x["board"]))].append(x)
    times = {}
    for b, xs in grouped.items():
        if b not in t0:
            continue
        g_end = [x["end_mono"] for x in xs if x["arm"] == "G"]
        conv = [x for x in xs if x["arm"] == "C"]
        if not g_end or not conv:
            continue
        start = min(x["dispatch_mono"] for x in conv)
        good_turns = sorted({x["turn"] for x in conv if x["ok"]})
        if good_turns:
            stop = max(x["end_mono"] for x in conv if x["ok"] and x["turn"] == good_turns[-1])
        else:
            stop = max(x["end_mono"] for x in conv)
        times[b] = (max(g_end) - t0[b], stop - start)
    return times


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    analysis = json.loads((ROOT / a.analysis).read_text())
    res = {}
    for run in a.runs:
        d = ROOT / run
        model = json.loads((d / "summary.json").read_text())["model_set"]
        times = board_times(read(d / "launches.jsonl"), read(d / "attempts.jsonl"))
        tg = sum(v[0] for v in times.values()); tc = sum(v[1] for v in times.values())
        r = tc / tg
        reported = analysis[model]["primary"]["R_seconds"]["mean"]
        res[model] = {"boards": len(times), "sum_T_G_s": round(tg, 3), "sum_T_C_s": round(tc, 3), "R_recomputed": round(r, 4),
                      "R_analysis": reported, "agree_to_4_decimals": abs(round(r, 4) - reported) < 1e-9,
                      "share_T_C_longer": round(sum(v[1] > v[0] for v in times.values()) / max(1, len(times)), 4)}
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
