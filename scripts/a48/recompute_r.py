"""A48 check: R_CB, R_BV and R_CV recomputed from the raw records only, by code that shares nothing with the runner or
the analysis (not the rows, not their T_V, T_B or T_C, not the runner's stop-rule function).

    python scripts/a48/recompute_r.py --runs runs/a48/luna runs/a48/haiku --analysis docs/a48_data/analysis.json \
        --out docs/a48_data/recompute_r.json

From launches.jsonl (each pool's launch instant t0, monotonic) and attempts.jsonl (each attempt's dispatch, end, arm,
slot or round, outcome and output tokens), per pool:
  voting        latest end over every solver attempt (failed ones and retries included) minus t0
  board         latest end over every deliberator attempt minus t0
  conversation  the budget is the output tokens of the successful attempts of solvers 0 to 4 and of the deliberators;
                walk the conversation's rounds in order, keeping the successful attempt of each, until a round has no
                successful attempt, 8 rounds have been kept, or the running output total reaches the budget; the end of
                the last kept round minus t0
R_CB = sum conversation / sum board; R_BV = sum board / sum voting; R_CV = sum conversation / sum voting. Compared with
the analysis (to 4 decimals)."""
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


def pool_times(launches: list[dict], attempts: list[dict]) -> dict:
    start = {(x["problem_id"], x["pool"]): x["t0_mono"] for x in launches}
    grouped = defaultdict(list)
    for x in attempts:
        grouped[(x["problem_id"], x["pool"])].append(x)
    times = {}
    for key, xs in grouped.items():
        if key not in start:
            continue
        t0 = start[key]
        voters = [x for x in xs if x["arm"] == "solver"]
        judges = [x for x in xs if x["arm"] == "deliberator"]
        rounds = [x for x in xs if x["arm"] == "conversation"]
        if not voters or not judges or not rounds:
            continue
        budget = sum(x["completion_tokens"] or 0 for x in voters if x["ok"] and x["slot"] < 5)
        budget += sum(x["completion_tokens"] or 0 for x in judges if x["ok"])
        good = {}
        for x in rounds:
            if x["ok"]:
                good[x["turn"]] = x
        kept_end, running = None, 0
        for n in range(1, 9):
            if n not in good:
                break
            kept_end = good[n]["end_mono"]; running += good[n]["completion_tokens"] or 0
            if running >= budget:
                break
        if kept_end is None:
            kept_end = max(x["end_mono"] for x in rounds)
        times[key] = (max(x["end_mono"] for x in voters) - t0, max(x["end_mono"] for x in judges) - t0, kept_end - t0)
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
        times = pool_times(read(d / "launches.jsonl"), read(d / "attempts.jsonl"))
        tv = sum(v[0] for v in times.values()); tb = sum(v[1] for v in times.values()); tc = sum(v[2] for v in times.values())
        mine = {"R_CB": round(tc / tb, 4), "R_BV": round(tb / tv, 4), "R_CV": round(tc / tv, 4)}
        theirs = {"R_CB": analysis[model]["primary"]["R_CB"]["mean"], "R_BV": analysis[model]["secondary"]["R_BV"]["mean"],
                  "R_CV": analysis[model]["secondary"]["R_CV"]["mean"]}
        res[model] = {"pools": len(times), "sum_T_V_s": round(tv, 3), "sum_T_B_s": round(tb, 3), "sum_T_C_s": round(tc, 3),
                      "recomputed": mine, "analysis": theirs, "agree_to_4_decimals": all(abs(mine[k] - theirs[k]) < 1e-9 for k in mine),
                      "share_T_C_longer_than_T_B": round(sum(v[2] > v[1] for v in times.values()) / max(1, len(times)), 4)}
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
