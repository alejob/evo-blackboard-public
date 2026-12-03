"""A49 check: D and R_CB recomputed from the raw records only, by code that shares nothing with the runner or the
analysis (not the rows, not the runner's vote or stop functions).

    python scripts/a49/recompute_d.py --runs runs/a49/luna runs/a49/haiku --analysis docs/a49_data/analysis.json \
        --out docs/a49_data/recompute_d.json

Inputs per run: launches.jsonl (t0 per pool), attempts.jsonl (each attempt's arm, slot or round, outcome and end) and
calls_partial.jsonl (each call's final answer and whether it was exact). Per pool:
  T_B     latest end over every deliberator attempt, minus t0
  board   the deliberators' final answers in slot order; the answer given most often wins, ties to the earliest slot;
          right if that answer was an exact one
  C at T_B  among C's rounds with a successful attempt, the latest whose successful attempt ended at or before T_B's
          instant; right if that round's answer was exact; no such round: wrong
  stop    the end of C's last successful attempt, minus t0
D = mean over pools of (board right - C at T_B right); R_CB = sum stop / sum T_B. Compared with the analysis (4 decimals)."""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]


def read(path: pathlib.Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def pools(launches: list[dict], attempts: list[dict], calls: list[dict]) -> dict:
    t0 = {(x["problem_id"], x["pool"]): x["t0_mono"] for x in launches}
    att = defaultdict(list)
    for x in attempts:
        att[(x["problem_id"], x["pool"])].append(x)
    final = defaultdict(dict)
    for c in calls:
        if c.get("is_retry_source"):
            continue
        key = (c["problem_id"], c["pool"])
        if c["phase"] == "half_all_prc":
            final[key][("D", c["slot"])] = c
        elif c["phase"] == "conversation":
            final[key][("C", c["turn"])] = c
    out = {}
    for key, xs in att.items():
        if key not in t0:
            continue
        judges = [x for x in xs if x["arm"] == "deliberator"]
        rounds = [x for x in xs if x["arm"] == "conversation" and x["ok"]]
        if not judges:
            continue
        tb = max(x["end_mono"] for x in judges)
        tally, first, exact = {}, {}, {}
        for s in range(5):
            c = final[key].get(("D", s))
            if c is None or c.get("call_failed") or c.get("grid") is None:
                continue
            g = json.dumps(c["grid"])
            tally[g] = tally.get(g, 0) + 1; first.setdefault(g, s); exact[g] = bool(c.get("exact"))
        if tally:
            top = max(tally.values())
            win = min((g for g in tally if tally[g] == top), key=lambda g: first[g])
            board = exact[win]
        else:
            board = False
        ends = {}
        for x in rounds:
            ends[x["turn"]] = x["end_mono"]
        by_tb = [t for t, e in ends.items() if e <= tb]
        c_right = bool(by_tb) and bool(final[key].get(("C", max(by_tb)), {}).get("exact"))
        stop = (max(ends.values()) if ends else max((x["end_mono"] for x in xs if x["arm"] == "conversation"), default=t0[key])) - t0[key]
        out[key] = {"board": board, "c_tb": c_right, "answered": bool(by_tb), "T_B": tb - t0[key], "stop": stop}
    return out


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
        p = pools(read(d / "launches.jsonl"), read(d / "attempts.jsonl"), read(d / "calls_partial.jsonl"))
        n = len(p)
        dd = sum(int(v["board"]) - int(v["c_tb"]) for v in p.values()) / n
        ans = [v for v in p.values() if v["answered"]]
        d_ex = sum(int(v["board"]) - int(v["c_tb"]) for v in ans) / max(1, len(ans))
        r = sum(v["stop"] for v in p.values()) / sum(v["T_B"] for v in p.values())
        mine = {"D": round(dd, 4), "D_excluding_no_answer": round(d_ex, 4), "R_CB": round(r, 4)}
        prim = analysis[model]["primary"]
        theirs = {"D": prim["D"]["mean"], "D_excluding_no_answer": (prim["D_excluding_no_answer"] or {}).get("mean"),
                  "R_CB": analysis[model]["secondary"]["R_CB_at_board_finish"]["mean"]}
        res[model] = {"pools": n, "board_acc": round(sum(v["board"] for v in p.values()) / n, 4),
                      "c_at_T_B_acc": round(sum(v["c_tb"] for v in p.values()) / n, 4), "pools_without_round_by_T_B": n - len(ans),
                      "recomputed": mine, "analysis": theirs,
                      "agree_to_4_decimals": all(theirs[k] is not None and abs(mine[k] - theirs[k]) < 1e-9 for k in mine)}
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
