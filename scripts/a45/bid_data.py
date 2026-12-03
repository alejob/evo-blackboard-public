"""A45 bid-gene replay, data (offline, no calls; 27 October 2026): every logged ten-agent pool on the 158 ARC tasks both
models answered, from the call logs the task atlases were built from (A10's curve and confirmation for Luna, A30's for
Haiku). Per task and pool: the ten blind proposals (the voting group) and the five deliberators of the reasons-and-
confidence board (5 proposers + 5 deliberators, deliberators decide: the board whose premium is the atlas's h_eb). Each
answer is reduced to (answer id, exact); unreadable or failed answers abstain. Retried calls keep their last attempt.
Check: plurality over the ten proposals and over the five deliberators reproduces every logged row (voting and board).

    python scripts/a45/bid_data.py --logs ~/Desktop/evo-blackboard-a44   (writes docs/a45_data/bid_pools.json)"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNS = {"luna": ["runs/probes/a10_curve_arc1_luna6", "runs/probes/a10_curve_arc1_mid_luna6", "runs/probes/a10_curve_arc2_luna6",
                 "runs/probes/a10_confirm_arc1_luna6", "runs/probes/a10_confirm_arc1_mid_luna6", "runs/probes/a10_confirm_arc2_luna6"],
        "haiku": ["runs/a30/curve10_arc1", "runs/a30/curve10_arc1_mid", "runs/a30/curve10_arc2",
                  "runs/a30/confirm10_arc1", "runs/a30/confirm10_arc1_mid", "runs/a30/confirm10_arc2"]}
BOARD = {"luna": "5+5_all_prc", "haiku": "half_all_prc"}
VOTE_KEY = {"luna": "pure_sampling_10", "haiku": "voting"}


def plurality(answers):
    """plurality_vote on (id, exact) pairs: most frequent id, ties to the earliest; None ids abstain.
    Returns (exact of the winner or False, winner's votes)."""
    tally, first, exact = defaultdict(int), {}, {}
    for i, (a, e) in enumerate(answers):
        if a is None:
            continue
        tally[a] += 1; first.setdefault(a, i); exact[a] = e
    if not tally:
        return False, 0
    best = max(tally.values())
    win = min((a for a in tally if tally[a] == best), key=first.get)
    return exact[win], best


def load(logs: pathlib.Path, model: str):
    calls = {}
    for run in RUNS[model]:
        for line in (logs / run / "calls.jsonl").read_text().splitlines():
            c = json.loads(line)
            if c["phase"] not in ("propose", BOARD[model]):
                continue
            k = (run, c["problem_id"], c["rep"], c["phase"], c["slot"])
            if k not in calls or c["attempt"] >= calls[k]["attempt"]:
                calls[k] = c
    pools = defaultdict(lambda: defaultdict(lambda: {"propose": {}, "board": {}}))
    for (run, t, rep, ph, slot), c in calls.items():
        g = None if (c["call_failed"] or c["grid"] is None) else hashlib.sha1(json.dumps(c["grid"]).encode()).hexdigest()[:12]
        pools[t][(run, rep)]["propose" if ph == "propose" else "board"][slot] = (g, bool(c["exact"]) and g is not None)
    rows = {}
    for run in RUNS[model]:
        for line in (logs / run / "rows.jsonl").read_text().splitlines():
            r = json.loads(line); rows[(run, r["problem_id"], r["rep"])] = r
    out, checked = {}, 0
    for t, reps in pools.items():
        lst = []
        for (run, rep), p in sorted(reps.items()):
            prop = [p["propose"].get(s, (None, False)) for s in range(10)]
            board = [p["board"].get(s, (None, False)) for s in range(5)]
            r = rows[(run, t, rep)]
            assert plurality(prop)[0] == bool(r[VOTE_KEY[model]]), (model, t, run, rep, "voting")
            assert plurality(board)[0] == bool(r[BOARD[model]]), (model, t, run, rep, "board")
            checked += 1
            lst.append({"propose": prop, "board": board})
        out[t] = lst
    return out, checked


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--logs", required=True); ap.add_argument("--out", default="docs/a45_data/bid_pools.json")
    a = ap.parse_args(); res = {}
    for m in RUNS:
        res[m], n = load(pathlib.Path(a.logs).expanduser(), m)
        print(f"{m}: {len(res[m])} tasks, {n} pools; voting and board rows reproduced on every pool")
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
