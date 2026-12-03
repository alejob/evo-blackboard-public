"""A17 analysis (registered with docs/exploratory_a17_planted_board_2026-10-01.md, fake-tested before any live call).

Per version and benchmark (ARC-AGI-1 and ARC-AGI-2 never pooled), by k = number of correct posted proposals:
board accuracy (deliberators' plurality), vote accuracy (plurality of the five posted answers on the same board),
per-deliberator accuracy. Intervals: task-clustered bootstrap (tasks resampled; a task keeps all its boards), 10,000
draws, seed 20261001.
Primary (version A, ARC-AGI-1): recognition gap G = board minus vote over boards with k in {1, 2}. Prediction: G > 0
with the interval's lower end above 0.
Secondary: the same gap on ARC-AGI-2 and in version C; discovery (board accuracy at k = 0); stability (board accuracy
at k = 4 and 5); per-deliberator accuracy by k; rescue rate (board right when a correct answer is posted but the vote on
the board is wrong) and loss rate (board wrong when the vote is right).
Usage: analyze_planted.py --run DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random

ROOT = pathlib.Path(__file__).resolve().parents[2]


def boot(by_task: dict[str, list[float]], draws=10000, seed=20261001):
    ts = [t for t in by_task if by_task[t]]
    if not ts:
        return None
    sums = [sum(by_task[t]) for t in ts]; cnts = [len(by_task[t]) for t in ts]
    point = sum(sums) / sum(cnts); rng = random.Random(seed); est = []
    for _ in range(draws):
        idx = [rng.randrange(len(ts)) for _ in ts]
        est.append(sum(sums[i] for i in idx) / sum(cnts[i] for i in idx))
    est.sort()
    return [round(point, 4), round(est[int(0.025 * draws)], 4), round(est[int(0.975 * draws) - 1], 4)]


def by_task(rows, fn):
    out: dict[str, list[float]] = {}
    for r in rows:
        out.setdefault(r["problem_id"], []).append(fn(r))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / a.run / "rows.jsonl")]
    res = {"note": __doc__.split("\n")[0], "versions": {}}
    for v in sorted({r["version"] for r in rows}):
        res["versions"][v] = {}
        for src in ("arc1", "arc2"):
            R = [r for r in rows if r["version"] == v and r["source"] == src]
            if not R:
                continue
            blk = {"tasks": len({r["problem_id"] for r in R}), "boards": len(R), "by_k": {}}
            for k in range(6):
                K = [r for r in R if r["k"] == k]
                blk["by_k"][k] = {"boards": len(K),
                                  "board": boot(by_task(K, lambda r: float(r["board_correct"]))),
                                  "vote": boot(by_task(K, lambda r: float(r["vote_correct"]))),
                                  "board_minus_vote": boot(by_task(K, lambda r: float(r["board_correct"]) - float(r["vote_correct"]))),
                                  "per_deliberator": boot(by_task(K, lambda r: sum(r["deliberators_correct"]) / len(r["deliberators_correct"])))}
            M = [r for r in R if r["k"] in (1, 2)]
            blk["recognition_gap_k1_k2"] = boot(by_task(M, lambda r: float(r["board_correct"]) - float(r["vote_correct"])))
            blk["discovery_k0"] = blk["by_k"][0]["board"]
            # rescue: a correct answer is posted (k >= 1) but the vote on the board is wrong; loss: the vote is right
            # and the board is wrong. Board minus vote = rescues minus losses.
            res_rows = [r for r in R if r["k"] >= 1 and not r["vote_correct"]]
            loss_rows = [r for r in R if r["vote_correct"]]
            blk["rescue_rate"] = {"boards": len(res_rows), "est": boot(by_task(res_rows, lambda r: float(r["board_correct"])))}
            blk["loss_rate"] = {"boards": len(loss_rows), "est": boot(by_task(loss_rows, lambda r: float(not r["board_correct"])))}
            blk["stability_k4_k5"] = boot(by_task([r for r in R if r["k"] in (4, 5)], lambda r: float(r["board_correct"])))
            res["versions"][v][src] = blk
    g = res["versions"].get("A", {}).get("arc1", {}).get("recognition_gap_k1_k2")
    res["primary"] = {"rule": "version A, ARC-AGI-1: recognition gap (board minus vote, k in {1,2}) > 0 with lower end > 0",
                      "estimate": g, "met": bool(g and g[0] > 0 and g[1] > 0)}
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
