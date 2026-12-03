"""A30 stage 1 analysis (registered in docs/exploratory_a30_haiku55_replication_2026-10-09.md; fake-tested before any
live call). Reads the 10-agent reward curve (and, when present, the confirmation pools) that scripts/a12/curve_n.py
wrote for Claude Haiku 5.5 and reports, per source (ARC-AGI-1 and ARC-AGI-2 are never pooled):

  curve         accuracy of voting among 10 and of every board arm, and each arm's premium over voting on the same
                pools, over all tasks and by in-run solo band (0 to 5%, 5 to 50%, over 50%)
  confirmation  the premium of the two 5+5 boards over voting on the confirmation pools, which are fresh pools on the
                tasks the curve placed in the 5 to 50% band

Intervals: task-clustered bootstrap, 10,000 draws, seed 20261009. PRIMARY (stage 1): on the ARC-AGI-1 confirmation
pools, the 5+5 reasons-and-confidence board (deliberators decide) minus voting among 10 is above 0, with the 95%
interval's lower end above 0."""
from __future__ import annotations
import argparse, json, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a30.cells import LISTS, SOURCE_OF, load_rows

ROOT = pathlib.Path(__file__).resolve().parents[2]
BOARD_ARMS = ("half_all", "half_two", "half_all_verify", "half_all_prc", "eighty_all", "no_peer", "blind_grid",
              "half_all|everyone", "half_all_prc|everyone", "eighty_all|everyone")
BANDS = (("all", 0.0, 1.01), ("0 to 5%", 0.0, 0.05), ("5 to 50%", 0.05, 0.5001), ("over 50%", 0.5001, 1.01))


def boot(by_task: dict[str, list[float]], draws: int = 10000, seed: int = 20261009):
    """Mean over pools with a task-clustered bootstrap interval: [point, low, high]."""
    ts = [t for t in sorted(by_task) if by_task[t]]
    if not ts:
        return None
    sums = [sum(by_task[t]) for t in ts]; cnts = [len(by_task[t]) for t in ts]
    point = sum(sums) / sum(cnts); rng = random.Random(seed); est = []
    for _ in range(draws):
        idx = [rng.randrange(len(ts)) for _ in ts]
        est.append(sum(sums[i] for i in idx) / sum(cnts[i] for i in idx))
    est.sort()
    return [round(point, 4), round(est[int(0.025 * draws)], 4), round(est[int(0.975 * draws) - 1], 4)]


def group(rows, fn) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in rows:
        out.setdefault(r["problem_id"], []).append(float(fn(r)))
    return out


def block(rows: list[dict], draws: int) -> dict:
    arms = [a for a in BOARD_ARMS if rows and a in rows[0]]
    res = {"tasks": len({r["problem_id"] for r in rows}), "pools": len(rows),
           "solo": boot(group(rows, lambda r: r["k_all"] / r["agents"]), draws),
           "voting": boot(group(rows, lambda r: r["voting"]), draws), "arms": {}}
    for a in arms:
        res["arms"][a] = {"accuracy": boot(group(rows, lambda r: r[a]), draws),
                          "premium_over_voting": boot(group(rows, lambda r: float(r[a]) - float(r["voting"])), draws)}
    return res


def compare_sizes(runs: pathlib.Path, small: str = "curve10", large: str = "curve25", draws: int = 10000) -> dict:
    """Amendment 4: the board's premium over voting at the larger size minus the same at the smaller size, on the tasks
    both curves have, per source and in-run solo band (the band is the task's solo rate on the smaller curve). Tasks
    are resampled jointly for the two sizes."""
    out: dict = {}
    for src in ("arc1", "arc2"):
        S, L = [], []
        for name in LISTS:
            if SOURCE_OF[name] == src:
                S += load_rows(runs / f"{small}_{name}/rows.jsonl"); L += load_rows(runs / f"{large}_{name}/rows.jsonl")
        if not S or not L:
            continue
        common = {r["problem_id"] for r in S} & {r["problem_id"] for r in L}
        solo = {}
        for r in S:
            solo.setdefault(r["problem_id"], []).append(r["k_all"] / r["agents"])
        solo = {t: sum(v) / len(v) for t, v in solo.items()}
        arms = [a for a in BOARD_ARMS if a in S[0] and a in L[0]]
        res = {}
        for lab, lo, hi in BANDS:
            ts = sorted(t for t in common if lo <= solo[t] < hi)
            if not ts:
                continue
            per = {t: ([r for r in S if r["problem_id"] == t], [r for r in L if r["problem_id"] == t]) for t in ts}
            blk = {"tasks": len(ts), "arms": {}}
            for a in arms:
                def prem(sample, side, a=a):
                    rows = [r for t in sample for r in per[t][side]]
                    return sum(float(r[a]) - float(r["voting"]) for r in rows) / len(rows)
                rng = random.Random(20261009); est = []
                for _ in range(draws):
                    s = [rng.choice(ts) for _ in ts]
                    est.append(prem(s, 1) - prem(s, 0))
                est.sort()
                blk["arms"][a] = {"premium_small": round(prem(ts, 0), 4), "premium_large": round(prem(ts, 1), 4),
                                  "change": [round(prem(ts, 1) - prem(ts, 0), 4), round(est[int(0.025 * draws)], 4), round(est[int(0.975 * draws) - 1], 4)]}
            res[lab] = blk
        out[src] = res
    return out


def analyze(runs: pathlib.Path, draws: int = 10000) -> dict:
    out: dict = {"note": __doc__.split("\n")[0], "curve": {}, "confirmation": {}}
    for src in ("arc1", "arc2"):
        curve, conf = [], []
        for name in LISTS:
            if SOURCE_OF[name] == src:
                curve += load_rows(runs / f"curve10_{name}/rows.jsonl"); conf += load_rows(runs / f"confirm10_{name}/rows.jsonl")
        if curve:
            solo = {}
            for r in curve:
                solo.setdefault(r["problem_id"], []).append(r["k_all"] / r["agents"])
            solo = {t: sum(v) / len(v) for t, v in solo.items()}
            out["curve"][src] = {lab: block([r for r in curve if lo <= solo[r["problem_id"]] < hi], draws) for lab, lo, hi in BANDS
                                 if any(lo <= s < hi for s in solo.values())}
        if conf:
            out["confirmation"][src] = block(conf, draws)
    p = out["confirmation"].get("arc1", {}).get("arms", {}).get("half_all_prc", {}).get("premium_over_voting")
    out["primary"] = {"rule": "ARC-AGI-1 confirmation pools: 5+5 reasons-and-confidence board minus voting among 10 > 0, lower end > 0",
                      "estimate": p, "met": bool(p and p[0] > 0 and p[1] > 0) if p else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/a30"); ap.add_argument("--out", default=None); ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--sizes", action="store_true", help="amendment 4: compare the 25-agent curve with the 10-agent curve")
    a = ap.parse_args()
    res = {"note": "A30: premium at 25 agents minus premium at 10, same tasks", "sizes": compare_sizes(ROOT / a.runs, draws=a.draws)} if a.sizes \
        else analyze(ROOT / a.runs, a.draws)
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True); (ROOT / a.out).write_text(txt)
    print(txt[:6000])


if __name__ == "__main__":
    main()
