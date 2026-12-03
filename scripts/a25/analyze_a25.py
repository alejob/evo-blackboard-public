"""A25 analysis (registration: docs/exploratory_a25_trap_task_payoff_2026-10-04.md; fake-tested before any live call).

Per environment (trap, reliable), on natural consensus boards: the advocate's board accuracy minus the plain board's,
task-clustered bootstrap (tasks resampled; 10,000 draws; seed 20261004), overall and by benchmark; the share of the
sampled boards whose leading answer is wrong; and the implied edge per random natural board, the consensus edge times
the environment's mean P(consensus) (from the classification), since the triggered advocate does nothing elsewhere.
Go rule (fixed now): a natural evolution test is worth running if the trap environment's edge per consensus board is at
least +5 points with its 95% interval above 0.
Usage: analyze_a25.py --run DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[2]


def boot(by_task: dict, B=10000, seed=20261004):
    ts = sorted(t for t in by_task if by_task[t])
    if not ts:
        return None
    rng = random.Random(seed)
    pt = sum(sum(by_task[t]) for t in ts) / sum(len(by_task[t]) for t in ts)
    est = []
    for _ in range(B):
        s = [rng.choice(ts) for _ in ts]
        est.append(sum(sum(by_task[t]) for t in s) / sum(len(by_task[t]) for t in s))
    est.sort()
    return [round(pt, 4), round(est[int(0.025 * B)], 4), round(est[int(0.975 * B)], 4)]


def block(R: list[dict]) -> dict:
    g = lambda f: {t: [f(r) for r in R if r["problem_id"] == t] for t in {r["problem_id"] for r in R}}  # noqa: E731
    return {"boards": len(R), "tasks": len({r["problem_id"] for r in R}),
            "plain": boot(g(lambda r: r["plain"])), "advocate": boot(g(lambda r: r["advocate"])),
            "advocate_minus_plain": boot(g(lambda r: r["advocate"] - r["plain"])),
            "share_wrong_leader": round(sum(1 for r in R if not r["lead_correct"]) / max(1, len(R)), 3)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = ROOT / a.run
    rows = [json.loads(l) for l in open(run / "rows.jsonl")]
    meta = json.loads((run / "tasks.json").read_text())
    cls = meta["classification"]
    res = {"note": __doc__.split("\n")[0]}
    for env in ("trap", "reliable"):
        R = [r for r in rows if r["env"] == env]
        blk = block(R)
        for src in ("arc1", "arc2"):
            S = [r for r in R if r["source"] == src]
            if S:
                blk[src] = block(S)
        ts = meta[env]
        pc = st.mean(cls[t]["p_consensus"] for t in ts) if ts else None
        blk["mean_p_consensus"] = round(pc, 3) if pc is not None else None
        blk["edge_per_random_board_points"] = (round(100 * blk["advocate_minus_plain"][0] * pc, 2)
                                               if blk["advocate_minus_plain"] and pc is not None else None)
        res[env] = blk
    t = res["trap"]["advocate_minus_plain"]
    res["go_rule"] = {"rule": "trap edge per consensus board >= +5 points with its 95% interval above 0",
                      "trap_edge": t, "go": bool(t and t[0] >= 0.05 and t[1] > 0)}
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
