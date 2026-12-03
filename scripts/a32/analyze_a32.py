"""A32 analysis (registration: docs/exploratory_a32_haiku_advocate_bank_2026-10-10.md; fake-tested before any live call).

Per pool: V (voting among 10), B (the plain 5 + 5 board, reasons and confidence), D (the devil's advocate board, run on
every pool) and A (the triggered advocate board: D where 3 or more of the five posted answers agree, B elsewhere).
Reported by environment (Trap, Hill, Easy, Hard, from docs/a32_data/haiku_task_classes.json, fixed before the run) and
over all pools: the four accuracies, B - V and A - B; and on consensus pools, D - B by whether the leading answer is
right. Task-clustered bootstrap, 10,000 draws, seed 20261010; estimates are [point, 2.5%, 97.5%].
Go indicator (A25's rule): on the Trap tasks' consensus pools, D - B is at least +5 points with the interval above 0."""
from __future__ import annotations
import argparse, json, pathlib, random

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED, DRAWS = 20261010, 10000


def boot(rows: list[dict], f, draws: int = DRAWS):
    per: dict = {}
    for r in rows:
        per.setdefault(r["problem_id"], []).append(float(f(r)))
    ts = sorted(per)
    if not ts:
        return None
    sums = [sum(per[t]) for t in ts]; cnts = [len(per[t]) for t in ts]
    rng = random.Random(SEED); est = []
    for _ in range(draws):
        idx = [rng.randrange(len(ts)) for _ in ts]
        est.append(sum(sums[i] for i in idx) / sum(cnts[i] for i in idx))
    est.sort()
    return [round(sum(sums) / sum(cnts), 4), round(est[int(0.025 * draws)], 4), round(est[int(0.975 * draws) - 1], 4)]


def with_outcomes(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        d = int(bool(r["DA"]["board_correct"])); cons = r["lead_count"] >= 3
        out.append({**r, "D": d, "consensus": cons, "A": d if cons else int(r["B"])})
    return out


def block(R: list[dict], draws: int) -> dict:
    C = [r for r in R if r["consensus"]]
    return {"tasks": len({r["problem_id"] for r in R}), "pools": len(R), "consensus_pools": len(C),
            "V": boot(R, lambda r: r["V"], draws), "B": boot(R, lambda r: r["B"], draws),
            "D_always_on": boot(R, lambda r: r["D"], draws), "A_triggered": boot(R, lambda r: r["A"], draws),
            "B_minus_V": boot(R, lambda r: r["B"] - r["V"], draws), "A_minus_B": boot(R, lambda r: r["A"] - r["B"], draws),
            "A_minus_V": boot(R, lambda r: r["A"] - r["V"], draws),
            "consensus": {"leader_wrong": sum(not r["lead_correct"] for r in C),
                          "D_minus_B": boot(C, lambda r: r["D"] - r["B"], draws),
                          "D_minus_B_leader_wrong": boot([r for r in C if not r["lead_correct"]], lambda r: r["D"] - r["B"], draws),
                          "D_minus_B_leader_right": boot([r for r in C if r["lead_correct"]], lambda r: r["D"] - r["B"], draws)}}


def analyze(rows: list[dict], env: dict[str, str], draws: int = DRAWS) -> dict:
    R = with_outcomes(rows)
    res = {"note": __doc__.split("\n")[0], "all": block(R, draws), "by_environment": {}, "by_set": {}}
    for e in ("Trap", "Hill", "Easy", "Hard"):
        S = [r for r in R if env[r["problem_id"]] == e]
        if S:
            res["by_environment"][e] = block(S, draws)
    for s in sorted({r["set"] for r in R}):
        res["by_set"][s] = block([r for r in R if r["set"] == s], draws)
    g = res["by_environment"].get("Trap", {}).get("consensus", {}).get("D_minus_B")
    res["go_indicator"] = {"rule": "Trap tasks' consensus pools: D - B at least +0.05 with the interval above 0 (A25's rule)",
                           "estimate": g, "met": bool(g and g[0] >= 0.05 and g[1] > 0)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="runs/a32/bank"); ap.add_argument("--out", default=None)
    ap.add_argument("--classes", default="docs/a32_data/haiku_task_classes.json"); ap.add_argument("--draws", type=int, default=DRAWS)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / a.run / "rows.jsonl")]
    env = json.loads((ROOT / a.classes).read_text())["env"]
    txt = json.dumps(analyze(rows, env, a.draws), indent=1)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True); (ROOT / a.out).write_text(txt)
    print(txt[:4000])


if __name__ == "__main__":
    main()
