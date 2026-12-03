"""A27 analysis (registration: docs/exploratory_a27_natural_adversary_evolution_2026-10-05.md; fake-tested before any
live call).

S = mean over generations 1 to 7 of the selection arm's advocate share, per environment and seed.
Primary: the mean over the 24 seeds of S(Trap) - S(Reliable), seeds paired; met if it exceeds 0.1637, the 95th
percentile of the same statistic under the A25-bank null with A27's rules (scripts/a27/thresholds.py, computed before any
live call).
Secondary (descriptive): per environment the mean S with a seed bootstrap interval (10,000 draws, seed 20261006); the
number of seeds with S(Trap) > S(Reliable); A23's measure D (selection minus control) per environment and the mean
D(Trap) - D(Reliable); final-generation counts of populations at 75% advocates or more and at 25% or fewer; the
control's mean share; selection minus control mean accuracy; the mean selection share by generation; the live payoff of
the advocate (advocate minus plain on the same board in the same generation) per environment, overall and by whether
the board's leader is right, with a task-clustered bootstrap.
Usage: analyze_a27.py --evolve DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[2]
T27 = 0.1637
ENVS = ("Reliable", "Trap")


def task_boot(pairs: list[tuple[str, float]]) -> list | None:
    per: dict = {}
    for t, x in pairs:
        per.setdefault(t, []).append(x)
    ts = sorted(per)
    if not ts:
        return None
    mean = lambda s: sum(sum(per[t]) for t in s) / sum(len(per[t]) for t in s)  # noqa: E731
    rng = random.Random(20261006)
    d = sorted(mean([rng.choice(ts) for _ in ts]) for _ in range(10000))
    return [round(mean(ts), 4), round(d[250], 4), round(d[9750], 4)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evolve", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    summ = json.loads((ROOT / a.evolve / "summary.json").read_text())
    pops = {(p["env"], p["seed"]): p for p in summ["populations"]}
    seeds = sorted({s for _, s in pops})
    S = lambda e, s: st.mean(h["selection"] for h in pops[(e, s)]["history_share"][1:])  # noqa: E731
    C = lambda e, s: st.mean(h["random_parents"] for h in pops[(e, s)]["history_share"][1:])  # noqa: E731
    gens = [json.loads(l) for l in open(ROOT / a.evolve / "gens.jsonl")]
    res = {"note": __doc__.split("\n")[0], "seeds": seeds}
    for e in ENVS:
        xs = [S(e, s) for s in seeds]
        rng = random.Random(20261006)
        bs = sorted(st.mean(rng.choice(xs) for _ in xs) for _ in range(10000))
        G = max(len(pops[(e, s)]["history_share"]) for s in seeds)
        res[e] = {"mean_S": round(st.mean(xs), 4), "S_seed_bootstrap_95": [round(bs[250], 4), round(bs[9750], 4)],
                  "mean_control_share": round(st.mean(C(e, s) for s in seeds), 4),
                  "mean_D": round(st.mean(pops[(e, s)]["D"] for s in seeds), 4),
                  "final_at_or_above_75": sum(1 for s in seeds if pops[(e, s)]["history_share"][-1]["selection"] >= 0.75),
                  "final_at_or_below_25": sum(1 for s in seeds if pops[(e, s)]["history_share"][-1]["selection"] <= 0.25),
                  "selection_share_by_generation": [round(st.mean(pops[(e, s)]["history_share"][g]["selection"] for s in seeds), 3)
                                                    for g in range(G)],
                  "control_share_by_generation": [round(st.mean(pops[(e, s)]["history_share"][g]["random_parents"] for s in seeds), 3)
                                                  for g in range(G)],
                  "selection_minus_control_accuracy": round(st.mean(
                      g["mean_accuracy"]["selection"] - g["mean_accuracy"]["random_parents"] for g in gens if g["env"] == e and g["gen"] >= 1), 4)}
    diffs = [S("Trap", s) - S("Reliable", s) for s in seeds]
    res["primary"] = {"rule": "mean over seeds of S(Trap) - S(Reliable), seeds paired; met if it exceeds 0.1637 (A25-bank null, 95th percentile)",
                      "estimate": round(st.mean(diffs), 4), "T": T27, "met": st.mean(diffs) > T27,
                      "seeds_with_Trap_above_Reliable": sum(d > 0 for d in diffs), "seeds": len(seeds)}
    res["D_contrast"] = round(st.mean(pops[("Trap", s)]["D"] - pops[("Reliable", s)]["D"] for s in seeds), 4)
    pair: dict = {}
    for line in open(ROOT / a.evolve / "evals.jsonl"):
        r = json.loads(line)
        pair.setdefault((r["env"], r["seed"], r["gen"], r["board"]), {})[r["genotype"]] = r
    payoff = {}
    for e in ENVS:
        P = [x for k, x in pair.items() if k[0] == e and 0 in x and 1 in x]
        blk = {"pairs": len(P), "advocate_minus_plain": task_boot([(x[0]["problem_id"], x[1]["correct"] - x[0]["correct"]) for x in P]),
               "share_leader_wrong": round(sum(not x[0]["lead_correct"] for x in P) / max(1, len(P)), 3)}
        for name, keep in (("leader_right", True), ("leader_wrong", False)):
            Q = [x for x in P if x[0]["lead_correct"] == keep]
            blk[f"advocate_minus_plain_{name}"] = task_boot([(x[0]["problem_id"], x[1]["correct"] - x[0]["correct"]) for x in Q])
        payoff[e] = blk
    res["live_payoff"] = payoff
    res["failed_calls"] = summ["failed_after_retry"]
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
