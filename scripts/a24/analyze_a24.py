"""A24 analysis (registration: docs/exploratory_a24_advocate_evolution_v2_2026-10-04.md; fake-tested before any live
call).

S = mean over generations 1 to 7 of the selection arm's advocate share, per environment and seed.
Primary: the mean over the 24 seeds of S(Hi) - S(Lo0), seeds paired; met if it exceeds 0.1314, the 95th percentile of
the same statistic under the bank null (scripts/a24/thresholds.py, computed before any live call).
Secondary (descriptive): per environment the mean S with a seed bootstrap interval; the number of seeds with
S(Hi) > S(Lo0); A23's measure D (selection minus control) per environment and the mean D(Hi) - D(Lo0); final-generation
counts of populations at 75% advocates or more and at 25% or fewer; the control's mean share; selection minus control
mean accuracy; the live payoff of the advocate (advocate minus plain on the same board in the same generation) and the
implied break-even share.
Usage: analyze_a24.py --evolve DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[2]
T24 = 0.1314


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
    for e in ("Lo0", "Hi"):
        xs = [S(e, s) for s in seeds]
        rng = random.Random(20261004)
        bs = sorted(st.mean(rng.choice(xs) for _ in xs) for _ in range(10000))
        res[e] = {"mean_S": round(st.mean(xs), 4), "S_seed_bootstrap_95": [round(bs[250], 4), round(bs[9750], 4)],
                  "mean_control_share": round(st.mean(C(e, s) for s in seeds), 4),
                  "mean_D": round(st.mean(pops[(e, s)]["D"] for s in seeds), 4),
                  "final_at_or_above_75": sum(1 for s in seeds if pops[(e, s)]["history_share"][-1]["selection"] >= 0.75),
                  "final_at_or_below_25": sum(1 for s in seeds if pops[(e, s)]["history_share"][-1]["selection"] <= 0.25),
                  "selection_minus_control_accuracy": round(st.mean(
                      g["mean_accuracy"]["selection"] - g["mean_accuracy"]["random_parents"] for g in gens if g["env"] == e and g["gen"] >= 1), 4)}
    diffs = [S("Hi", s) - S("Lo0", s) for s in seeds]
    res["primary"] = {"rule": "mean over seeds of S(Hi) - S(Lo0), seeds paired; met if it exceeds 0.1314 (bank null, 95th percentile)",
                      "estimate": round(st.mean(diffs), 4), "T": T24, "met": st.mean(diffs) > T24,
                      "seeds_with_Hi_above_Lo0": sum(d > 0 for d in diffs), "seeds": len(seeds)}
    res["D_contrast"] = round(st.mean(pops[("Hi", s)]["D"] - pops[("Lo0", s)]["D"] for s in seeds), 4)
    pair: dict = {}
    for line in open(ROOT / a.evolve / "evals.jsonl"):
        r = json.loads(line)
        pair.setdefault((r["env"], r["seed"], r["gen"], r["version"], r["problem_id"], r["k"], r["board"]), {})[r["genotype"]] = r
    d = {True: [], False: []}
    for x in pair.values():
        if 0 in x and 1 in x:
            d[x[0]["lead_wrong"]].append(x[1]["correct"] - x[0]["correct"])
    gain = st.mean(d[True]) if d[True] else None; cost = -st.mean(d[False]) if d[False] else None
    res["live_payoff"] = {"pairs_wrong_leader": len(d[True]), "pairs_right_leader": len(d[False]),
                          "gain_if_wrong": None if gain is None else round(gain, 4), "cost_if_right": None if cost is None else round(cost, 4),
                          "break_even_p": round(cost / (cost + gain), 4) if gain and cost and gain > 0 and cost > 0 else None}
    res["failed_calls"] = summ["failed_after_retry"]
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
