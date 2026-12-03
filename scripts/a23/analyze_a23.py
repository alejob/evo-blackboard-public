"""A23 analysis (registration: docs/exploratory_a23_advocate_evolution_2026-10-03.md; fake-tested before any live call).

Part 1, the replay on the outcome bank. Every ARC-AGI-1 consensus board has three draws of the plain board (A17's,
bank draws 1 and 2) and three of the advocate board (A22's, bank draws 1 and 2). Populations evolve under exactly the
live run's rules (scripts/a23/common.evolve), each evaluation drawing one of the board's three outcomes for that
genotype at random. Environments: 4, 9, 18 and 27 of 36 boards with a wrong leader (p = 0.11, 0.25, 0.50, 0.75); 2,000
replayed population pairs each; seed 20261003. Reported per environment: mean adoption D, the selection arm's final
and late (generations 4 to 7) advocate share, and the 5th to 95th percentile of an 8-seed mean D.
The null: both genotypes draw from the plain board's three outcomes.

Part 2, the live evolution. Per environment and seed, D = mean over generations 1 to 7 of the selection arm's advocate
share minus the control's (A11's adoption measure).
Primary: the 8-seed mean of D(Hi) - D(Lo), seeds paired; met if it exceeds T, the 95th percentile of the same statistic
under the bank null (2,000 simulated 8-seed sets of Hi and Lo populations), computed from the bank alone.
Secondary (descriptive): per environment the mean D with a seed bootstrap interval, the count of seeds with
D(Hi) > D(Lo), final shares, selection minus control mean accuracy, and the live payoff of the advocate (advocate minus
plain on the same board in the same generation, by whether the leader is wrong; the implied break-even share).
Usage: analyze_a23.py --bank DIR [--evolve DIR] [--out FILE] [--reps N]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a23.common import adoption_D, evolve, load_jsonl

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 20261003
BOARDS = 36
ENV_WRONG = {"p0.11": 4, "p0.25": 9, "p0.50": 18, "p0.75": 27}
LIVE = {"Lo": "p0.11", "Hi": "p0.75"}


def bank_draws(bank_dir: str) -> tuple[dict, list, list]:
    """{board key: {0: [plain draws], 1: [advocate draws]}}, right keys, wrong keys."""
    key = lambda r: (r["version"], r["problem_id"], r["k"], r["board"])  # noqa: E731
    a17 = {key(r): r for r in map(json.loads, open(ROOT / "docs/a17_data/rows.jsonl"))}
    a22 = {key(r): r for r in map(json.loads, open(ROOT / "docs/a22_data/planted_rows.jsonl"))}
    draws: dict = {}
    lead_right: dict = {}
    for r in load_jsonl(ROOT / bank_dir / "rows.jsonl"):
        k = key(r)
        d = draws.setdefault(k, {0: [int(a17[k]["board_correct"])], 1: [int(a22[k]["DA"]["board_correct"])]})
        d[0 if r["institution"] == "plain" else 1].append(int(r["board_correct"]))
        lead_right[k] = r["lead_correct"]
        if a22[k]["lead_correct"] != r["lead_correct"]:
            raise SystemExit(f"bank and A22 disagree on the leader of {k}")
    keys = sorted(draws)
    return draws, [k for k in keys if lead_right[k]], [k for k in keys if not lead_right[k]]


def replay(draws: dict, right: list, wrong: list, w: int, rep: int, null: bool) -> list[dict]:
    rng = random.Random(SEED * 1000003 + rep * 97 + w + (500000 if null else 0))

    def sample(g):
        return rng.sample(wrong, w) + rng.sample(right, BOARDS - w)

    def evaluate(g, boards, genotypes):
        return {gt: [rng.choice(draws[k][0 if null else gt]) for k in boards] for gt in genotypes}
    return evolve(evaluate, sample, lambda g, arm: rng)


def part1(draws, right, wrong, reps: int) -> dict:
    out = {"boards": {"right": len(right), "wrong": len(wrong)},
           "draws_per_board": {"plain": min(len(d[0]) for d in draws.values()), "advocate": min(len(d[1]) for d in draws.values())}}
    gain = st.mean(st.mean(draws[k][1]) - st.mean(draws[k][0]) for k in wrong)
    cost = st.mean(st.mean(draws[k][0]) - st.mean(draws[k][1]) for k in right)
    out["bank_payoff"] = {"gain_if_wrong": round(gain, 4), "cost_if_right": round(cost, 4),
                          "break_even_p": round(cost / (cost + gain), 4) if gain > 0 and cost > 0 else None}
    rng8 = random.Random(SEED)
    for null in (False, True):
        block = {}
        for env, w in ENV_WRONG.items():
            hs = [replay(draws, right, wrong, w, rep, null) for rep in range(reps)]
            Ds = [adoption_D(h) for h in hs]
            eight = sorted(st.mean(rng8.sample(Ds, 8)) for _ in range(2000))
            block[env] = {"mean_D": round(st.mean(Ds), 4), "final_selection_share": round(st.mean(h[-1]["share"]["selection"] for h in hs), 3),
                          "late_selection_share": round(st.mean(st.mean(x["share"]["selection"] for x in h[4:]) for h in hs), 3),
                          "eight_seed_mean_D_5_95": [round(eight[100], 4), round(eight[1900], 4)], "_D": Ds}
        out["null" if null else "replay"] = block
    hi, lo = out["null"]["p0.75"]["_D"], out["null"]["p0.11"]["_D"]
    stat = sorted(st.mean(a - b for a, b in zip(rng8.sample(hi, 8), rng8.sample(lo, 8))) for _ in range(2000))
    out["T_null_95"] = round(stat[1900], 4)
    for blk in (out["replay"], out["null"]):
        for v in blk.values():
            v.pop("_D")
    return out


def part2(evolve_dir: str, T: float) -> dict:
    summ = json.loads((ROOT / evolve_dir / "summary.json").read_text())
    pops = {(p["env"], p["seed"]): p for p in summ["populations"]}
    seeds = sorted({s for _, s in pops})
    gens = load_jsonl(ROOT / evolve_dir / "gens.jsonl")
    res = {"seeds": seeds, "per_seed": {}}
    for e in ("Lo", "Hi"):
        Ds = [pops[(e, s)]["D"] for s in seeds]
        rng = random.Random(SEED)
        bs = sorted(st.mean(rng.choice(Ds) for _ in Ds) for _ in range(10000))
        acc_gap = [st.mean(g["mean_accuracy"]["selection"] - g["mean_accuracy"]["random_parents"] for g in gens
                           if g["env"] == e and g["seed"] == s and g["gen"] >= 1) for s in seeds]
        res[e] = {"mean_D": round(st.mean(Ds), 4), "D_seed_bootstrap_95": [round(bs[250], 4), round(bs[9750], 4)],
                  "final_selection_share": round(st.mean(pops[(e, s)]["final_share"]["selection"] for s in seeds), 3),
                  "final_control_share": round(st.mean(pops[(e, s)]["final_share"]["random_parents"] for s in seeds), 3),
                  "selection_minus_control_accuracy": round(st.mean(acc_gap), 4)}
        res["per_seed"][e] = {s: round(pops[(e, s)]["D"], 4) for s in seeds}
    diffs = [pops[("Hi", s)]["D"] - pops[("Lo", s)]["D"] for s in seeds]
    res["primary"] = {"rule": "8-seed mean of D(Hi) - D(Lo), seeds paired; met if it exceeds T (95th percentile under the bank null)",
                      "estimate": round(st.mean(diffs), 4), "T": T, "met": st.mean(diffs) > T,
                      "seeds_with_Hi_above_Lo": sum(d > 0 for d in diffs)}
    ev = load_jsonl(ROOT / evolve_dir / "evals.jsonl")
    pair: dict = {}
    for r in ev:
        pair.setdefault((r["env"], r["seed"], r["gen"], r["version"], r["problem_id"], r["k"], r["board"]), {})[r["genotype"]] = r
    d = {True: [], False: []}
    for x in pair.values():
        if 0 in x and 1 in x:
            d[x[0]["lead_wrong"]].append(x[1]["correct"] - x[0]["correct"])
    gain = st.mean(d[True]) if d[True] else None
    cost = -st.mean(d[False]) if d[False] else None
    res["live_payoff"] = {"paired_boards_wrong_leader": len(d[True]), "paired_boards_right_leader": len(d[False]),
                          "gain_if_wrong": None if gain is None else round(gain, 4), "cost_if_right": None if cost is None else round(cost, 4),
                          "break_even_p": round(cost / (cost + gain), 4) if gain and cost and gain > 0 and cost > 0 else None}
    res["failed_calls"] = summ["failed_after_retry"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True); ap.add_argument("--evolve", default=None)
    ap.add_argument("--reps", type=int, default=2000); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    draws, right, wrong = bank_draws(a.bank)
    res = {"note": __doc__.split("\n")[0], "seed": SEED, "part1_bank_replay": part1(draws, right, wrong, a.reps)}
    if a.evolve:
        res["part2_live"] = part2(a.evolve, res["part1_bank_replay"]["T_null_95"])
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt[:3500])


if __name__ == "__main__":
    main()
