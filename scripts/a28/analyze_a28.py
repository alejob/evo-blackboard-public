"""A28 analysis (registered before any full-run call: docs/exploratory_a28_three_role_evolution_2026-10-06.md;
fake-tested and run on the live smoke test first).

Per environment and seed, from the selection arm: S_board = mean over generations 1 to 11 of the board share (B or A);
S_adv = mean over generations 1 to 11, among those with any board group, of the advocate's share among board groups.
Primaries (two, each against its null's 97.5th percentile from scripts/a28/thresholds.py, computed before any live call):
  P1, the board evolves where it pays: 24-seed mean of S_board(Trap) - S_board(Easy); met if above 0.2033.
  P2, the adversary evolves on top of the board where it pays: 24-seed mean of S_adv(Trap) - S_adv(Easy) (seeds where
      both are defined); met if above 0.2448.
Secondary (descriptive): per environment the mean S values with seed bootstrap intervals; seeds with Trap above Easy on
each; the shares of V, B and A by generation in both arms; final-generation counts; the sequence (the first generation
at which the board reaches half the selection arm, and at which the advocate reaches half of its board groups); the live
payoffs on the same boards (board minus voting on every board where the board ran; advocate board minus plain board on
consensus boards where both ran), task-clustered.
Usage: analyze_a28.py --evolve DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a28.common import S_advocate_given_board, S_board

ROOT = pathlib.Path(__file__).resolve().parents[2]
T1, T2 = 0.2033, 0.2448
ENVS = ("Easy", "Trap")


def seed_boot(xs, B=10000, seed=20261011):
    rng = random.Random(seed)
    d = sorted(st.mean(rng.choice(xs) for _ in xs) for _ in range(B))
    return [round(st.mean(xs), 4), round(d[int(0.025 * B)], 4), round(d[int(0.975 * B)], 4)]


def task_boot(pairs, B=10000, seed=20261011):
    per: dict = {}
    for t, x in pairs:
        per.setdefault(t, []).append(x)
    ts = sorted(per)
    if not ts:
        return None
    mean = lambda s: sum(sum(per[t]) for t in s) / sum(len(per[t]) for t in s)  # noqa: E731
    rng = random.Random(seed)
    d = sorted(mean([rng.choice(ts) for _ in ts]) for _ in range(B))
    return [round(mean(ts), 4), round(d[int(0.025 * B)], 4), round(d[int(0.975 * B)], 4)]


def first_gen(hist, key, level=0.5):
    for g, sh in enumerate(hist):
        v = sh["selection"][key]
        if v is not None and v >= level:
            return g
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evolve", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    summ = json.loads((ROOT / a.evolve / "summary.json").read_text())
    pops = {(p["env"], p["seed"]): p for p in summ["populations"]}
    seeds = sorted({s for _, s in pops})
    gens = [json.loads(l) for l in open(ROOT / a.evolve / "gens.jsonl")]
    H = {}
    for g in gens:
        H.setdefault((g["env"], g["seed"]), []).append(g)
    for k in H:
        H[k].sort(key=lambda g: g["gen"])
    res = {"note": __doc__.split("\n")[0], "seeds": seeds}
    for e in ENVS:
        sb = [S_board(H[(e, s)]) for s in seeds]
        sa = [x for x in (S_advocate_given_board(H[(e, s)]) for s in seeds) if x is not None]
        G = len(H[(e, seeds[0])])
        by_gen = {arm: {ph: [round(st.mean(H[(e, s)][g]["share"][arm][ph] for s in seeds), 3) for g in range(G)] for ph in ("V", "B", "A")}
                  for arm in ("selection", "random_parents")}
        fb = [first_gen(pops[(e, s)]["history_share"], "board") for s in seeds]
        fa = [first_gen(pops[(e, s)]["history_share"], "advocate_given_board") for s in seeds]
        res[e] = {"S_board": seed_boot(sb), "S_adv_given_board": seed_boot(sa) if sa else None, "seeds_with_any_board": len(sa),
                  "shares_by_generation": by_gen,
                  "final_board_at_or_above_75": sum(1 for s in seeds if pops[(e, s)]["final_share"]["selection"]["board"] >= 0.75),
                  "final_A_at_or_above_50": sum(1 for s in seeds if pops[(e, s)]["final_share"]["selection"]["A"] >= 0.5),
                  "sequence": {"board_reaches_half": sum(x is not None for x in fb),
                               "median_generation_board_half": st.median([x for x in fb if x is not None]) if any(x is not None for x in fb) else None,
                               "advocate_reaches_half_of_boards": sum(x is not None for x in fa),
                               "median_generation_advocate_half": st.median([x for x in fa if x is not None]) if any(x is not None for x in fa) else None,
                               "board_before_advocate": sum(1 for x, y in zip(fb, fa) if x is not None and y is not None and x < y),
                               "both_reached": sum(1 for x, y in zip(fb, fa) if x is not None and y is not None)}}
    d1 = [S_board(H[("Trap", s)]) - S_board(H[("Easy", s)]) for s in seeds]
    pairs2 = [(S_advocate_given_board(H[("Trap", s)]), S_advocate_given_board(H[("Easy", s)])) for s in seeds]
    d2 = [x - y for x, y in pairs2 if x is not None and y is not None]
    res["P1_board"] = {"rule": "24-seed mean of S_board(Trap) - S_board(Easy); met if above 0.2033 (null 97.5th percentile)",
                       "estimate": round(st.mean(d1), 4), "T": T1, "met": st.mean(d1) > T1, "seeds_Trap_above_Easy": sum(x > 0 for x in d1)}
    res["P2_advocate_given_board"] = {"rule": "mean over seeds (both defined) of S_adv(Trap) - S_adv(Easy); met if above 0.2448 (null 97.5th percentile)",
                                      "estimate": round(st.mean(d2), 4) if d2 else None, "T": T2, "met": bool(d2) and st.mean(d2) > T2,
                                      "seeds_used": len(d2), "seeds_Trap_above_Easy": sum(x > 0 for x in d2)}
    pay = {}
    recs = [json.loads(l) for l in open(ROOT / a.evolve / "evals.jsonl")]
    for e in ENVS:
        R = [r for r in recs if r["env"] == e]
        pay[e] = {"board_minus_voting": task_boot([(r["problem_id"], r["B"] - r["V"]) for r in R if r["B"] is not None]),
                  "advocate_minus_board_on_consensus": task_boot([(r["problem_id"], r["A"] - r["B"]) for r in R
                                                                  if r["consensus"] and r["A"] is not None and r["B"] is not None]),
                  "board_records": len(R), "consensus_share": round(sum(r["consensus"] for r in R) / max(1, len(R)), 3)}
    res["live_payoff"] = pay
    res["failed_calls"] = summ["failed_after_retry"]
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
