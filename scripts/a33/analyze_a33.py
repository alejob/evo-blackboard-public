"""A33 analysis (registration: docs/exploratory_a33_haiku_three_role_evolution_2026-10-10.md; fake-tested before any
live call). A28's analysis (scripts/a28/analyze_a28.py), with A33's thresholds.

Per environment and seed, from the selection arm: S_board = mean over generations 1 to 11 of the board share (B or A);
S_adv = mean over generations 1 to 11, among those with any board group, of the advocate's share among board groups.
Primaries (two, each against its null's 97.5th percentile from docs/a33_data/thresholds.json, computed before any call):
  P1, the board evolves where it pays: seed mean of S_board(Trap) - S_board(Easy); met if above T1.
  P2, the adversary evolves on top of the board where it pays: seed mean of S_adv(Trap) - S_adv(Easy) (seeds where both
      are defined); met if above T2.
Secondary (descriptive), as A28: per environment the mean S values with seed bootstrap intervals; the shares of V, B
and A by generation in both arms; final-generation counts; the sequence (the first generation at which the board
reaches half the selection arm, and at which the advocate reaches half of its board groups); and the live payoffs on
the same boards (board minus voting where the board ran; advocate board minus plain board on consensus boards where
both ran), task-clustered.
Usage: analyze_a33.py --evolve DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a28.analyze_a28 import first_gen, seed_boot, task_boot
from scripts.a28.common import S_advocate_given_board, S_board

ROOT = pathlib.Path(__file__).resolve().parents[2]
T1, T2 = 0.172, 0.1949     # docs/a33_data/thresholds.json (tests/test_a33_three_role_haiku.py checks they agree)
ENVS = ("Easy", "Trap")


def analyze(evolve: pathlib.Path, t1: float = T1, t2: float = T2, draws: int = 10000) -> dict:
    summ = json.loads((evolve / "summary.json").read_text())
    pops = {(p["env"], p["seed"]): p for p in summ["populations"]}
    seeds = sorted({s for _, s in pops})
    H: dict = {}
    for line in open(evolve / "gens.jsonl"):
        g = json.loads(line); H.setdefault((g["env"], g["seed"]), []).append(g)
    for k in H:
        H[k].sort(key=lambda g: g["gen"])
    res = {"note": __doc__.split("\n")[0], "model": summ.get("model"), "seeds": seeds}
    for e in ENVS:
        sb = [S_board(H[(e, s)]) for s in seeds]
        sa = [x for x in (S_advocate_given_board(H[(e, s)]) for s in seeds) if x is not None]
        G = len(H[(e, seeds[0])])
        by_gen = {arm: {ph: [round(st.mean(H[(e, s)][g]["share"][arm][ph] for s in seeds), 3) for g in range(G)] for ph in ("V", "B", "A")}
                  for arm in ("selection", "random_parents")}
        fb = [first_gen(pops[(e, s)]["history_share"], "board") for s in seeds]
        fa = [first_gen(pops[(e, s)]["history_share"], "advocate_given_board") for s in seeds]
        res[e] = {"S_board": seed_boot(sb, draws), "S_adv_given_board": seed_boot(sa, draws) if sa else None, "seeds_with_any_board": len(sa),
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
    res["P1_board"] = {"rule": f"seed mean of S_board(Trap) - S_board(Easy); met if above {t1} (null 97.5th percentile)",
                       "estimate": round(st.mean(d1), 4), "T": t1, "met": st.mean(d1) > t1, "seeds_Trap_above_Easy": sum(x > 0 for x in d1)}
    res["P2_advocate_given_board"] = {"rule": f"mean over seeds (both defined) of S_adv(Trap) - S_adv(Easy); met if above {t2} (null 97.5th percentile)",
                                      "estimate": round(st.mean(d2), 4) if d2 else None, "T": t2, "met": bool(d2) and st.mean(d2) > t2,
                                      "seeds_used": len(d2), "seeds_Trap_above_Easy": sum(x > 0 for x in d2)}
    recs = [json.loads(line) for line in open(evolve / "evals.jsonl")]
    pay = {}
    for e in ENVS:
        R = [r for r in recs if r["env"] == e]
        pay[e] = {"board_minus_voting": task_boot([(r["problem_id"], r["B"] - r["V"]) for r in R if r["B"] is not None], draws),
                  "advocate_minus_board_on_consensus": task_boot([(r["problem_id"], r["A"] - r["B"]) for r in R
                                                                  if r["consensus"] and r["A"] is not None and r["B"] is not None], draws),
                  "board_records": len(R), "consensus_share": round(sum(r["consensus"] for r in R) / max(1, len(R)), 3)}
    res["live_payoff"] = pay
    res["failed_calls"] = summ["failed_after_retry"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--evolve", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    txt = json.dumps(analyze(ROOT / a.evolve), indent=1)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True); (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
