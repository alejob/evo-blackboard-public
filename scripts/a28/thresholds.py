"""A28 (computed before any live call): the registered thresholds and power for the proposed design (Trap against Easy,
12 generations, 24 seeds, every group starting as a pure voter), replayed on the banked natural pools with A28's rules
(scripts/a28/power_and_price.py has the bank, the modes, the price and the other designs considered).

  P1, the board evolves where it pays: 24-seed mean of S_board(Trap) - S_board(Easy); null: no institution pays (the
      board's and the advocate board's outcomes are voting's on an independently drawn pool of the same task).
  P2, the adversary evolves on top of it where it pays: 24-seed mean of S_adv(Trap) - S_adv(Easy), where S_adv is the
      advocate's mean share among the selection arm's board groups; null: the advocate adds nothing (its outcome is the
      plain board's on an independently drawn pool of the same task; the board pays as measured).
Two primaries, so each threshold is its null's 97.5th percentile. Power under the bank's outcomes and under 'half'
(each of B and A takes V's outcome with probability 0.5). 3,000 replays per environment and mode (seed 20261009), 3,000
resampled 24-seed sets (seed 20261010).
Usage: thresholds.py [--out FILE]"""
from __future__ import annotations
import argparse, collections, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a28.common import S_advocate_given_board, S_board
from scripts.a28.power_and_price import environments, pools, replay

ROOT = pathlib.Path(__file__).resolve().parents[2]
N, REPS, G = 24, 3000, 12


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    E = environments(); P = pools()
    by_task = collections.defaultdict(list)
    for (p, rep), r in P.items():
        by_task[p].append(r)
    envs = {e: sorted(p for p in by_task if E["env"][p] == e) for e in ("Trap", "Easy")}
    rng = random.Random(20261009)
    sims = {(m, e): [replay(by_task, ts, m, rng, G)[0] for _ in range(REPS)] for m in ("bank", "half", "null_board", "null_adv") for e, ts in envs.items()}
    r2 = random.Random(20261010)

    def sets(stat, mode):
        out = []
        for _ in range(REPS):
            pr = [(stat(sims[(mode, "Trap")][i]), stat(sims[(mode, "Easy")][j])) for i, j in zip(r2.sample(range(REPS), N), r2.sample(range(REPS), N))]
            pr = [(x, y) for x, y in pr if x is not None and y is not None]
            out.append(st.mean(x - y for x, y in pr))
        return out
    res = {"note": __doc__.split("\n")[0], "tasks": {e: len(ts) for e, ts in envs.items()}, "generations": G, "seeds": N}
    for name, stat, null in (("P1_board", S_board, "null_board"), ("P2_advocate_given_board", S_advocate_given_board, "null_adv")):
        nul = sorted(sets(stat, null)); T = nul[int(0.975 * len(nul))]
        bk, hf = sets(stat, "bank"), sets(stat, "half")
        res[name] = {"T_null_97_5": round(T, 4), "power_bank": round(sum(x > T for x in bk) / REPS, 3),
                     "power_half": round(sum(x > T for x in hf) / REPS, 3),
                     "mean_contrast": {"null": round(st.mean(nul), 4), "bank": round(st.mean(bk), 4), "half": round(st.mean(hf), 4)}}
    res["predicted_mean_S"] = {}
    for m in ("bank", "half"):
        for e in envs:
            hs = sims[(m, e)]
            adv = [x for x in (S_advocate_given_board(h) for h in hs) if x is not None]
            res["predicted_mean_S"][f"{m}/{e}"] = {"board": round(st.mean(S_board(h) for h in hs), 3),
                                                   "advocate_given_board": round(st.mean(adv), 3),
                                                   "final_board": round(st.mean(h[-1]["share"]["selection"]["board"] for h in hs), 3),
                                                   "final_A": round(st.mean(h[-1]["share"]["selection"]["A"] for h in hs), 3)}
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
