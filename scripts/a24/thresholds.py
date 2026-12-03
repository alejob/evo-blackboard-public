"""A24 (registered before any live call): the null threshold and power for the 24-seed primary, from A23's outcome
bank alone. Design as registered: half advocates at the start, Hi = 27 of 36 boards with a wrong leader, Lo0 = 0 of 36,
A11's rules (scripts/a23/common.evolve), 8 generations. Statistic S = mean over generations 1 to 7 of the selection
arm's advocate share; primary = the 24-seed mean of S(Hi) - S(Lo0). Null: both genotypes draw from the plain board's
three bank outcomes per board. Power: under the bank's own draws, and under 'half' (the advocate's outcome comes from
the plain draws half the time; about the live A23 effect). 3,000 replays per cell (seed 20261004), 3,000 resampled
24-seed sets."""
from __future__ import annotations
import json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a23.analyze_a23 import bank_draws
from scripts.a23.common import evolve

ENVS = {"Hi": 27, "Lo0": 0}
BOARDS, INITIAL, N = 36, 0.5, 24


def S(h):
    return st.mean(x["share"]["selection"] for x in h[1:])


def replay(draws, right, wrong, w, mode, rng):
    def sample(g):
        return rng.sample(wrong, w) + rng.sample(right, BOARDS - w)

    def out(gt, k):
        if mode == "null" or (mode == "half" and gt == 1 and rng.random() < 0.5):
            return rng.choice(draws[k][0])
        return rng.choice(draws[k][gt])

    def evaluate(g, boards, gts):
        return {gt: [out(gt, k) for k in boards] for gt in gts}
    return evolve(evaluate, sample, lambda g, arm: rng, initial=INITIAL)


def main():
    draws, right, wrong = bank_draws("runs/a23/bank")
    rng = random.Random(20261004)
    res = {(m, e): [S(replay(draws, right, wrong, w, m, rng)) for _ in range(3000)] for m in ("null", "bank", "half") for e, w in ENVS.items()}
    r2 = random.Random(20261005)
    sets = lambda m: [st.mean(res[(m, "Hi")][i] - res[(m, "Lo0")][j] for i, j in zip(r2.sample(range(3000), N), r2.sample(range(3000), N))) for _ in range(3000)]  # noqa: E731
    nul = sorted(sets("null")); T = nul[int(0.95 * len(nul))]
    out = {"T_null_95": round(T, 4), "power_bank": round(sum(x > T for x in sets("bank")) / 3000, 3),
           "power_half": round(sum(x > T for x in sets("half")) / 3000, 3),
           "mean_S": {f"{m}/{e}": round(st.mean(v), 3) for (m, e), v in res.items()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
