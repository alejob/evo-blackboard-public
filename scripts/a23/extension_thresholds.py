"""A23 extension (registered before seeds 123109 to 123116 ran): null thresholds and power for an n-seed test, from
the outcome bank alone (no live evolution data). Null: both genotypes draw from the plain board's three outcomes per
board; alternative: the bank's own draws (advocate and plain). 2,000 replayed populations per environment (the same
replays as analyze_a23.py part 1), then 4,000 random n-seed sets per n (seed 20261004) for the mean of D(Hi) - D(Lo)."""
from __future__ import annotations
import json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a23.analyze_a23 import bank_draws, replay
from scripts.a23.common import adoption_D

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    draws, right, wrong = bank_draws("runs/a23/bank")
    D = {(null, w): [adoption_D(replay(draws, right, wrong, w, rep, null)) for rep in range(2000)]
         for null in (True, False) for w in (4, 27)}
    rng = random.Random(20261004)
    out = {}
    for n in (8, 16):
        nul = sorted(st.mean(a - b for a, b in zip(rng.sample(D[(True, 27)], n), rng.sample(D[(True, 4)], n))) for _ in range(4000))
        T = nul[int(0.95 * 4000)]
        alt = [st.mean(a - b for a, b in zip(rng.sample(D[(False, 27)], n), rng.sample(D[(False, 4)], n))) for _ in range(4000)]
        out[n] = {"T_null_95": round(T, 4), "power_vs_bank_replay": round(sum(x > T for x in alt) / len(alt), 3),
                  "alt_mean": round(st.mean(alt), 4)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
