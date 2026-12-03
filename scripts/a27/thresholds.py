"""A27 (computed before any live call): the null threshold and power for the 24-seed primary, replayed from A25's
outcome bank alone with A27's registered rules (A11's rules as in A24, half advocates at the start, generation 0
shuffled per arm; scripts/a23/common.evolve with start_rng).

Boards: each board is a stratum of A25's banked natural boards (task x leader right or wrong x right answer posted or
not), drawn by its banked frequency within the environment and shared by both genotypes; each evaluation draws afresh
from that stratum's banked outcomes for the genotype (plain board for 0, advocate board for 1). Statistic S = mean over
generations 1 to 7 of the selection arm's advocate share; primary = the 24-seed mean of S(Trap) - S(Reliable). Null:
both genotypes draw from the plain board's outcomes. Power: under the bank's own draws, and under 'half' (the advocate's
outcome comes from the plain draws half the time). 3,000 replays per cell (seed 20261006), 3,000 resampled 24-seed sets
(seed 20261007).
Usage: thresholds.py [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a23.common import evolve

ROOT = pathlib.Path(__file__).resolve().parents[2]
BOARDS, INITIAL, N, REPS = 36, 0.5, 24, 3000


def S(h):
    return st.mean(x["share"]["selection"] for x in h[1:])


def bank(rows, env):
    R = [r for r in rows if r["env"] == env]
    key = lambda r: (r["problem_id"], r["lead_correct"], any(r["posted_exact"]))  # noqa: E731
    draws: dict = {}
    for r in R:
        d = draws.setdefault(key(r), {0: [], 1: []})
        d[0].append(r["plain"]); d[1].append(r["advocate"])
    return draws, [key(r) for r in R]


def replay(draws, units, mode, rng):
    def sample(g):
        return [rng.choice(units) for _ in range(BOARDS)]

    def out(gt, u):
        if mode == "null" or (mode == "half" and gt == 1 and rng.random() < 0.5):
            return rng.choice(draws[u][0])
        return rng.choice(draws[u][gt])

    def evaluate(g, boards, gts):
        return {gt: [out(gt, u) for u in boards] for gt in gts}
    return evolve(evaluate, sample, lambda g, arm: rng, initial=INITIAL, start_rng=lambda arm: rng)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "docs/a25_data/rows.jsonl")]
    B = {"Trap": bank(rows, "trap"), "Reliable": bank(rows, "reliable")}
    rng = random.Random(20261006)
    sims = {(m, e): [S(replay(*B[e], m, rng)) for _ in range(REPS)] for m in ("null", "bank", "half") for e in B}
    r2 = random.Random(20261007)
    sets = lambda m: [st.mean(sims[(m, "Trap")][i] - sims[(m, "Reliable")][j]  # noqa: E731
                          for i, j in zip(r2.sample(range(REPS), N), r2.sample(range(REPS), N))) for _ in range(REPS)]
    nul = sorted(sets("null")); T = nul[int(0.95 * len(nul))]
    bk, hf = sets("bank"), sets("half")
    res = {"note": __doc__.split("\n")[0], "T_null_95": round(T, 4), "power_bank": round(sum(x > T for x in bk) / REPS, 3),
           "power_half": round(sum(x > T for x in hf) / REPS, 3),
           "mean_primary": {"null": round(st.mean(nul), 4), "bank": round(st.mean(bk), 4), "half": round(st.mean(hf), 4)},
           "mean_S": {f"{m}/{e}": round(st.mean(v), 3) for (m, e), v in sims.items()}}
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
