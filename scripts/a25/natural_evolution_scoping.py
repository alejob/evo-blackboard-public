"""A25 follow-on scoping (offline, no calls): the power of a natural evolution test of the devil's advocate, replayed from
A25's live outcomes. NOT a registration; a natural evolution test would be registered on its own before any call.

Design replayed: A24's (scripts/a24/thresholds.py) with natural environments in place of planted ones. Trap: each
generation's 36 boards are natural consensus boards from the 13 trap tasks (task uniform); Reliable: from the 42
reliable tasks. Half advocates at the start, A11's rules (scripts/a23/common.evolve), 8 generations; S = mean over
generations 1 to 7 of the selection arm's advocate share; primary = the 24-seed mean of S(Trap) - S(Reliable).
Outcome models, each evaluation drawing afresh from A25's banked boards:
  task     a draw from the task's banked outcomes for that institution (independent across genotypes);
  stratum  the board is a stratum (task x leader right or wrong x right answer posted or not) drawn by its banked
           frequency, shared by both genotypes; each genotype draws from that stratum's banked outcomes.
Null: both genotypes draw from the plain board's outcomes. Power: under the bank's own draws, and under 'half' (the
advocate's outcome comes from the plain draws half the time). 2,000 replays per cell (seed 20261004), 2,000 resampled
24-seed sets.
Tie side: A24's generation 0 lists the advocates first, and selection breaks exact accuracy ties by evaluations, then by
index, so at generation 0 every tie goes to the advocates; on reliable tasks, where both boards are about 99 percent
right, most generations tie. 'stratum_random_tie_side' repeats the stratum model with the side that comes first drawn at
random per replay (the gene's labels swapped in half the replays), as a shuffled generation 0 would.
Usage: natural_evolution_scoping.py --run DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a23.common import evolve

BOARDS, INITIAL, N, REPS = 36, 0.5, 24, 2000


def S(h):
    return st.mean(x["share"]["selection"] for x in h[1:])


def bank(rows, env, model):
    R = [r for r in rows if r["env"] == env]
    if model == "task":
        units = sorted({r["problem_id"] for r in R})
        key = lambda r: r["problem_id"]  # noqa: E731
    else:
        key = lambda r: (r["problem_id"], r["lead_correct"], any(r["posted_exact"]))  # noqa: E731
        units = [key(r) for r in R]   # drawn by banked frequency
    out = {}
    for r in R:
        d = out.setdefault(key(r), {0: [], 1: []})
        d[0].append(r["plain"]); d[1].append(r["advocate"])
    return out, units


def replay(draws, units, mode, rng, swap=False):
    def sample(g):
        return [rng.choice(units) for _ in range(BOARDS)]

    def out(gt, u):
        if mode == "null" or (mode == "half" and gt == 1 and rng.random() < 0.5):
            return rng.choice(draws[u][0])
        return rng.choice(draws[u][gt])

    def evaluate(g, boards, gts):   # with swap, evolve's genotype 1 is the plain board
        return {gt: [out(gt ^ swap, u) for u in boards] for gt in gts}
    h = evolve(evaluate, sample, lambda g, arm: rng, initial=INITIAL)
    if swap:
        for x in h:
            x["share"] = {a: 1 - v for a, v in x["share"].items()}
    return h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]
    rows = [json.loads(l) for l in open(root / a.run / "rows.jsonl")]
    res = {"note": __doc__.split("\n")[0]}
    for variant in ("task", "stratum", "stratum_random_tie_side"):
        model = variant.split("_")[0]
        rng = random.Random(20261004)
        B = {e: bank(rows, e, model) for e in ("trap", "reliable")}
        sw = (lambda: rng.random() < 0.5) if variant.endswith("tie_side") else (lambda: False)
        sims = {(m, e): [S(replay(*B[e], m, rng, sw())) for _ in range(REPS)] for m in ("null", "bank", "half") for e in B}
        r2 = random.Random(20261005)
        sets = lambda m: [st.mean(sims[(m, "trap")][i] - sims[(m, "reliable")][j]  # noqa: E731
                              for i, j in zip(r2.sample(range(REPS), N), r2.sample(range(REPS), N))) for _ in range(REPS)]
        nul = sorted(sets("null")); T = nul[int(0.95 * len(nul))]
        bk, hf = sets("bank"), sets("half")
        res[variant] = {"T_null_95": round(T, 4), "power_bank": round(sum(x > T for x in bk) / REPS, 3),
                      "power_half": round(sum(x > T for x in hf) / REPS, 3),
                      "mean_primary": {"bank": round(st.mean(bk), 3), "half": round(st.mean(hf), 3)},
                      "mean_S": {f"{m}/{e}": round(st.mean(v), 3) for (m, e), v in sims.items()}}
    txt = json.dumps(res, indent=1)
    if a.out:
        (root / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
