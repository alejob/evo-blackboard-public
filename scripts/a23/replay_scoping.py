"""Scoping only (no model calls, not a registered test): would A11-style selection adopt a devil's advocate gene where
consensus is often wrong? Each board's outcome for each genotype is its recorded single draw: plain board = A17's G0,
advocate (triggered) = A22's DA on boards where 3+ of 5 posted answers agree. Environment = consensus boards, a share
p of them with a wrong leader. A11's machinery: population 12, top 4 kept, 8 offspring from random pairs of the 4,
the advocate gene flips with probability m per offspring (0.6 x 1/6: one gene of a six-gene genome), current-generation
ranking (pooled over copies; ties to the incumbent with more evaluations, then index), random-parent control arm in
lockstep on the same boards, generation 0 all without the advocate, 8 generations, B boards per generation."""
import json, pathlib, random, statistics as st, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
key = lambda r: (r["version"], r["problem_id"], r["k"], r["board"])
a17 = {key(r): r for r in map(json.loads, open(ROOT / "docs/a17_data/rows.jsonl"))}
a22 = [json.loads(l) for l in open(ROOT / "docs/a22_data/planted_rows.jsonl")]
def pool(src):
    right, wrong = [], []
    for r in a22:
        if r["source"] != src or r["lead_count"] < 3: continue
        pair = (int(a17[key(r)]["board_correct"]), int(r["DA"]["board_correct"]))   # (plain, advocate)
        (right if r["lead_correct"] else wrong).append(pair)
    return right, wrong

def run(right, wrong, p, B, m, rng, gens=8, pop=12, keep=4):
    arms = {"sel": [0] * pop, "ctl": [0] * pop}        # 1 = advocate
    evals = {"sel": {0: 0, 1: 0}, "ctl": {0: 0, 1: 0}}
    shares = {"sel": [], "ctl": []}
    for g in range(gens):
        boards = [rng.choice(wrong) if rng.random() < p else rng.choice(right) for _ in range(B)]
        acc = {gt: sum(b[gt] for b in boards) / B for gt in (0, 1)}
        for arm in ("sel", "ctl"):
            P = arms[arm]; shares[arm].append(sum(P) / pop)
            for gt in set(P): evals[arm][gt] += B * P.count(gt)
            if g == gens - 1: break
            if arm == "sel":
                order = sorted(range(pop), key=lambda i: (-acc[P[i]], -evals[arm][P[i]], i))
                parents = [P[i] for i in order[:keep]]; elites = list(parents)
            else:
                parents = [rng.choice(P) for _ in range(keep)]; elites = [rng.choice(P) for _ in range(keep)]
            kids = []
            while len(kids) < pop - keep:
                c = rng.choice((rng.choice(parents), rng.choice(parents)))   # uniform crossover of a one-gene genome
                if rng.random() < m: c = 1 - c
                kids.append(c)
            arms[arm] = elites + kids
    D = st.mean(s - c for s, c in zip(shares["sel"][1:], shares["ctl"][1:]))
    return D, shares["sel"][-1], st.mean(shares["sel"][4:])

for src in ("arc1",):
    right, wrong = pool(src)
    gain = st.mean(a - b for b, a in wrong); cost = st.mean(b - a for b, a in right)
    print(f"{src}: {len(right)} right-consensus boards (advocate - plain {-100*cost:+.1f}), {len(wrong)} wrong (advocate - plain {100*gain:+.1f}); break-even p* = {cost/(cost+gain):.2f}")
    for B in (12, 24, 36):
        print(f"  boards per generation B = {B}")
        for p in (0.10, 0.25, 0.50, 0.75):
            rng = random.Random(20261003)
            res = [run(right, wrong, p, B, 0.1, rng) for _ in range(4000)]
            Ds = [r[0] for r in res]
            eight = []
            for _ in range(2000):
                smp = rng.sample(res, 8); eight.append(st.mean(r[0] for r in smp))
            eight.sort()
            print(f"    p = {p:.2f}: mean D {st.mean(Ds):+.3f}; final selection share {st.mean(r[1] for r in res):.2f}; "
                  f"late share (gens 4-7) {st.mean(r[2] for r in res):.2f}; 8-seed mean D: 5th-95th pct [{eight[100]:+.3f}, {eight[1900]:+.3f}]")
