"""A45 step 2 (offline replay, no calls; 27 October 2026): does a market between two firms change what selection picks?

The registered evolutions' surrogate (scripts/a30/sim_stage2.py, itself A11's): the real constructor, initial
populations (all voters), genotype keys and seed derivation; ranking on the current generation; per-task voting
accuracy from the focal model's atlas; a board's premium on a HILL task = its shrunk premium / 2 times A11's gene shape;
NO-REWARD modelled as neutral. The one change is the payoff of a right answer on puzzle t:
  isolated   1 (the registered rule);
  split      1 - q(t)/2: the contract is split when the rival also solves it (random matching: each group meets a
             randomly drawn rival group, so q(t) is the share of the rival's groups right on t this generation);
  exclusive  1 - q(t): a contract pays only when the rival fails it (identical products, so any tie competes the
             payoff away).
Rivals, on the same puzzles: frozen (the other model's groups stay voters, its logged rates); coevolving (the other model
evolves under the same market rule against the focal firm); or a second population of the focal model (same model,
other seeds). The rival's landscape is its own atlas: its voting accuracy, and its board premium = its shrunk premium / 2
where its atlas has one (else 0), on both cells. The control arm draws parents at random, so its payoff never matters.
  D = HILL minus NO-REWARD of (selection minus control share of deliberating groups, generations 1 to 7), per seed;
  the registered eight-seed rule: the eight-seed mean reaches the 95th percentile of its null (HILL flattened) and D > 0
  in at least 5 of the 8 seeds. Each arm gets its own null.
Check: the isolated arm is sim_stage2's run (it reproduces A11's and A30's thresholds).

    python scripts/a45/market_replay.py [--n 2000] [--out docs/a45_data/market_replay.json]"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics as st
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from evo_blackboard.experiments.group_structure import ConstructorInput, construct_next_generation, genotype_key, initial_population  # noqa: E402
from scripts.a30.sim_stage2 import ratio  # noqa: E402
from scripts.group_structure_evolution import stable_seed  # noqa: E402

ATLAS = {"luna": "docs/a10_data/a10_task_atlas.json", "haiku": "docs/a30_data/task_atlas.json"}
CELLS = {"luna": "scripts/a10", "haiku": "scripts/a30"}
OTHER = {"luna": "haiku", "haiku": "luna"}


def outcomes(rng, eps, pop, L, pools, rho, eps_sd):
    """sim_stage2's draw for one population on one generation's shared pools: [(genotype, task, correct)]."""
    out = []
    for g in pop:
        k = genotype_key(g)
        for t, u in pools:
            v, h = L[t]; prem = 0.0
            if g["proposers"] != "10":
                if (k, t) not in eps:
                    eps[(k, t)] = rng.gauss(0, eps_sd)
                prem = h * ratio(g) + eps[(k, t)]
            p = min(0.99, max(0.01, v + prem))
            o = (u < p) if (g["proposers"] == "10" or rng.random() < rho) else (rng.random() < p)
            out.append((k, t, o))
    return out


def ranks(pop, memory, rows, w):
    """ranks_current_generation with each right answer paid w[t] instead of 1 (w = 1 gives the registered ranking)."""
    cur: dict = {}
    for k, t, o in rows:
        cur.setdefault(k, []).append(w[t] if o else 0.0)
    stats = []
    for i, g in enumerate(pop):
        k = genotype_key(g); c = cur.get(k, [])
        stats.append((-(sum(c) / len(c) if c else 0.0), -len(memory[k]), i))
    r = [0] * len(pop)
    for pos, (_, _, i) in enumerate(sorted(stats)):
        r[i] = pos
    return r


def weights(rule, rows_rival, tasks):
    if rule == "isolated" or rows_rival is None:
        return {t: 1.0 for t in tasks}
    right, n = defaultdict(int), defaultdict(int)
    for _, t, o in rows_rival:
        right[t] += o; n[t] += 1
    q = {t: right[t] / n[t] for t in tasks}
    return {t: 1.0 - (q[t] / 2 if rule == "split" else q[t]) for t in tasks}


def run(seed, LF, LR, rule, rival, gens=8, pop=12, rho=0.3, eps_sd=0.03):
    """One seed. rival: None, "frozen" or "coevolve". Returns the focal arms' board share and accuracy by generation,
    and the focal selection firm's share of the market's points."""
    rng = random.Random(seed * 7919 + 17); eps = {}
    pops = {a: initial_population(seed, pop, start="voters") for a in ("selection", "random_parents")}
    mem = {a: defaultdict(list) for a in pops}; share = {a: [] for a in pops}; acc = {a: [] for a in pops}
    if rival:
        rrng = random.Random(seed * 7919 + 29); reps = {}; rpop = initial_population(seed + 500000, pop, start="voters"); rmem = defaultdict(list)
    pts = [0.0, 0.0]; tasks = list(LF)
    for gen in range(gens):
        rows = {}; pools = [(t, rng.random()) for t in LF]   # one set of pools per generation, shared by both arms
        for a in pops:
            rows[a] = outcomes(rng, eps, pops[a], LF, pools, rho, eps_sd)
            for k, _, o in rows[a]:
                mem[a][k].append(o)
            acc[a].append(sum(o for *_, o in rows[a]) / len(rows[a])); share[a].append(sum(g["proposers"] != "10" for g in pops[a]) / pop)
        rrows = None
        if rival:
            rrows = outcomes(rrng, reps, rpop, LR, [(t, rrng.random()) for t in LR], rho, eps_sd)
            for k, _, o in rrows:
                rmem[k].append(o)
        w = weights(rule, rrows, tasks)
        if rival:
            wr = weights(rule, rows["selection"], tasks)
            pts[0] += sum(w[t] for _, t, o in rows["selection"] if o) / pop; pts[1] += sum(wr[t] for _, t, o in rrows if o) / pop
        if gen + 1 < gens:
            for a in pops:
                r = ranks(pops[a], mem[a], rows[a], w) if a == "selection" else [0] * pop   # the control ignores ranks
                pops[a] = construct_next_generation(ConstructorInput(pops[a], r), seed=stable_seed("constructor", seed, a, gen),
                                                    control=None if a == "selection" else "random_parents")
            if rival == "coevolve":
                rpop = construct_next_generation(ConstructorInput(rpop, ranks(rpop, rmem, rrows, wr)),
                                                 seed=stable_seed("constructor", seed + 500000, "selection", gen), control=None)
    return share, acc, (pts[0] / (pts[0] + pts[1]) if rival and sum(pts) else None)


def landscapes(focal, rival_model, flat):
    A = {m: {t["problem_id"]: t for part in ("arc1", "arc2") for t in json.loads((ROOT / ATLAS[m]).read_text())[part]["tasks"]} for m in ATLAS}
    cells = {c: json.loads((ROOT / CELLS[focal] / f"split_{c}12.json").read_text())["evolution_pool"] for c in ("hill", "noreward")}
    out = {}
    for c, ids in cells.items():
        LF = {t: (A[focal][t]["voting"], 0.0 if (c == "noreward" or flat) else A[focal][t]["h_eb"] / 2.0) for t in ids}
        if rival_model == focal:
            LR = LF
        else:
            LR = {t: (A[rival_model][t]["voting"], A[rival_model][t].get("h_eb", 0.0) / 2.0) for t in ids}
        out[c] = (LF, LR)
    return out


def arm(focal, rival_model, rule, rival, n, seeds=8, min_positive=5):
    grp = lambda xs: [xs[i * seeds:(i + 1) * seeds] for i in range(len(xs) // seeds)]  # noqa: E731

    def ep(seed, flat):
        out = {}
        for c, (LF, LR) in landscapes(focal, rival_model, flat).items():
            sh, ac, ms = run(seed, LF, LR, rule, rival)
            out[c] = (st.mean(sh["selection"][g] - sh["random_parents"][g] for g in range(1, 8)), sh["selection"][-1], ms)
        return out
    null = [ep(130000 + i, True) for i in range(n)]; real = [ep(130000 + i, False) for i in range(n)]
    nd = [r["hill"][0] - r["noreward"][0] for r in null]; rd = [r["hill"][0] - r["noreward"][0] for r in real]
    q = sorted(st.mean(g) for g in grp(nd))[int(.95 * len(nd) // seeds)]
    passes = lambda g: st.mean(g) >= q and sum(x > 0 for x in g) >= min_positive  # noqa: E731
    res = {"focal": focal, "rival": None if rival is None else (rival_model if rival_model != focal else f"second {focal} population"),
           "rule": rule, "rival_mode": rival, "simulated_seeds": n,
           "D_threshold": round(q, 4), "D_mean": round(st.mean(rd), 4), "D_seed_sd": round(st.stdev(rd), 4),
           "power": round(st.mean(1.0 if passes(g) else 0.0 for g in grp(rd)), 3),
           "false_positive_rate": round(st.mean(1.0 if passes(g) else 0.0 for g in grp(nd)), 3),
           "final_board_share": {c: round(st.mean(r[c][1] for r in real), 3) for c in ("hill", "noreward")}}
    if rival:
        res["focal_market_share"] = {c: round(st.mean(r[c][2] for r in real), 3) for c in ("hill", "noreward")}
    return res, rd


ARMS = [("isolated", None, None), ("split", "frozen", "other"), ("split", "coevolve", "other"), ("split", "coevolve", "same"),
        ("exclusive", "frozen", "other"), ("exclusive", "coevolve", "other"), ("exclusive", "coevolve", "same")]


def _arm(job):
    focal, rule, mode, who, n = job
    return arm(focal, focal if who == "same" else OTHER[focal], rule, mode, n)


def main() -> None:
    import multiprocessing as mp
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2000); ap.add_argument("--out", default="docs/a45_data/market_replay.json")
    ap.add_argument("--focal", choices=["luna", "haiku", "both"], default="both")
    a = ap.parse_args(); res = {"note": __doc__.split("\n")[0], "arms": []}
    jobs = [(focal, rule, mode, who, a.n) for focal in (("luna", "haiku") if a.focal == "both" else (a.focal,)) for rule, mode, who in ARMS]
    with mp.Pool(min(len(jobs), mp.cpu_count())) as pool:
        done = pool.map(_arm, jobs)
    base = {}
    for job, (r, rd) in zip(jobs, done):
        if job[1] == "isolated":
            base[job[0]] = rd
    for job, (r, rd) in zip(jobs, done):
        if job[1] != "isolated":   # paired by seed against the isolated arm (same seeds; same focal draws until the populations diverge)
            diff = [x - y for x, y in zip(rd, base[job[0]])]
            r["D_minus_isolated"] = {"mean": round(st.mean(diff), 4), "se": round(st.stdev(diff) / len(diff) ** .5, 4),
                                     "eight_seed_sd": round(st.stdev(diff) / 8 ** .5, 4)}
        res["arms"].append(r); print(json.dumps(r), flush=True)
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
