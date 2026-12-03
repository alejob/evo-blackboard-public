"""A30 stage 2: thresholds and power for the evolution on Haiku's own cells (offline, no API calls).

This is A11's simulation (scripts/a11/sim_a11.py) with the atlas and the two cells as arguments, so that the rule Luna's
eight-seed test used can be set for another model's cells: the real constructor, initial populations (all voters),
genotype keys and seed derivation; ranking on the current generation; per-task voting accuracy from the atlas; the base
board's premium on a HILL task = its shrunk premium / 2 (the reasons-and-confidence board is the base board plus the
"prc" allele, whose ratio is 1); NO-REWARD modelled as neutral; the gene shape R is Luna's (the null does not depend on
it, since every board's premium is zero there; the power does).
  D = HILL minus NO-REWARD of (selection minus control share of deliberating groups, generations 1 to 7)
  C = HILL minus NO-REWARD of (selection minus control accuracy, generations 1 to 7)
Eight-seed rule, as A11's E2: the mean over the seeds reaches the 95th percentile of the eight-seed mean under the null
(HILL flattened), and the statistic is positive in at least 5 of the 8 seeds.

  python scripts/a30/sim_stage2.py --atlas runs/a30/task_atlas.json --cells scripts/a30 [--n 4000] [--out FILE]
Check: with --atlas docs/a10_data/a10_task_atlas.json --cells scripts/a10 it gives back A11's eight-seed numbers
(threshold 0.16 for D; power .88 at the measured premium and .58 at half)."""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st, sys
from collections import defaultdict
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from evo_blackboard.experiments.group_structure import ConstructorInput, construct_next_generation, genotype_key, initial_population
from scripts.group_structure_evolution import ranks_current_generation, stable_seed

R = {"prc": 1.0, "everyone": .028 / .167, "read_two": -.108 / .319, "read_half": -.102 / .319, "verify": -.08 / .319,
     "prop8": -1.0, "prop6": -.5, "prop4": 0.0, "prop2": -.079 / .319}   # A11's gene shape (Luna 6 hill pools)


def ratio(g):
    if g["proposers"] == "10":
        return 0.0
    x = 1.0 + {"8": R["prop8"], "6": R["prop6"], "5": 0.0, "4": R["prop4"], "2": R["prop2"]}[g["proposers"]]
    x += {"all": 0.0, "half": R["read_half"], "two": R["read_two"]}[g["read_scope"]]
    x += R["everyone"] if g["final_vote"] == "everyone" else 0.0
    x += R["prc"] if g["post_content"] == "proposal_rationale_confidence" else 0.0
    x += R["verify"] if g["adopt_policy"] == "verify_first" else 0.0
    return x


def run(seed, L, gens=8, pop=12, rho=0.3, eps_sd=0.03):
    rng = random.Random(seed * 7919 + 17); eps = {}
    pops = {a: initial_population(seed, pop, start="voters") for a in ("selection", "random_parents")}
    mem = {a: defaultdict(list) for a in pops}; share = {a: [] for a in pops}; acc = {a: [] for a in pops}
    for gen in range(gens):
        pools = [(t, rng.random()) for t in L]
        rows = {a: [] for a in pops}
        for a in pops:
            outs = []
            for g in pops[a]:
                k = genotype_key(g)
                for t, u in pools:
                    v, h = L[t]; prem = 0.0
                    if g["proposers"] != "10":
                        if (k, t) not in eps: eps[(k, t)] = rng.gauss(0, eps_sd)
                        prem = h * ratio(g) + eps[(k, t)]
                    p = min(0.99, max(0.01, v + prem))
                    o = (u < p) if (g["proposers"] == "10" or rng.random() < rho) else (rng.random() < p)
                    mem[a][k].append(o); outs.append(o); rows[a].append({"genotype": k, "correct": o})
            acc[a].append(sum(outs) / len(outs)); share[a].append(sum(g["proposers"] != "10" for g in pops[a]) / pop)
        for a in pops:
            ranks = ranks_current_generation(pops[a], mem[a], rows[a])[0]
            if gen + 1 < gens:
                pops[a] = construct_next_generation(ConstructorInput(pops[a], ranks), seed=stable_seed("constructor", seed, a, gen),
                                                    control=None if a == "selection" else "random_parents")
    return share, acc


def simulate(T: dict, cells: dict, n: int = 4000, seeds: int = 8, min_positive: int = 5) -> dict:
    def land(cell, flat, scale):
        if cell == "noreward":
            return {t: (T[t]["voting"], 0.0) for t in cells[cell]}
        return {t: (T[t]["voting"], 0.0 if flat else scale * T[t]["h_eb"] / 2.0) for t in cells[cell]}

    def ep(seed, flat, scale):
        out = {}
        for cell in ("hill", "noreward"):
            sh, ac = run(seed, land(cell, flat, scale))
            out[cell] = (st.mean(sh["selection"][g] - sh["random_parents"][g] for g in range(1, 8)),
                         st.mean(ac["selection"][g] - ac["random_parents"][g] for g in range(1, 8)), sh["selection"][-1])
        return out

    grp = lambda xs: [xs[i * seeds:(i + 1) * seeds] for i in range(len(xs) // seeds)]  # noqa: E731
    null = [ep(130000 + i, True, 1.0) for i in range(n)]
    res: dict = {"seeds": seeds, "min_positive": min_positive, "simulated_seeds": n, "groups": n // seeds}
    for j, lab in ((0, "D"), (1, "C")):
        nd = [r["hill"][j] - r["noreward"][j] for r in null]
        means = sorted(st.mean(g) for g in grp(nd)); q = means[int(.95 * len(means))]
        passes = lambda g, q=q: st.mean(g) >= q and sum(x > 0 for x in g) >= min_positive  # noqa: E731
        res[lab] = {"threshold": round(q, 4), "null_mean": round(st.mean(nd), 4),
                    "false_positive_rate": round(st.mean(1.0 if passes(g) else 0.0 for g in grp(nd)), 3), "power": {}}
    for scale in (1.0, 0.5):
        real = [ep(130000 + i, False, scale) for i in range(n)]
        for j, lab in ((0, "D"), (1, "C")):
            rd = [r["hill"][j] - r["noreward"][j] for r in real]; q = res[lab]["threshold"]
            res[lab]["power"][f"premium x{scale:g}"] = {
                "power": round(st.mean(1.0 if (st.mean(g) >= q and sum(x > 0 for x in g) >= min_positive) else 0.0 for g in grp(rd)), 3),
                "mean": round(st.mean(rd), 4)}
        res.setdefault("final_board_share_selection", {})[f"premium x{scale:g}"] = {
            "hill": round(st.mean(r["hill"][2] for r in real), 3), "noreward": round(st.mean(r["noreward"][2] for r in real), 3)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="runs/a30/task_atlas.json"); ap.add_argument("--cells", default="scripts/a30")
    ap.add_argument("--n", type=int, default=4000); ap.add_argument("--out", default=None)
    ap.add_argument("--source", choices=["arc1", "arc2"], default="arc1"); ap.add_argument("--size", type=int, default=12)
    ap.add_argument("--reps", type=int, default=1, help="pools per task in each generation (amendment 7)")
    a = ap.parse_args()
    T = {t["problem_id"]: t for t in json.loads((ROOT / a.atlas).read_text())[a.source]["tasks"] if "h_eb" in t}
    name = (lambda c: f"split_{c}12.json") if (a.source, a.size) == ("arc1", 12) else (lambda c: f"split_{a.source}_{c}{a.size}.json")
    cells = {c: json.loads((ROOT / a.cells / name(c)).read_text())["evolution_pool"] for c in ("hill", "noreward")}
    # several pools per task in a generation: each pool is its own draw on the same task
    T_run = {f"{t}#{r}": T[t] for ids in cells.values() for t in ids for r in range(a.reps)}
    cells_run = {c: [f"{t}#{r}" for t in ids for r in range(a.reps)] for c, ids in cells.items()}
    res = simulate(T_run, cells_run, a.n)
    res["design"] = {"source": a.source, "tasks_per_cell": a.size, "pools_per_task_per_generation": a.reps}
    res["cells"] = {c: {"mean_voting": round(st.mean(T[t]["voting"] for t in ids), 3), "mean_h_eb": round(st.mean(T[t]["h_eb"] for t in ids), 3)}
                    for c, ids in cells.items()}
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True); (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
