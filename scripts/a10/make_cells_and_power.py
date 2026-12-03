"""A10 evolution cells for Luna 6 and an offline power check for options A and B. Offline only, no API calls.

CELLS (rule stated here and applied mechanically to runs/probes/a10_task_atlas.json, ARC-AGI-1 only: the larger
candidate set, and continuity with A6 and with Luna 5.6's hill tasks):
  HILL-12     = the 12 tasks with the largest shrunk premium of the 5+5 reasons+confidence board (h_eb).
  NO-REWARD-12 = from the tasks with h_eb <= 0.11, the 12 chosen by nearest-unused matching on in-run solo rate,
                 taking HILL tasks in ascending solo order (difficulty-matched, premium near zero).

POWER (surrogate as in scripts/a7/sim_a7.py: the runner's real constructor, initial populations, genotype keys and
seed derivation; the new fitness-only ranking; per-task voting accuracy from the atlas; premium of a genotype =
hill height x gene-model ratio). Two gene-model shapes: Luna 6 as measured on the reward curve (unmeasured alleles
interpolated), and A6's Luna 5.6 evolution fit. Hill height for the base board (5, all, deliberators, grid, free)
= h_eb x base / (base + prc). Endpoints:
  A (mixed start, 2 seeds): C_G = G(HILL) - G(NO-REWARD), G = mean over gens 1-7 of selection minus control accuracy.
  B (voters start): the same accuracy-gap contrast, and C_S = selection minus control share of near-optimal boards
  (4 to 6 proposers, read all), gens 1-7, HILL minus NO-REWARD. Both endpoints are reported for A and B.
  Success = mean over seeds >= q95 of the null (HILL flattened) and every seed positive."""
import json, random, statistics as st, sys, pathlib
from collections import defaultdict
root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from evo_blackboard.experiments.group_structure import ConstructorInput, construct_next_generation, initial_population, genotype_key
from scripts.group_structure_evolution import ranks_fitness_only, stable_seed

atlas = json.loads((root / "runs/probes/a10_task_atlas.json").read_text())["arc1"]["tasks"]
T = {t["problem_id"]: t for t in atlas if "h_eb" in t}
ranked = sorted(T.values(), key=lambda t: -t["h_eb"])
hill = [t["problem_id"] for t in ranked[:12]]
pool = sorted([t for t in T.values() if t["h_eb"] <= 0.11 and t["problem_id"] not in hill], key=lambda t: t["solo"])
used, nor = set(), []
for h in sorted(hill, key=lambda p: T[p]["solo"]):
    best = min((t for t in pool if t["problem_id"] not in used), key=lambda t: abs(t["solo"] - T[h]["solo"]))
    used.add(best["problem_id"]); nor.append(best["problem_id"])
cells = {"hill": sorted(hill), "noreward": sorted(nor)}
for c, ids in cells.items():
    json.dump({"evolution_pool": ids, "note": f"A10 {c.upper()}-12 for Luna 6 (ARC-AGI-1), by the rule in scripts/a10/make_cells_and_power.py",
               "per_task": {i: {k: T[i][k] for k in ("solo", "voting", "grid_D", "prc_D", "prc_E", "h_eb")} for i in ids}},
              open(root / f"scripts/a10/split_{c}12.json", "w"), indent=1)
    print(f"{c:9s}: mean solo {st.mean(T[i]['solo'] for i in ids):.3f}  voting {st.mean(T[i]['voting'] for i in ids):.3f}  "
          f"prc_D {st.mean(T[i]['prc_D'] for i in ids):.3f}  h_eb {st.mean(T[i]['h_eb'] for i in ids):+.3f}")

SHAPES = {  # ratios to the base-board premium
    "luna6_measured": {"prc": .042 / .062, "everyone": -.021 / .062, "read_two": -.083 / .062, "read_half": -.083 / .062 / 2,
                       "verify": -.021 / .062, "prop8": -.114 / .062, "prop6": -.114 / .062 / 2, "prop4": 0.0, "prop2": -.079 / .319},
    "luna6_hill_pools": {"prc": .167 / .167, "everyone": .028 / .167, "read_two": -.108 / .319, "read_half": -.102 / .319,
                         "verify": -.08 / .319, "prop8": -.167 / .167, "prop6": -.167 / .167 / 2, "prop4": 0.0, "prop2": -.079 / .319},
    "luna56_a6_fit": {"prc": .095 / .319, "everyone": -.005 / .319, "read_two": -.108 / .319, "read_half": -.102 / .319,
                      "verify": -.08 / .319, "prop8": -.082 / .319, "prop6": -.067 / .319, "prop4": -.084 / .319, "prop2": -.079 / .319},
}


def ratio(g, R):
    if g["proposers"] == "10": return 0.0
    x = 1.0 + {"8": R["prop8"], "6": R["prop6"], "5": 0.0, "4": R["prop4"], "2": R["prop2"]}[g["proposers"]]
    x += {"all": 0.0, "half": R["read_half"], "two": R["read_two"]}[g["read_scope"]]
    x += R["everyone"] if g["final_vote"] == "everyone" else 0.0
    x += R["prc"] if g["post_content"] == "proposal_rationale_confidence" else 0.0
    x += R["verify"] if g["adopt_policy"] == "verify_first" else 0.0
    return x


def landscape(cell, R, flat=False, scale=1.0):
    return {t: (T[t]["voting"], 0.0 if flat else scale * T[t]["h_eb"] / (1.0 + R["prc"])) for t in cells[cell]}


def good(g):  # near-optimal structure on Luna 6's curve: four to six proposers, every deliberator reads all proposals
    return g["proposers"] in ("4", "5", "6") and g["read_scope"] == "all"


def run(seed, land, R, start, gens=8, pop=12, rho=0.3, eps_sd=0.03):
    rng = random.Random(seed * 7919 + 17); eps = {}
    pops = {a: initial_population(seed, pop, start=start) for a in ("selection", "random_parents")}
    mem = {a: defaultdict(list) for a in pops}; share = {a: [] for a in pops}; acc = {a: [] for a in pops}
    for gen in range(gens):
        pools = [(t, rng.random()) for t in land]
        for a in pops:
            outs = []
            for g in pops[a]:
                k = genotype_key(g)
                for t, u in pools:
                    v, h = land[t]
                    prem = 0.0
                    if g["proposers"] != "10":
                        if (k, t) not in eps: eps[(k, t)] = rng.gauss(0, eps_sd)
                        prem = h * ratio(g, R) + eps[(k, t)]
                    p = min(0.99, max(0.01, v + prem))
                    o = (u < p) if rng.random() < rho else (rng.random() < p)
                    mem[a][k].append(o); outs.append(o)
            acc[a].append(sum(outs) / len(outs)); share[a].append(sum(good(g) for g in pops[a]) / pop)
        for a in pops:
            ranks, _ = ranks_fitness_only(pops[a], mem[a])
            if gen + 1 < gens:
                pops[a] = construct_next_generation(ConstructorInput(pops[a], ranks), seed=stable_seed("constructor", seed, a, gen),
                                                    control=None if a == "selection" else "random_parents")
    return share, acc


def endpoints(seed, R, start, flat, scale):
    out = {}
    for cell in ("hill", "noreward"):
        sh, ac = run(seed, landscape(cell, R, flat and cell == "hill", scale), R, start)
        out[cell] = {"G": st.mean(ac["selection"][g] - ac["random_parents"][g] for g in range(1, 8)),
                     "S": st.mean(sh["selection"][g] - sh["random_parents"][g] for g in range(1, 8)), "final_share": sh["selection"][-1]}
    return out


def grp(xs, k): return [xs[i * k:(i + 1) * k] for i in range(len(xs) // k)]


N = int(sys.argv[1]) if len(sys.argv) > 1 else 240
res = {}
for shape, R in SHAPES.items():
    for scale in (1.0, 1 / 3):
        for opt, start in (("A", "default"), ("B", "voters")):
            A = {}
            for name, flat in (("null", True), ("real", False)):
                rows = [endpoints(120000 + i, R, start, flat, scale) for i in range(N)]
                for stat in ("G", "S"):
                    A[name + stat] = [r["hill"][stat] - r["noreward"][stat] for r in rows]
                A[name + "_good_share_hill"] = st.mean(r["hill"]["final_share"] for r in rows)
                A[name + "_good_share_nor"] = st.mean(r["noreward"]["final_share"] for r in rows)
            line = f"{shape:16s} hill x{scale:.2f} option {opt}:"
            for stat, lab in (("G", "accuracy gap"), ("S", "good-board share")):
                line += f" {lab} {st.mean(A['real' + stat]):+.3f} ->"
                for k in (2, 4):
                    q = sorted(st.mean(g) for g in grp(A["null" + stat], k))[int(.95 * (N // k))]
                    pw = st.mean(1.0 if (st.mean(g) >= q and all(x > 0 for x in g)) else 0.0 for g in grp(A["real" + stat], k))
                    line += f" {k}s {pw:.2f}"
                line += " |"
            line += f" final good-board share, selection: hill {A['real_good_share_hill']:.2f} no-reward {A['real_good_share_nor']:.2f}"
            print(line, flush=True)
            res[f"{shape}_x{scale:.2f}_{opt}"] = A
json.dump(res, open(root / "runs/probes/a10_power.json", "w"))
