"""A11 offline power check (no API calls): option B (voters start) with the new --ranking current_generation,
HILL-12 vs NO-REWARD-12 from A10. Same surrogate as scripts/a10/make_cells_and_power.py (real constructor, initial
populations, genotype keys, seed derivation; Luna 6 per-task voting accuracy and shrunk hill heights; gene shape =
Luna 6 hill pools). NO-REWARD is modelled as neutral (the A10 runs measured board minus voting within a generation at
-.014 to +.002 there) and, as a variant, at its shrunk atlas premium (+.023).
Endpoints per seed: D = HILL minus NO-REWARD of (selection minus control share of deliberating groups, gens 1-7);
C = HILL minus NO-REWARD of (selection minus control accuracy, gens 1-7). Null = HILL flattened."""
import json, random, statistics as st, sys, pathlib
from collections import defaultdict
root = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(root))
from evo_blackboard.experiments.group_structure import ConstructorInput, construct_next_generation, initial_population, genotype_key
from scripts.group_structure_evolution import ranks_fitness_only, ranks_current_generation, stable_seed

T = {t["problem_id"]: t for t in json.loads((root / "runs/probes/a10_task_atlas.json").read_text())["arc1"]["tasks"] if "h_eb" in t}
cells = {c: json.loads((root / f"scripts/a10/split_{c}12.json").read_text())["evolution_pool"] for c in ("hill", "noreward")}
R = {"prc": 1.0, "everyone": .028 / .167, "read_two": -.108 / .319, "read_half": -.102 / .319, "verify": -.08 / .319,
     "prop8": -1.0, "prop6": -.5, "prop4": 0.0, "prop2": -.079 / .319}

def ratio(g):
    if g["proposers"] == "10": return 0.0
    x = 1.0 + {"8": R["prop8"], "6": R["prop6"], "5": 0.0, "4": R["prop4"], "2": R["prop2"]}[g["proposers"]]
    x += {"all": 0.0, "half": R["read_half"], "two": R["read_two"]}[g["read_scope"]]
    x += R["everyone"] if g["final_vote"] == "everyone" else 0.0
    x += R["prc"] if g["post_content"] == "proposal_rationale_confidence" else 0.0
    x += R["verify"] if g["adopt_policy"] == "verify_first" else 0.0
    return x

def land(cell, flat, scale, nor_premium):
    if cell == "noreward":
        return {t: (T[t]["voting"], (T[t]["h_eb"] / 2.0) if nor_premium else 0.0) for t in cells[cell]}
    return {t: (T[t]["voting"], 0.0 if flat else scale * T[t]["h_eb"] / 2.0) for t in cells[cell]}

def run(seed, L, ranking, gens=8, pop=12, rho=0.3, eps_sd=0.03):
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
            ranks = (ranks_current_generation(pops[a], mem[a], rows[a])[0] if ranking == "current_generation"
                     else ranks_fitness_only(pops[a], mem[a])[0])
            if gen + 1 < gens:
                pops[a] = construct_next_generation(ConstructorInput(pops[a], ranks), seed=stable_seed("constructor", seed, a, gen),
                                                    control=None if a == "selection" else "random_parents")
    return share, acc

def ep(seed, ranking, flat, scale, nor_premium):
    out = {}
    for cell in ("hill", "noreward"):
        sh, ac = run(seed, land(cell, flat, scale, nor_premium), ranking)
        out[cell] = (st.mean(sh["selection"][g] - sh["random_parents"][g] for g in range(1, 8)),
                     st.mean(ac["selection"][g] - ac["random_parents"][g] for g in range(1, 8)), sh["selection"][-1])
    return out

def grp(xs, k): return [xs[i * k:(i + 1) * k] for i in range(len(xs) // k)]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
res = {}
for ranking in ("current_generation", "fitness_only"):
    for nor_premium in (False, True):
        null = [ep(130000 + i, ranking, True, 1.0, nor_premium) for i in range(N)]
        for scale in (1.0, 1 / 3):
            real = [ep(130000 + i, ranking, False, scale, nor_premium) for i in range(N)]
            line = f"{ranking:18s} no-reward {'+.023' if nor_premium else 'neutral'} hill x{scale:.2f}:"
            for j, lab in ((0, "adoption D"), (1, "accuracy C")):
                nd = [r["hill"][j] - r["noreward"][j] for r in null]; rd = [r["hill"][j] - r["noreward"][j] for r in real]
                line += f" {lab} {st.mean(rd):+.3f} (null {st.mean(nd):+.3f}) ->"
                for k in (2, 4):
                    q = sorted(st.mean(g) for g in grp(nd, k))[int(.95 * (N // k))]
                    pw = st.mean(1.0 if (st.mean(g) >= q and all(x > 0 for x in g)) else 0.0 for g in grp(rd, k))
                    line += f" {k}s pw {pw:.2f} q95 {q:.3f}"
                    res[f"{ranking}|{nor_premium}|{scale:.2f}|{lab}|{k}"] = {"power": pw, "q95": q}
                line += " |"
            line += f" final board share sel: hill {st.mean(r['hill'][2] for r in real):.2f} no-reward {st.mean(r['noreward'][2] for r in real):.2f}"
            print(line, flush=True)
json.dump(res, open(root / "runs/probes/a11_power.json", "w"), indent=1)
