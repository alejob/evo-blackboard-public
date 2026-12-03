"""Exploratory A3 analysis, written before any live data exists.

  evolution --run DIR        per-generation accuracy of both arms on the SAME pools, the gap,
                             the generation-0 identical-population noise floor, the mean gap over
                             the last three generations, allele trajectories, and each final
                             selection-arm allele frequency placed in the neutral (random-parent)
                             distribution simulated from the same initial population
  confirm --dir DIR --a X --b Y   paired comparison on shared pools, task-clustered
"""
from __future__ import annotations

import argparse, json, pathlib, random, sys
from collections import defaultdict
from math import comb

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from evo_blackboard.experiments.group_structure import (
    GENE_ORDER, NEUTRAL_MARKER, STRUCTURE_GENES, ConstructorInput, allele_frequencies,
    construct_next_generation, initial_population)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def neutral_final_frequencies(seed: int, population: int, generations: int, runs: int = 4000):
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for k in range(runs):
        pop = initial_population(seed, population)
        for g in range(generations - 1):
            pop = construct_next_generation(ConstructorInput(pop, list(range(population))),
                                            seed=k * 1000 + g, control="random_parents")
        for gene, freqs in allele_frequencies(pop).items():
            for a, f in freqs.items():
                out[gene][a].append(f)
    return out


def evolution(run: str) -> dict:
    gens = [json.loads(l) for l in (ROOT / run / "generations.jsonl").read_text().splitlines() if l.strip()]
    man = json.loads((ROOT / run / "manifest.json").read_text())
    if not gens:
        return {"run": run, "note": "no completed generation"}
    gaps = [g["gap_selection_minus_control"] for g in gens]
    rep = {"run": run, "generations": len(gens),
           "reconciliation_all_ok": all(g["reconciliation"]["ok"] for g in gens),
           "failed_calls": sum(g["reconciliation"]["failed_calls"] for g in gens),
           "selection_accuracy": [g["arms"]["selection"]["mean_accuracy"] for g in gens],
           "control_accuracy": [g["arms"]["random_parents"]["mean_accuracy"] for g in gens],
           "gap_by_generation": gaps, "noise_floor_generation0_identical_populations": gaps[0],
           "last3_gap_mean": round(sum(gaps[-3:]) / len(gaps[-3:]), 4),
           "pilot_criterion": "last3_gap_mean >= +0.06", "criterion_met": sum(gaps[-3:]) / len(gaps[-3:]) >= 0.06}
    # paired-by-pool standard error of the last-three-generation gap
    ev = [json.loads(l) for l in (ROOT / run / "evals.jsonl").read_text().splitlines()]
    last = {g["generation"] for g in gens[-3:]}
    per_pool = defaultdict(lambda: {"selection": [], "random_parents": []})
    for e in ev:
        if e["generation"] in last:
            per_pool[(e["generation"], e["problem_id"], e["rep"])][e["arm"]].append(e["correct"])
    diffs = [sum(v["selection"]) / len(v["selection"]) - sum(v["random_parents"]) / len(v["random_parents"])
             for v in per_pool.values()]
    by_task = defaultdict(list)
    for (g, pid, r), v in per_pool.items():
        by_task[pid].append(sum(v["selection"]) / len(v["selection"]) - sum(v["random_parents"]) / len(v["random_parents"]))
    tasks = list(by_task); rng = random.Random(1); boots = []
    for _ in range(5000):
        pick = [rng.choice(tasks) for _ in tasks]
        vals = [d for t in pick for d in by_task[t]]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    rep["last3_gap_task_cluster_ci95"] = [round(boots[125], 4), round(boots[4874], 4)]
    rep["last3_gap_pools"] = len(diffs)
    rep["allele_trajectories"] = {arm: [g["arms"][arm]["allele_frequencies"] for g in gens]
                                  for arm in ("selection", "random_parents")}
    null = neutral_final_frequencies(man["replicate_seed"], man["population"], len(gens))
    final = gens[-1]["arms"]["selection"]["allele_frequencies"]
    rep["final_selection_alleles_vs_neutral"] = {
        gene: {a: {"final_freq": round(f, 3),
                   "neutral_P(freq>=obs)": round(sum(1 for x in null[gene][a] if x >= f) / len(null[gene][a]), 4),
                   "role": "NEUTRAL MARKER" if gene == NEUTRAL_MARKER else "structure"}
               for a, f in freqs.items() if f > 0} for gene, freqs in final.items()}
    top = sorted(gens[-1]["arms"]["selection"]["rules"], key=lambda r: r["rank"])[:4]
    rep["final_selection_elites"] = [{k: t[k] for k in ("genotype", "pooled_accuracy", "pooled_n")} for t in top]
    return rep


def sign_p(pos: int, neg: int) -> float:
    n = pos + neg
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(pos, neg) + 1)) / 2 ** n)


def confirm(directory: str, a: str, b: str) -> dict:
    rows = [json.loads(l) for l in (ROOT / directory / "rows.jsonl").read_text().splitlines()]
    cell = defaultdict(dict)
    for r in rows:
        cell[(r["problem_id"], r["rep"])][r["arm"]] = r["correct"]
    by_task = defaultdict(list)
    for (pid, rep), v in cell.items():
        by_task[pid].append(int(v[a]) - int(v[b]))
    tasks = list(by_task); per_task = [sum(v) / len(v) for v in by_task.values()]
    rng = random.Random(1); boots = []
    for _ in range(10000):
        pick = [rng.choice(tasks) for _ in tasks]
        vals = [d for t in pick for d in by_task[t]]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    allv = [d for v in by_task.values() for d in v]
    pos, neg = sum(1 for d in per_task if d > 0), sum(1 for d in per_task if d < 0)
    return {"a": a, "b": b, "pools": len(allv), "mean_paired_difference": round(sum(allv) / len(allv), 4),
            "task_cluster_ci95": [round(boots[250], 4), round(boots[9749], 4)],
            "tasks_better/worse/tied": [pos, neg, len(per_task) - pos - neg], "sign_test_p": round(sign_p(pos, neg), 4),
            "discordant_pools_a_only/b_only": [sum(1 for d in allv if d > 0), sum(1 for d in allv if d < 0)]}


def main() -> None:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evolution"); e.add_argument("--run", required=True)
    c = sub.add_parser("confirm"); c.add_argument("--dir", required=True); c.add_argument("--a", required=True); c.add_argument("--b", required=True)
    args = ap.parse_args()
    print(json.dumps(evolution(args.run) if args.cmd == "evolution" else confirm(args.dir, args.a, args.b), indent=1))


if __name__ == "__main__":
    main()
