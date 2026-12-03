"""A6 registered endpoints (docs/exploratory_a6_reward_directed_evolution_2026-09-23.md, section 4).

  P1  per seed s: G(cell, s) = mean over generations 1..G-1 of (selection - control mean accuracy);
      C(s) = G(HILL, s) - G(NO-REWARD, s).  Success: C(s) > 0 for every seed and mean C >= +0.04.
  P2  on HILL, generations 5..7 (the last three): selection minus control for
        share_deliberating (proposers != 10 over the whole population),
        read_all_among_deliberating, five_proposers_among_deliberating;
      reported per seed and as HILL minus NO-REWARD (difference in differences).
  P3  on NO-REWARD the same three quantities, reported against the control arm's own range.
  Also reported, no thresholds: reasons-and-confidence share among deliberating genotypes,
  per-generation gap series, in-run pure-voting accuracy from pools.jsonl, pairing checks
  (generation-0 populations and the control-arm genome sequence identical across cells for a seed).

Usage: python scripts/a6/analyze_a6.py --runs-root runs/a6 --seeds 91001 91002 [--cells hill noreward]
"""
from __future__ import annotations
import argparse, json, pathlib, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote

def load_gens(d: pathlib.Path):
    return [json.loads(l) for l in (d / "generations.jsonl").read_text().splitlines() if l.strip()]

def voting_by_gen(d: pathlib.Path, truth):
    out = {}
    p = d / "pools.jsonl"
    if not p.exists():
        return out
    for l in p.read_text().splitlines():
        if not l.strip(): continue
        r = json.loads(l)
        ok = plurality_vote([c["grid"] for c in r["proposals"]])[0] == truth[r["problem_id"]]
        out.setdefault(r["generation"], []).append(ok)
    return {g: st.mean(v) for g, v in out.items()}

def freqs(rules):
    genomes = [r["genome"] for r in rules]
    delib = [g for g in genomes if g["proposers"] != "10"]
    f = lambda xs, pred: (sum(1 for g in xs if pred(g)) / len(xs)) if xs else None
    return {"share_deliberating": f(genomes, lambda g: g["proposers"] != "10"),
            "read_all_among_deliberating": f(delib, lambda g: g["read_scope"] == "all"),
            "five_proposers_among_deliberating": f(delib, lambda g: g["proposers"] == "5"),
            "prc_among_deliberating": f(delib, lambda g: g["post_content"] == "proposal_rationale_confidence"),
            "n_deliberating": len(delib)}

def run_report(d: pathlib.Path, truth):
    gens = load_gens(d)
    G = len(gens)
    gaps = [g["gap_selection_minus_control"] for g in gens]
    window = list(range(1, G))                       # generations 1..G-1
    last3 = list(range(max(0, G - 3), G))
    vote = voting_by_gen(d, truth)
    comp = {}
    for arm in ("selection", "random_parents"):
        per_gen = [freqs(g["arms"][arm]["rules"]) for g in gens]
        comp[arm] = {k: [pg[k] for pg in per_gen] for k in per_gen[0]}
    def mean_over(arm, key, idx):
        v = [comp[arm][key][i] for i in idx if comp[arm][key][i] is not None]
        return st.mean(v) if v else None
    structure = {}
    for key in ("share_deliberating", "read_all_among_deliberating", "five_proposers_among_deliberating", "prc_among_deliberating"):
        s, c = mean_over("selection", key, last3), mean_over("random_parents", key, last3)
        ctl_all = [x for x in comp["random_parents"][key] if x is not None]
        structure[key] = {"selection_last3": s, "control_last3": c, "sel_minus_ctl": (None if s is None or c is None else round(s - c, 4)),
                          "control_range_all_gens": [min(ctl_all), max(ctl_all)] if ctl_all else None}
    return {"run": str(d), "generations": G, "reconciliation_all_ok": all(g["reconciliation"]["ok"] for g in gens),
            "failed_calls": sum(g["reconciliation"]["failed_calls"] for g in gens),
            "gap_by_generation": [round(x, 4) for x in gaps], "gen0_gap_noise_floor": gaps[0],
            "G_mean_gap_gens_1_to_end": round(st.mean(gaps[i] for i in window), 4) if window else None,
            "selection_by_generation": [g["arms"]["selection"]["mean_accuracy"] for g in gens],
            "control_by_generation": [g["arms"]["random_parents"]["mean_accuracy"] for g in gens],
            "voting_on_pools_by_generation": [round(vote.get(g["generation"], float("nan")), 4) for g in gens],
            "structure_last3": structure,
            "gen0_genomes": [r["genome"] for r in gens[0]["arms"]["selection"]["rules"]],
            "control_sequence": [g["arms"]["random_parents"]["next_genomes"] for g in gens]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs/a6"); ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--cells", nargs=2, default=["hill", "noreward"]); ap.add_argument("--threshold", type=float, default=0.04)
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]
    truth = {t.problem_id: t.test_output for t in load_arc_tasks("evaluation")}
    hill, nor = a.cells
    reps, C = {}, {}
    pairing = {}
    for s in a.seeds:
        for cell in (hill, nor):
            d = root / a.runs_root / f"{cell}_seed{s}"
            if not (d / "generations.jsonl").exists():
                print(f"missing {d}", file=sys.stderr); continue
            reps[(cell, s)] = run_report(d, truth)
        if (hill, s) in reps and (nor, s) in reps:
            h, n = reps[(hill, s)], reps[(nor, s)]
            C[s] = round(h["G_mean_gap_gens_1_to_end"] - n["G_mean_gap_gens_1_to_end"], 4)
            k = min(len(h["control_sequence"]), len(n["control_sequence"]))
            pairing[s] = {"gen0_identical": h["gen0_genomes"] == n["gen0_genomes"],
                          "control_sequence_identical": h["control_sequence"][:k] == n["control_sequence"][:k], "generations_compared": k}
    out = {"P1": {"C_by_seed": C, "mean_C": round(st.mean(C.values()), 4) if C else None,
                  "all_seeds_positive": all(v > 0 for v in C.values()) if C else None,
                  "threshold": a.threshold,
                  "MET": (bool(C) and all(v > 0 for v in C.values()) and st.mean(C.values()) >= a.threshold)},
           "P2_P3_structure": {}, "pairing_checks": pairing, "runs": {}}
    for key in ("share_deliberating", "read_all_among_deliberating", "five_proposers_among_deliberating", "prc_among_deliberating"):
        row = {}
        for s in a.seeds:
            h, n = reps.get((hill, s)), reps.get((nor, s))
            if h and n:
                dh, dn = h["structure_last3"][key]["sel_minus_ctl"], n["structure_last3"][key]["sel_minus_ctl"]
                row[s] = {"HILL_sel_minus_ctl": dh, "NOREWARD_sel_minus_ctl": dn,
                          "diff_in_diff": (None if dh is None or dn is None else round(dh - dn, 4)),
                          "NOREWARD_control_range": n["structure_last3"][key]["control_range_all_gens"]}
        out["P2_P3_structure"][key] = row
    for (cell, s), r in reps.items():
        out["runs"][f"{cell}_seed{s}"] = {k: v for k, v in r.items() if k not in ("gen0_genomes", "control_sequence")}
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
