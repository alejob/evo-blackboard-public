"""POST HOC test (2026-09-29, specified before computing; not registered before any run). Question: does the evidence
a population sees for boards predict how far boards spread on the NO-REWARD cell? Units: the 20 NO-REWARD runs with
the same design (voters start, --ranking current_generation): A11 at 10 agents (8 seeds), A13 at 25 (8), A15 at 50
(8 seeds; first run on wave 1's 4 seeds, 20 runs, then rerun on all 24 as announced).
  Outcome L: selection-arm share of board genotypes over generations 4 to 7 (the registered "late share").
  Primary predictor E_early: within-generation board-minus-voting accuracy on the same pools, averaged over
    generations 1 to 3 (before most takeovers), genotypes of both arms pooled.
  Secondary predictor E_all: the same over every generation (the measure analyze_a11.py reports).
Tests: Spearman rank correlation, two-sided permutation p (10,000 permutations, seed 20260929), pooled over the 20
runs; the same with permutations restricted within group size (controls for size); and within each size."""
import json, pathlib, random, statistics as st
root = pathlib.Path(__file__).resolve().parents[2]
SIZES = {10: "runs/a11", 25: "runs/a13", 50: "runs/a15"}
SEEDS = {10: range(105001, 105009), 25: range(105001, 105009), 50: range(105001, 105009)}


def share(rec, arm):
    rs = rec["arms"][arm]["rules"]; return sum(r["genome"]["proposers"] != "10" for r in rs) / len(rs)


def edge(rec):
    rules = rec["arms"]["selection"]["rules"] + rec["arms"]["random_parents"]["rules"]
    b = [x["gen_accuracy"] for x in rules if x["genome"]["proposers"] != "10"]
    v = [x["gen_accuracy"] for x in rules if x["genome"]["proposers"] == "10"]
    return (st.mean(b) - st.mean(v)) if b and v else None


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y); mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def perm_p(x, y, strata=None, n=10000, seed=20260929):
    obs = spearman(x, y); rng = random.Random(seed); hits = 0
    idx = list(range(len(x)))
    for _ in range(n):
        xp = list(x)
        if strata is None:
            rng.shuffle(xp)
        else:
            for s in set(strata):
                pos = [i for i in idx if strata[i] == s]; vals = [x[i] for i in pos]; rng.shuffle(vals)
                for i, v in zip(pos, vals): xp[i] = v
        if abs(spearman(xp, y)) >= abs(obs) - 1e-12: hits += 1
    return round(obs, 3), round((hits + 1) / (n + 1), 4)


def main():
    runs = []
    for size, rootdir in SIZES.items():
        for s in SEEDS[size]:
            g = [json.loads(l) for l in open(root / rootdir / f"noreward_seed{s}" / "generations.jsonl")]
            early = [e for e in (edge(r) for r in g if 1 <= r["generation"] <= 3) if e is not None]
            alls = [e for e in (edge(r) for r in g) if e is not None]
            runs.append({"size": size, "seed": s, "E_early": round(st.mean(early), 4) if early else None, "early_gens_with_both": len(early),
                         "E_all": round(st.mean(alls), 4) if alls else None,
                         "L": round(st.mean(share(r, "selection") for r in g if 4 <= r["generation"] <= 7), 3)})
    out = {"note": __doc__.split("\n")[0], "runs": runs, "tests": {}}
    for pred in ("E_early", "E_all"):
        u = [r for r in runs if r[pred] is not None]
        x, y, sz = [r[pred] for r in u], [r["L"] for r in u], [r["size"] for r in u]
        rho, p = perm_p(x, y); rho_s, p_s = perm_p(x, y, strata=sz)
        within = {}
        for size in SIZES:
            w = [r for r in u if r["size"] == size]
            if len(w) >= 3: within[size] = dict(zip(("rho", "p"), perm_p([r[pred] for r in w], [r["L"] for r in w])), n=len(w))
        out["tests"][pred] = {"n": len(u), "pooled": {"rho": rho, "p": p}, "size_stratified": {"rho": rho_s, "p": p_s}, "within_size": within}
    (root / "runs/a15/posthoc_evidence_vs_adoption.json").write_text(json.dumps(out, indent=1))
    print("size seed    E_early (gens w/ both)  E_all    late board share L")
    for r in sorted(runs, key=lambda r: (r["size"], r["seed"])):
        ee = "  -  " if r["E_early"] is None else f"{r['E_early']:+.3f}"
        print(f"{r['size']:>4} {r['seed']}   {ee} ({r['early_gens_with_both']})           {r['E_all']:+.3f}   {r['L']:.3f}")
    print(json.dumps(out["tests"], indent=1))


if __name__ == "__main__":
    main()
