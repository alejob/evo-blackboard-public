"""EXPLORATORY (2026-09-29), chosen AFTER the post hoc run-level test (evidence_vs_adoption.py) came out null.
Generation-level check of the mechanism: selection ranks genotypes by accuracy on the current generation's pools
(--ranking current_generation), so ask whether boards beating voters WITHIN THE SELECTION ARM at generation t predicts
the change in the selection arm's board share from t to t+1. Units: every transition in the 20 NO-REWARD runs where the
selection arm holds both types at t. Spearman across transitions; permutation p with the change shuffled within runs
(10,000, seed 20260929). Also: how often the board share rises after boards led, and after voters led."""
import json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evidence_vs_adoption import SIZES, SEEDS, share, spearman
root = pathlib.Path(__file__).resolve().parents[2]
T = []
for size, rootdir in SIZES.items():
    for s in SEEDS[size]:
        g = [json.loads(l) for l in open(root / rootdir / f"noreward_seed{s}" / "generations.jsonl")]
        for t in range(len(g) - 1):
            rs = g[t]["arms"]["selection"]["rules"]
            b = [x["gen_accuracy"] for x in rs if x["genome"]["proposers"] != "10"]; v = [x["gen_accuracy"] for x in rs if x["genome"]["proposers"] == "10"]
            if b and v:
                T.append({"run": f"{size}/{s}", "size": size, "t": t, "edge": st.mean(b) - st.mean(v), "d": share(g[t + 1], "selection") - share(g[t], "selection")})
x, y = [r["edge"] for r in T], [r["d"] for r in T]
obs = spearman(x, y); rng = random.Random(20260929); hits = 0
runs = sorted({r["run"] for r in T})
for _ in range(10000):
    yp = list(y)
    for ru in runs:
        pos = [i for i, r in enumerate(T) if r["run"] == ru]; vals = [y[i] for i in pos]; rng.shuffle(vals)
        for i, v in zip(pos, vals): yp[i] = v
    if abs(spearman(x, yp)) >= abs(obs) - 1e-12: hits += 1
lead_b = [r["d"] for r in T if r["edge"] > 0]; lead_v = [r["d"] for r in T if r["edge"] < 0]; tie = [r["d"] for r in T if r["edge"] == 0]
res = {"note": __doc__.split("\n")[0], "transitions": len(T), "rho": round(obs, 3), "p_within_run_perm": round((hits + 1) / 10001, 4),
       "boards_led": {"n": len(lead_b), "mean_change": round(st.mean(lead_b), 3), "share_rose": round(sum(d > 0 for d in lead_b) / len(lead_b), 2)},
       "voters_led": {"n": len(lead_v), "mean_change": round(st.mean(lead_v), 3), "share_rose": round(sum(d > 0 for d in lead_v) / len(lead_v), 2)},
       "tied": {"n": len(tie), "mean_change": round(st.mean(tie), 3) if tie else None}}
for size in SIZES:
    u = [r for r in T if r["size"] == size]
    res[f"size_{size}"] = {"n": len(u), "rho": round(spearman([r["edge"] for r in u], [r["d"] for r in u]), 3),
                           "mean_change_after_boards_led": round(st.mean([r["d"] for r in u if r["edge"] > 0]), 3) if any(r["edge"] > 0 for r in u) else None,
                           "mean_change_after_voters_led": round(st.mean([r["d"] for r in u if r["edge"] < 0]), 3) if any(r["edge"] < 0 for r in u) else None}
(root / "runs/a15/exploratory_evidence_by_generation.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
