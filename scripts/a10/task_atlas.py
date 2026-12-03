"""A10 task atlas for Luna 6: per-task voting accuracy and board premium from the reward curve (3 pools) plus the cell
confirmation (10 pools). Premium = paired per-pool difference (board arm minus voting on the same shared pool).
Board arms: 5+5 grid (deliberators decide), 5+5 reasons+confidence (deliberators decide and everyone votes).
Empirical-Bayes shrinkage per source toward the source mean (method of moments), as in the A6 atlas.
ARC-AGI-1 (hard + mid sets) and ARC-AGI-2 are shrunk and reported separately."""
import json, pathlib, statistics as st
from collections import defaultdict

root = pathlib.Path(__file__).resolve().parents[2]
SETS = {"arc1": ["a10_curve_arc1_luna6", "a10_confirm_arc1_luna6", "a10_curve_arc1_mid_luna6", "a10_confirm_arc1_mid_luna6"],
        "arc2": ["a10_curve_arc2_luna6", "a10_confirm_arc2_luna6"]}
ARMS = {"grid_D": "5+5_all", "prc_D": "5+5_all_prc", "prc_E": "5+5_all_prc|everyone"}


def load(run):
    p = root / "runs/probes" / run / "rows.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def shrink(rows):
    """rows: list of dicts with h and se2; returns mu, tau2 and writes h_eb."""
    hs = [r["h"] for r in rows]; mu = st.mean(hs)
    tau2 = max(0.0, st.pvariance(hs) - st.mean(r["se2"] for r in rows))
    for r in rows:
        w = tau2 / (tau2 + r["se2"]) if tau2 + r["se2"] > 0 else 0.0
        r["h_eb"] = round(mu + w * (r["h"] - mu), 4); r["w"] = round(w, 3)
    return mu, tau2


out = {}
for src, runs in SETS.items():
    by = defaultdict(list)
    for run in runs:
        for r in load(run):
            by[r["problem_id"]].append(r)
    tasks = []
    for t, rs in by.items():
        n = len(rs)
        rec = {"problem_id": t, "pools": n, "solo": round(sum(r["k10"] for r in rs) / (10 * n), 3),
               "voting": round(sum(r["pure_sampling_10"] for r in rs) / n, 3)}
        for name, key in ARMS.items():
            xs = [r for r in rs if key in r]
            if xs:
                d = [float(r[key]) - float(r["pure_sampling_10"]) for r in xs]
                rec[name] = round(sum(r[key] for r in xs) / len(xs), 3)
                rec[name + "_prem"] = round(st.mean(d), 3); rec[name + "_n"] = len(xs)
                rec[name + "_se2"] = (st.pvariance(d) / len(d)) if len(d) > 1 else 0.25
        tasks.append(rec)
    # the hill height used for cells: premium of the 5+5 reasons+confidence board, deliberators decide
    hrows = [{"h": t["prc_D_prem"], "se2": max(t["prc_D_se2"], 1 / (4 * t["prc_D_n"])), "t": t} for t in tasks if "prc_D_prem" in t and t["prc_D_n"] >= 5]
    mu, tau2 = shrink(hrows)
    for r in hrows:
        r["t"]["h_eb"] = r["h_eb"]; r["t"]["shrink_w"] = r["w"]
    out[src] = {"mu": round(mu, 4), "tau": round(tau2 ** .5, 4), "tasks": sorted(tasks, key=lambda x: -x.get("h_eb", -9))}

(root / "runs/probes/a10_task_atlas.json").write_text(json.dumps(out, indent=1))
for src, d in out.items():
    ts = [t for t in d["tasks"] if "h_eb" in t]
    print(f"== {src}: {len(ts)} tasks with >=5 pools on the prc board | mean premium {d['mu']:+.3f}, between-task SD (tau) {d['tau']:.3f}")
    print("   problem_id     pools solo  vote  gridD prcD  prcE | prem(prcD) h_eb")
    for t in ts:
        print(f"   {t['problem_id']:<13} {t['pools']:>4} {t['solo']:.2f}  {t['voting']:.2f}  {t.get('grid_D', 0):.2f}  {t.get('prc_D', 0):.2f}  {t.get('prc_E', 0):.2f} | {t['prc_D_prem']:+.2f}      {t['h_eb']:+.3f}")
