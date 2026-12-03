"""A15 offline power check (no API calls), written 2026-09-28 before any A15 call. The A13 surrogate (A11's
design: voters start, --ranking current_generation, HILL-12 vs NO-REWARD-12, eight seeds) with the landscape taken
from the 50-agent measurements on these cells (A14 first and second looks, 13 pools per task): per-task voting
accuracy at 50, shrunk halfway to the cell mean, and HILL premiums scaled by the cell-level ratio of the 50-agent
premium to the 10-agent shrunk premium. NO-REWARD is neutral (measured -0.008 on the second look, +0.006 combined).
Power is computed for the registered A15 rules (mean D >= 0.16 and D > 0 in >= 5 of 8; mean C >= 0.035 and C > 0 in
>= 5 of 8). S1 proxy: the same seeds run on the 25-agent landscape (A13's) and the 50-agent landscape; W = NO-REWARD
selection board share over generations 4 to 7 at 50 minus at 25; share of 8-seed sets with W < 0 in >= 7 of 8.
The surrogate under-predicted adoption on NO-REWARD at 10 agents, so these numbers are a guide, not a forecast."""
import json, glob, statistics as st, pathlib, sys
root = pathlib.Path(__file__).resolve().parents[2]
src = (root / "scripts/a11/sim_a11.py").read_text(); g = {"__file__": str(root / "scripts/a11/sim_a11.py")}
exec(src[:src.index("def grp")], g)
T, cells, run = g["T"], g["cells"], g["run"]


def landscape(row_files):
    rows = [json.loads(l) for f in row_files for l in open(f)]
    v = {}
    for c, ids in cells.items():
        per = {t: [float(r["voting"]) for r in rows if r["problem_id"] == t] for t in ids}
        cm = st.mean(x for vv in per.values() for x in vv)
        for t, vv in per.items(): v[t] = 0.5 * st.mean(vv) + 0.5 * cm
    hill = set(cells["hill"])
    prem = st.mean(float(r["half_all_prc"]) - float(r["voting"]) for r in rows if r["problem_id"] in hill)
    ratio = prem / st.mean(T[t]["h_eb"] for t in cells["hill"])
    n = {c: sum(1 for r in rows if r["problem_id"] in set(ids)) for c, ids in cells.items()}
    def land(cell, flat, scale):
        if cell == "noreward": return {t: (v[t], 0.0) for t in cells[cell]}
        return {t: (v[t], 0.0 if flat else scale * ratio * T[t]["h_eb"] / 2.0) for t in cells[cell]}
    return land, prem, ratio, n


L25, p25, r25, n25 = landscape(glob.glob(str(root / "runs/a12/*25_arc1*/rows.jsonl")))
L50, p50, r50, n50 = landscape([str(root / f"runs/a14/{d}/rows.jsonl") for d in ("map50_confirm_arc1", "map50_confirm_arc1_mid", "second50_hill", "second50_noreward")])
print(f"HILL premium at 25 {p25:+.3f} (ratio {r25:.2f}, pools {n25}); at 50 {p50:+.3f} (ratio {r50:.2f}, pools {n50})")


def ep(seed, land, flat, scale):
    out = {}
    for cell in ("hill", "noreward"):
        sh, ac = run(seed, land(cell, flat, scale), "current_generation")
        out[cell] = (st.mean(sh["selection"][k] - sh["random_parents"][k] for k in range(1, 8)),
                     st.mean(ac["selection"][k] - ac["random_parents"][k] for k in range(1, 8)),
                     st.mean(sh["selection"][k] for k in range(4, 8)))
    return out


def grp(xs, k): return [xs[i * k:(i + 1) * k] for i in range(len(xs) // k)]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
res = {"hill_premium_25": round(p25, 3), "hill_premium_50": round(p50, 3)}
null = [ep(190000 + i, L50, True, 1.0) for i in range(N)]
rules = {"adoption D": (0, 0.16), "accuracy C": (1, 0.035)}
for scale in (1.0, 0.5):
    real = [ep(190000 + i, L50, False, scale) for i in range(N)]
    for lab, (j, thr) in rules.items():
        nd = [r["hill"][j] - r["noreward"][j] for r in null]; rd = [r["hill"][j] - r["noreward"][j] for r in real]
        rule = lambda xs: st.mean(xs) >= thr and sum(x > 0 for x in xs) >= 5
        pw = st.mean(1.0 if rule(x) else 0.0 for x in grp(rd, 8)); fp = st.mean(1.0 if rule(x) else 0.0 for x in grp(nd, 8))
        q = sorted(st.mean(x) for x in grp(nd, 8))[int(.95 * (N // 8))]
        res[f"{lab}|hill x{scale}"] = {"power_registered_rule": pw, "false_positive": fp, "null_q95_8seed": round(q, 3), "mean_single_seed": round(st.mean(rd), 3)}
        print(f"50 agents, hill x{scale:.1f}, {lab}: registered rule power {pw:.2f}, false positive {fp:.3f}; 8-seed null q95 {q:.3f}; single-seed mean {st.mean(rd):+.3f}", flush=True)
    if scale == 1.0:
        real50 = real
        print(f"   late selection board share (gens 4-7): hill {st.mean(r['hill'][2] for r in real):.2f}, no-reward {st.mean(r['noreward'][2] for r in real):.2f}")
real25 = [ep(190000 + i, L25, False, 1.0) for i in range(N)]
W = [a["noreward"][2] - b["noreward"][2] for a, b in zip(real50, real25)]
sharper = st.mean(1.0 if sum(w < 0 for w in x) >= 7 else 0.0 for x in grp(W, 8))
weaker = st.mean(1.0 if sum(w > 0 for w in x) >= 7 else 0.0 for x in grp(W, 8))
res["S1_proxy"] = {"W_mean": round(st.mean(W), 3), "P_sharper_7of8": sharper, "P_weaker_7of8": weaker,
                   "late_noreward_share_25": round(st.mean(r["noreward"][2] for r in real25), 3), "late_noreward_share_50": round(st.mean(r["noreward"][2] for r in real50), 3)}
print(f"S1 proxy: surrogate W mean {st.mean(W):+.3f}; P(sharper, 7 of 8) {sharper:.2f}; P(weaker, 7 of 8) {weaker:.2f}")
json.dump(res, open(root / "runs/probes/a15_power.json", "w"), indent=1)
