"""A13 offline power check (no API calls): A11's design (voters start, --ranking current_generation, HILL-12 vs
NO-REWARD-12, eight seeds) at 25 agents per group. Same surrogate as scripts/a11/sim_a11.py, with the landscape taken
from the 25-agent curve (A12) on these cells: per-task voting accuracy at 25 (three pools, shrunk halfway to the cell
mean) and HILL premiums scaled by the cell-level ratio of the 25-agent to the 10-agent premium (+.53 against +.27).
NO-REWARD is neutral (measured −.03 at 25). Endpoints and rules as in the A11 extension (E2)."""
import json, glob, statistics as st, pathlib, sys
root = pathlib.Path(__file__).resolve().parents[2]
src = (root / "scripts/a11/sim_a11.py").read_text(); g = {"__file__": str(root / "scripts/a11/sim_a11.py")}
exec(src[:src.index("def grp")], g)
T, cells = g["T"], g["cells"]
rows = [json.loads(l) for f in glob.glob(str(root / "runs/a12/*25_arc1*/rows.jsonl")) for l in open(f)]
v25 = {}
for c, ids in cells.items():
    per = {t: [float(r["voting"]) for r in rows if r["problem_id"] == t] for t in ids}
    cm = st.mean(x for v in per.values() for x in v)
    for t, v in per.items(): v25[t] = 0.5 * st.mean(v) + 0.5 * cm
prem = lambda ids: st.mean(float(r["half_all_prc"]) - float(r["voting"]) for r in rows if r["problem_id"] in ids)
ratio25 = prem(set(cells["hill"])) / st.mean(T[t]["h_eb"] for t in cells["hill"])
print(f"HILL premium at 25 {prem(set(cells['hill'])):+.3f}, at 10 (shrunk) {st.mean(T[t]['h_eb'] for t in cells['hill']):+.3f}, ratio {ratio25:.2f}")
def land(cell, flat, scale, nor_premium):
    if cell == "noreward": return {t: (v25[t], 0.0) for t in cells[cell]}
    return {t: (v25[t], 0.0 if flat else scale * ratio25 * T[t]["h_eb"] / 2.0) for t in cells[cell]}
g["land"] = land
def grp(xs, k): return [xs[i * k:(i + 1) * k] for i in range(len(xs) // k)]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 800
null = [g["ep"](170000 + i, "current_generation", True, 1.0, False) for i in range(N)]
res = {}
for scale in (1.0, 0.5):
    real = [g["ep"](180000 + i, "current_generation", False, scale, False) for i in range(N)]
    for j, lab in ((0, "adoption D"), (1, "accuracy C")):
        nd = [r["hill"][j] - r["noreward"][j] for r in null]; rd = [r["hill"][j] - r["noreward"][j] for r in real]
        q = sorted(st.mean(x) for x in grp(nd, 8))[int(.95 * (N // 8))]
        rule = lambda xs, q=q: st.mean(xs) >= q and sum(x > 0 for x in xs) >= 5
        pw = st.mean(1.0 if rule(x) else 0.0 for x in grp(rd, 8)); fp = st.mean(1.0 if rule(x) else 0.0 for x in grp(nd, 8))
        res[f"{lab}|{scale}"] = {"q95_8seed": round(q, 3), "power": pw, "false_positive": fp}
        print(f"25 agents, hill x{scale:.1f}, {lab}: 8-seed null q95 {q:.3f}; mean >= q95 & >= 5 of 8 positive: power {pw:.2f}, false positive {fp:.3f}; single-seed mean {st.mean(rd):+.3f}")
    print(f"   final selection board share: hill {st.mean(r['hill'][2] for r in real):.2f}, no-reward {st.mean(r['noreward'][2] for r in real):.2f}")
json.dump(res, open(root / "runs/probes/a13_power.json", "w"), indent=1)
