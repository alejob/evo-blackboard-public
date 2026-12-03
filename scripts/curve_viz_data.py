"""Build the slim per-model JSON the curve page embeds: per-task points, kernel-smoothed
accuracy curves per arm on a 0..1 grid of blind (solo) accuracy, and task-bootstrap bands
for each board arm's gap over pure sampling."""
from __future__ import annotations
import argparse, glob, json, math, random, collections
ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+"); ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--clean", action="store_true", help="drop group trials that had any failed call after retry")
ap.add_argument("--bw", type=float, default=0.07); ap.add_argument("--boot", type=int, default=300)
a = ap.parse_args()
rows = []
for g in a.dirs:
    for d in sorted(glob.glob(g)):
        try: rows += [json.loads(l) for l in open(f"{d}/rows.jsonl") if l.strip()]
        except (FileNotFoundError, NotADirectoryError): pass
if a.clean: rows = [r for r in rows if not r.get("failed_calls")]
arms = ["pure_sampling_10", "5+5_grid", "5+5_prc", "8+2_everyone_prc"]
per = collections.defaultdict(lambda: collections.defaultdict(list)); kp = collections.defaultdict(list)
for r in rows:
    per[r["problem_id"]][r["arm"]].append(r["correct"])
    if r["arm"] == "pure_sampling_10": kp[r["problem_id"]].append(r["k_pool"])
pts = [{"x": sum(kp[t]) / (10 * len(kp[t])), "n": len(per[t]["pure_sampling_10"]),
        **{k: sum(per[t][arm]) / len(per[t][arm]) for k, arm in zip("vgre", arms)}} for t in per if kp[t] and all(arm in per[t] for arm in arms)]
xs = [i / 100 for i in range(101)]
def smooth(sample, key):
    out = []
    for x in xs:
        w = [p["n"] * math.exp(-0.5 * ((p["x"] - x) / a.bw) ** 2) for p in sample]; s = sum(w)
        out.append(round(sum(wi * p[key] for wi, p in zip(w, sample)) / s, 4) if s > 1e-9 else None)
    return out
curves = {k: smooth(pts, k) for k in "vgre"}
rng = random.Random(3); boot = {k: [[] for _ in xs] for k in "gre"}
for _ in range(a.boot):
    s = rng.choices(pts, k=len(pts)); base = smooth(s, "v")
    for k in "gre":
        sm = smooth(s, k)
        for i in range(101): boot[k][i].append(sm[i] - base[i])
bands = {k: [[round(sorted(b)[int(0.025 * a.boot)], 4), round(sorted(b)[int(0.975 * a.boot) - 1], 4)] for b in boot[k]] for k in "gre"}
out = {"label": a.label, "n_tasks": len(pts), "n_pools": sum(p["n"] for p in pts), "x": xs, "curves": curves, "bands": bands,
       "points": [{**{kk: round(vv, 3) for kk, vv in p.items() if kk != "n"}, "n": p["n"]} for p in pts]}
json.dump(out, open(a.out, "w"), separators=(",", ":")); print(a.label, len(pts), "tasks", out["n_pools"], "pools")
