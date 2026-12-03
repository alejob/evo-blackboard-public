"""Assemble a per-task cooperation-demand curve from structure_probe runs.
x = blind worker accuracy measured in-run (k_pool over all pools of the task);
y = arm accuracy minus pure_sampling_10, per task; binned means with task-cluster bootstrap CIs."""
from __future__ import annotations
import argparse, collections, glob, json, random, statistics
ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+", help="run dirs or globs containing rows.jsonl")
ap.add_argument("--bins", default="0,0.1,0.25,0.5,0.75,0.9,1.01")
ap.add_argument("--out", default=None)
ap.add_argument("--clean", action="store_true", help="drop group trials that had any failed call after retry")
a = ap.parse_args()
rows = []
for g in a.dirs:
    for d in sorted(glob.glob(g)):
        try:
            rows += [json.loads(l) for l in open(f"{d}/rows.jsonl") if l.strip()]
        except (FileNotFoundError, NotADirectoryError):
            pass
if a.clean: rows = [r for r in rows if not r.get("failed_calls")]
arms = sorted({r["arm"] for r in rows}); base = "pure_sampling_10"
per = collections.defaultdict(lambda: collections.defaultdict(list)); kp = collections.defaultdict(list)
for r in rows:
    per[r["problem_id"]][r["arm"]].append(r["correct"])
    if r["arm"] == base: kp[r["problem_id"]].append(r["k_pool"])
tasks = {}
for t in per:
    if any(arm not in per[t] for arm in arms) or not kp[t]: continue
    blind = sum(kp[t]) / (10 * len(kp[t]))
    acc = {arm: sum(v) / len(v) for arm, v in per[t].items()}
    tasks[t] = {"blind": blind, "pools": len(per[t][base]), "acc": acc,
                "gap": {arm: acc[arm] - acc[base] for arm in arms if arm != base}}
edges = [float(x) for x in a.bins.split(",")]
def bin_of(x):
    for i in range(len(edges) - 1):
        if edges[i] <= x < edges[i + 1]: return f"[{edges[i]:.2f},{edges[i+1]:.2f})"
    return "other"
rng = random.Random(7)
out = {"n_tasks": len(tasks), "n_pools": sum(v["pools"] for v in tasks.values()), "arms": arms, "bins": {}}
groups = collections.defaultdict(list)
for t, v in tasks.items(): groups[bin_of(v["blind"])].append(t)
print(f"{'blind-acc bin':16s} {'tasks':>5s} {'sampling':>9s} " + " ".join(f"{arm:>18s}" for arm in arms if arm != base))
for b in sorted(groups):
    ts = groups[b]
    row = {"tasks": len(ts), "sampling": statistics.mean(tasks[t]["acc"][base] for t in ts)}
    line = f"{b:16s} {len(ts):5d} {row['sampling']:9.3f} "
    for arm in arms:
        if arm == base: continue
        gaps = [tasks[t]["gap"][arm] for t in ts]; m = statistics.mean(gaps)
        bs = sorted(statistics.mean(tasks[t]["gap"][arm] for t in rng.choices(ts, k=len(ts))) for _ in range(2000))
        row[arm] = {"gap": m, "ci": [bs[50], bs[1949]]}
        line += f" {m:+.3f} [{bs[50]:+.2f},{bs[1949]:+.2f}]"
    out["bins"][b] = row; print(line)
out["tasks"] = tasks
if a.out: json.dump(out, open(a.out, "w"), indent=1); print("wrote", a.out)
