"""A12, exploratory and added after the results (2026-09-26): does wrong-answer clustering predict which tasks gain more
from moving 10 -> 25 agents? Per task: top-wrong share (most common wrong answer's share of all wrong answers, from the
25-agent proposals), difficulty (Luna 6 solo rate, A10 atlas), and the change in the best board's premium over voting
(reasons-and-confidence board, deliberators decide; 10-agent: A10 curve + confirmation pools; 25-agent: A12 pools).
Spearman and partial Spearman on difficulty, with a permutation p-value (2,000 shuffles of the premium change).
Writes docs/a12_data/clustering_vs_gain.json.
Option --confirm-only (added 2026-09-27, selection check; default unchanged): 10-agent premium from the independent A10
confirmation pools only, since the 3 curve pools also selected the middle-difficulty tasks. Writes
docs/a12_token_audit/clustering_vs_gain_confirm_only.json; its "all tasks" block then covers only the 64 candidates."""
import json, glob, os, random, statistics as st, sys, pathlib
from collections import defaultdict, Counter
root = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(root))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks

atlas = {t["problem_id"]: t["solo"] for v in json.loads((root / "docs/a10_data/a10_task_atlas.json").read_text()).values() for t in v["tasks"]}
def rows(paths):
    out = defaultdict(list)
    for p in paths:
        for l in open(p): r = json.loads(l); out[r["problem_id"]].append(r)
    return out
CONFIRM_ONLY = "--confirm-only" in sys.argv[1:]
r10 = rows(glob.glob(str(root / ("docs/a10_data/curve_rows/confirm_*_rows.jsonl" if CONFIRM_ONLY else "docs/a10_data/curve_rows/*_rows.jsonl")))); r25 = rows(glob.glob(str(root / "docs/a12_data/*25_*_rows.jsonl")))
T1 = {t.problem_id: t.test_output for t in load_arc_tasks("evaluation")}
T2 = {t.problem_id: t.test_output for t in load_arc_tasks("evaluation", data_root=root / "data/arc_agi_2")}
src = {}
for f in glob.glob(str(root / "docs/a10_data/curve_rows/curve_*_rows.jsonl")):
    for l in open(f): src[json.loads(l)["problem_id"]] = "arc2" if "arc2" in f else "arc1"
tw = defaultdict(list)
for run in [d for d in glob.glob(str(root / "runs/a12/*25_*")) if os.path.isdir(d)]:
    TT = T2 if "arc2" in run else T1; pools = defaultdict(list)
    for l in open(run + "/calls.jsonl"):
        c = json.loads(l)
        if c.get("phase") == "propose" and not c.get("is_retry_source"): pools[(c["problem_id"], c["rep"])].append(c.get("grid"))
    for (pid, r), g in pools.items():
        truth = json.dumps(TT[pid]); cnt = Counter(json.dumps(x) for x in g if x is not None); wrong = [v for k, v in cnt.items() if k != truth]
        if wrong: tw[pid].append(max(wrong) / sum(wrong))
prem = lambda rs, a, b: st.mean(float(r[a]) - float(r[b]) for r in rs if a in r and b in r)
data = [{"problem_id": pid, "source": src.get(pid), "solo": atlas[pid], "top_wrong_share": round(st.mean(tw[pid]), 4),
         "prem10": round(prem(r10[pid], "5+5_all_prc", "pure_sampling_10"), 4), "prem25": round(prem(r25[pid], "half_all_prc", "voting"), 4)}
        for pid in sorted(r25) if pid in r10 and pid in tw]
for d in data: d["gain"] = round(d["prem25"] - d["prem10"], 4)

def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); rk = [0.0] * len(x); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]: j += 1
        for k in range(i, j + 1): rk[o[k]] = (i + j) / 2
        i = j + 1
    return rk
def spear(a, b):
    ra, rb = rank(a), rank(b); ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb)); den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** .5
    return num / den if den else float("nan")
def partial(a, b, c):
    rab, rac, rbc = spear(a, b), spear(a, c), spear(b, c); return (rab - rac * rbc) / (((1 - rac ** 2) * (1 - rbc ** 2)) ** .5)
out = {"tasks": data, "tests": {}}
for lab, sel in (("all tasks", lambda d: True), ("hill region, solo .05 to .50", lambda d: .05 <= d["solo"] <= .5)):
    D = [d for d in data if sel(d)]; a = [d["top_wrong_share"] for d in D]; b = [d["gain"] for d in D]; c = [d["solo"] for d in D]
    obs = partial(a, b, c); rng = random.Random(7); hits = 0
    for _ in range(2000):
        sh = b[:]; rng.shuffle(sh); hits += abs(partial(a, sh, c)) >= abs(obs)
    out["tests"][lab] = {"tasks": len(D), "spearman": round(spear(a, b), 3), "partial_on_solo": round(obs, 3), "permutation_p": round(hits / 2000, 3),
                         "by_source": {s: {"tasks": len([d for d in D if d["source"] == s]),
                                           "partial_on_solo": round(partial([d["top_wrong_share"] for d in D if d["source"] == s], [d["gain"] for d in D if d["source"] == s], [d["solo"] for d in D if d["source"] == s]), 3)}
                                       for s in ("arc1", "arc2")}}
    print(lab, out["tests"][lab])
(root / ("docs/a12_token_audit/clustering_vs_gain_confirm_only.json" if CONFIRM_ONLY else "docs/a12_data/clustering_vs_gain.json")).write_text(json.dumps(out, indent=1))
