"""A12 diagnostic: how strongly do Luna 6's wrong answers cluster? From the 25-agent reward-curve proposals (25 blind
proposals per pool), per benchmark: among pools with at least one correct proposal, the share in which a single wrong
answer ties or beats the correct one ("voting trapped"), and the most common wrong answer's share of all wrong answers.
Task-clustered bootstrap 95% intervals. Also computed from the 10-agent curve proposals for comparison, and within
difficulty bands (each task's Luna 6 solo rate from the A10 atlas), because the "trapped" share also depends on how rare
the correct answer is: comparing benchmarks without holding difficulty fixed mixes clustering with difficulty.
Writes docs/a12_data/error_clustering.json."""
import json, pathlib, random, sys, statistics as st
from collections import Counter, defaultdict
root = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(root))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks

TRUTH = {"arc1": {t.problem_id: t.test_output for t in load_arc_tasks("evaluation")},
         "arc2": {t.problem_id: t.test_output for t in load_arc_tasks("evaluation", data_root=root / "data/arc_agi_2")}}
SOURCES = {25: {"arc1": ["runs/a12/curve25_arc1", "runs/a12/curve25_arc1_mid", "runs/a12/rest25_arc1", "runs/a12/rest25_arc1_mid"],
                "arc2": ["runs/a12/curve25_arc2", "runs/a12/rest25_arc2"]},
           10: {"arc1": ["runs/probes/a10_curve_arc1_luna6", "runs/probes/a10_curve_arc1_mid_luna6"],
                "arc2": ["runs/probes/a10_curve_arc2_luna6"]}}


def pools(runs):
    out = defaultdict(list)
    for run in runs:
        for line in open(root / run / "calls.jsonl"):
            c = json.loads(line)
            if c.get("phase") == "propose" and not c.get("is_retry_source"):
                out[(c["problem_id"], c["rep"])].append(c.get("grid"))
    return out


def boot(by_task, B=4000, seed=990021):
    ts = sorted(by_task); rng = random.Random(seed)
    stat = lambda sel: sum(sum(by_task[t]) for t in sel) / max(1, sum(len(by_task[t]) for t in sel))
    d = sorted(stat([rng.choice(ts) for _ in ts]) for _ in range(B))
    return [round(stat(ts), 3), round(d[int(.025 * B)], 3), round(d[int(.975 * B) - 1], 3)]


ATLAS = {t["problem_id"]: t["solo"] for v in json.loads((root / "docs/a10_data/a10_task_atlas.json").read_text()).values() for t in v["tasks"]}
BANDS = [("0.00-0.10", 0.0, 0.1), ("0.10-0.30", 0.1, 0.3), ("0.30-0.50", 0.3, 0.5), ("0.50-1.00", 0.5, 1.01)]
res = {}
for n, srcs in SOURCES.items():
    for src, runs in srcs.items():
        trapped, topshare = defaultdict(list), defaultdict(list)
        for (pid, r), grids in pools(runs).items():
            truth = json.dumps(TRUTH[src][pid]); cnt = Counter(json.dumps(g) for g in grids if g is not None)
            right = cnt.get(truth, 0); wrong = [v for k, v in cnt.items() if k != truth]
            if right > 0:
                trapped[pid].append(1.0 if (wrong and max(wrong) >= right) else 0.0)
            if wrong:
                topshare[pid].append(max(wrong) / sum(wrong))
        res[f"{src}_{n}"] = {"agents": n, "pools_with_correct": sum(len(v) for v in trapped.values()), "tasks": len(trapped),
                             "voting_trapped": boot(trapped), "top_wrong_share": boot(topshare), "by_band": {}}
        for lab, lo, hi in BANDS:
            tr = {t: v for t, v in trapped.items() if lo <= ATLAS[t] < hi}; ts = {t: v for t, v in topshare.items() if lo <= ATLAS[t] < hi}
            res[f"{src}_{n}"]["by_band"][lab] = {"tasks_trapped": len(tr), "pools_trapped": sum(len(v) for v in tr.values()),
                                                 "voting_trapped": boot(tr) if tr else None, "tasks_top": len(ts),
                                                 "top_wrong_share": boot(ts) if ts else None}
        print(src, n, res[f"{src}_{n}"])
(root / "docs/a12_data/error_clustering.json").write_text(json.dumps(res, indent=1))
