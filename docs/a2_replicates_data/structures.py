"""Offline emulation of group STRUCTURES from the logged 5+5 units (12 evolution tasks):
how accuracy varies with the number of deliberators, the final-vote rule, and pure sampling."""
import json, sys, random, statistics as st
from collections import defaultdict
sys.path.insert(0, "."); sys.path.insert(0, "analysis_scratch")
from units import load_units, TRUTH
from evo_blackboard.benchmarks.arc_agi import plurality_vote

U = [u for u in load_units() if u["rounds_run"] >= 1]
rng = random.Random(3)
def ok(grids, pid): return plurality_vote(grids)[0] == TRUTH[pid]
by_task = defaultdict(list)
for u in U: by_task[u["problem_id"]].append(u)
tasks = sorted(by_task)
def task_mean(f):                       # equal weight per task, as in the evolution's task sampling
    return st.mean(st.mean(f(u) for u in by_task[t]) for t in tasks)

print("read scope x deliberators (one board round; final vote = deliberators only), task-weighted accuracy")
for scope in ("all_peers", "random_2", "random_1"):
    row = []
    for d in (1, 2, 3, 4, 5):
        def f(u, d=d):
            if u["rules"]["read_scope"] != scope: return None
            outs = [u["calls"][1][s]["grid"] for s in range(5)]
            return st.mean(ok(rng.sample(outs, d), u["problem_id"]) for _ in range(6))
        vals = {t: [v for v in (f(u) for u in by_task[t]) if v is not None] for t in tasks}
        row.append(st.mean(st.mean(v) for v in vals.values() if v))
    print(f"  {scope:10s} d=1..5: " + "  ".join(f"{x:.3f}" for x in row))
print("\nfinal-vote rule at 5 proposers + 5 deliberators (all scopes pooled)")
print("  deliberators only       %.3f" % task_mean(lambda u: ok([u["calls"][1][s]["grid"] for s in range(5)], u["problem_id"])))
print("  everyone (10 votes)     %.3f" % task_mean(lambda u: ok([u["calls"][1][s]["grid"] for s in range(5)] + [u["calls"][0][s]["grid"] for s in range(5)], u["problem_id"])))
print("  proposers only (blind5) %.3f" % task_mean(lambda u: ok([u["calls"][0][s]["grid"] for s in range(5)], u["problem_id"])))
print("\npure sampling with the same 10 calls: pool the blind rounds of two units of the same task")
def blind_pool(n_units, draws=3000):
    accs = []
    for t in tasks:
        hits = 0
        for _ in range(draws // len(tasks)):
            pick = rng.sample(by_task[t], n_units)
            hits += ok([p["calls"][0][s]["grid"] for p in pick for s in range(5)], t)
        accs.append(hits / (draws // len(tasks)))
    return st.mean(accs)
for n in (1, 2, 3, 4):
    print(f"  blind x{5*n:2d} votes: {blind_pool(n):.3f}")
print("\nreference: 5+5, all_peers, deliberators only, by task")
for t in tasks:
    us = [u for u in by_task[t] if u["rules"]["read_scope"] == "all_peers"]
    print(f"  {t}  n={len(us):3d}  blind5={st.mean(u['blind_vote_ok'] for u in us):.2f}  5+5={st.mean(u['final_ok'] for u in us):.2f}")
