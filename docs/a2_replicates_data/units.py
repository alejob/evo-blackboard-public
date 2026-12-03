"""Rebuild units (one trial = 5 blind calls + board rounds) from the A2 replicate call logs."""
import json, sys, glob
from collections import defaultdict
sys.path.insert(0, ".")
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote

TRUTH = {t.problem_id: t.test_output for t in load_arc_tasks("evaluation")}
RUNS = ["selection_seed52001", "ablation_seed52001", "selection_seed53001", "ablation_seed53001"]

def load_units(runs=RUNS, root="runs/a2_replicates"):
    out = []
    for run in runs:
        units = defaultdict(lambda: {"calls": defaultdict(dict)})
        for l in open(f"{root}/{run}/calls.jsonl"):
            c = json.loads(l)
            if c.get("is_retry_source"): continue
            br = 0 if c["phase"] == "blind" else int(c["phase"].replace("board", ""))
            base = c["seed"] - c["slot"] - 100 * br
            if base % 40:
                for a in (1, 2):
                    b2 = c["seed"] - 50_000 * a - c["slot"] - 100 * br
                    if b2 % 40 == 0: base = b2; break
            u = units[(c["problem_id"], base)]
            u["rules"] = c["rules"]; u["problem_id"] = c["problem_id"]; u["base"] = base; u["run"] = run
            u["calls"][br][c["slot"]] = c
        for u in units.values():
            if len(u["calls"][0]) != 5: continue
            rounds = sorted(r for r in u["calls"] if r > 0)
            if any(len(u["calls"][r]) != 5 for r in rounds): continue
            truth = TRUTH[u["problem_id"]]
            blind = [u["calls"][0][s] for s in range(5)]
            last = [u["calls"][rounds[-1]][s] for s in range(5)] if rounds else blind
            u["k_blind"] = sum(c["grid"] == truth for c in blind)
            u["k_final"] = sum(c["grid"] == truth for c in last)
            u["blind_vote_ok"] = plurality_vote([c["grid"] for c in blind])[0] == truth
            u["final_ok"] = plurality_vote([c["grid"] for c in last])[0] == truth
            u["rounds_run"] = len(rounds)
            u["gen"] = (u["base"] // 100_000) % 1000
            u["tokens"] = sum((c.get("prompt_tokens") or 0) + (c.get("completion_tokens") or 0)
                              for r in u["calls"].values() for c in r.values())
            out.append(u)
    return out

if __name__ == "__main__":
    U = load_units()
    print("units", len(U))
    from collections import Counter
    kc = Counter(u["k_blind"] for u in U)
    print("k_blind distribution:", {k: round(kc[k] / len(U), 3) for k in range(6)})
    print("P(final collective correct | k_blind):")
    for k in range(6):
        us = [u for u in U if u["k_blind"] == k]
        print(f"  k={k}: n={len(us):4d}  final_ok={sum(u['final_ok'] for u in us)/max(1,len(us)):.3f}  blind_vote_ok={sum(u['blind_vote_ok'] for u in us)/max(1,len(us)):.3f}")
    print("overall: blind plurality ok %.3f, final ok %.3f" % (sum(u["blind_vote_ok"] for u in U)/len(U), sum(u["final_ok"] for u in U)/len(U)))
    # variance explained by k
    import statistics as st
    tot = st.pvariance([u["final_ok"] for u in U])
    within = sum(len(g) * st.pvariance([u["final_ok"] for u in g]) for g in ([u for u in U if u["k_blind"] == k] for k in range(6)) if g) / len(U)
    print(f"variance of final_ok: total {tot:.4f}, within k-strata {within:.4f}  => k explains {1-within/tot:.1%}")
    print("per task: n, mean k, P(k in 1..2), final_ok")
    for pid in sorted({u["problem_id"] for u in U}):
        us = [u for u in U if u["problem_id"] == pid]
        print(f"  {pid} n={len(us):3d} mean_k={st.mean(u['k_blind'] for u in us):.2f} P(k=0)={sum(u['k_blind']==0 for u in us)/len(us):.2f} P(k in 1,2)={sum(u['k_blind'] in (1,2) for u in us)/len(us):.2f} P(k>=3)={sum(u['k_blind']>=3 for u in us)/len(us):.2f} final_ok={sum(u['final_ok'] for u in us)/len(us):.2f}")
