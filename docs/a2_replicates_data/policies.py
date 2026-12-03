"""Off-policy evaluation of DECISION rules on the logged units: when to deliberate, how to aggregate."""
import json, sys, statistics as st
from collections import Counter
sys.path.insert(0, "."); sys.path.insert(0, "analysis_scratch")
from units import load_units, TRUTH
from evo_blackboard.benchmarks.arc_agi import plurality_vote

U = [u for u in load_units() if u["rounds_run"] >= 1]      # units where a board round actually ran
print("units with a board round:", len(U))
def key(g): return json.dumps(g)
def top_count(grids):
    c = Counter(key(g) for g in grids if g is not None)
    return max(c.values()) if c else 0
def vote(grids): return plurality_vote(grids)[0]

res = Counter(); n = len(U)
bytop = {}
for u in U:
    truth = TRUTH[u["problem_id"]]
    blind = [u["calls"][0][s]["grid"] for s in range(5)]
    r1 = [u["calls"][1][s]["grid"] for s in range(5)]
    last_r = max(r for r in u["calls"] if r > 0)
    last = [u["calls"][last_r][s]["grid"] for s in range(5)]
    m = top_count(blind)
    ok_blind, ok_last, ok_r1 = vote(blind) == truth, vote(last) == truth, vote(r1) == truth
    res["blind only (no board)"] += ok_blind
    res["always deliberate, last round votes (CURRENT)"] += ok_last
    res["always deliberate, round-1 board votes"] += ok_r1
    res["always deliberate, blind+last pooled (10 votes)"] += vote(blind + last) == truth
    res["always deliberate, last+blind pooled, last first"] += vote(last + blind) == truth
    for thr in (2, 3, 4, 5):
        res[f"skip board if >= {thr} blind answers agree, else last round"] += (ok_blind if m >= thr else ok_last)
    bytop.setdefault(m, []).append((ok_blind, ok_last, u["k_blind"]))
for name, v in sorted(res.items(), key=lambda kv: -kv[1]):
    print(f"  {v/n:.3f}  {name}")
print("\nBy size of the largest agreeing blind group (what the harness CAN see):")
print("  top  share   blind_vote_ok  after_board_ok   P(largest group is the correct one)")
for m in sorted(bytop):
    rows = bytop[m]
    print(f"  {m}    {len(rows)/n:.3f}   {st.mean(r[0] for r in rows):.3f}          {st.mean(r[1] for r in rows):.3f}")
# tokens saved by skipping
tok_board = st.mean(sum((c.get('prompt_tokens') or 0)+(c.get('completion_tokens') or 0) for r in u["calls"] if r>0 for c in u["calls"][r].values()) for u in U)
tok_blind = st.mean(sum((c.get('prompt_tokens') or 0)+(c.get('completion_tokens') or 0) for c in u["calls"][0].values()) for u in U)
print(f"\nmean tokens: blind round {tok_blind:,.0f}, board rounds {tok_board:,.0f}")
for thr in (2, 3):
    share = sum(len(v) for m, v in bytop.items() if m >= thr) / n
    print(f"  threshold {thr}: board skipped in {share:.1%} of units")
