"""Main effects of each board-rule allele on collective accuracy, pooled over the four A2 runs
(3,072 single-trial units, 12 tasks). Linear probability model with task fixed effects (pure Python OLS).
Second model adds the blind-round state k, which is rule-independent noise."""
import json, sys, random, statistics as st
sys.path.insert(0, "."); sys.path.insert(0, "analysis_scratch")
from units import load_units
from evo_blackboard.experiments.board_rules import BOARD_GENES

def solve(A, b):
    n = len(A); M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        if abs(M[p][i]) < 1e-10: raise ValueError("singular")
        M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i and M[r][i]:
                f = M[r][i] / M[i][i]
                for c in range(i, n + 1): M[r][c] -= f * M[i][c]
    return [M[i][n] / M[i][i] for i in range(n)]

U = load_units()
tasks = sorted({u["problem_id"] for u in U})
def rows(units, with_k):
    names = [f"{g}={a} (vs {al[0]})" for g, al in BOARD_GENES.items() for a in al[1:]]
    names += ["task:" + t for t in tasks] + ([f"k={k}" for k in range(1, 6)] if with_k else [])
    X = []
    for u in units:
        r = [1.0 if u["rules"][g] == a else 0.0 for g, al in BOARD_GENES.items() for a in al[1:]]
        r += [1.0 if u["problem_id"] == t else 0.0 for t in tasks]
        if with_k: r += [1.0 if u["k_blind"] == k else 0.0 for k in range(1, 6)]
        X.append(r)
    return X, names
def fit(units, with_k):
    X, names = rows(units, with_k); y = [1.0 if u["final_ok"] else 0.0 for u in units]
    p = len(names)
    # drop all-zero columns (a task absent from a bootstrap sample)
    keep = [j for j in range(p) if any(x[j] for x in X)]
    XtX = [[sum(x[a] * x[b] for x in X) for b in keep] for a in keep]
    Xty = [sum(x[a] * yi for x, yi in zip(X, y)) for a in keep]
    beta = solve(XtX, Xty)
    return {names[j]: bj for j, bj in zip(keep, beta)}
for with_k in (False, True):
    beta = fit(U, with_k)
    rng = random.Random(1); draws = []
    by_task = {t: [u for u in U if u["problem_id"] == t] for t in tasks}
    for _ in range(120):
        sample = [u for t in (rng.choice(tasks) for _ in tasks) for u in by_task[t]]
        try: draws.append(fit(sample, with_k))
        except ValueError: pass
    print(f"\n=== LPM with task fixed effects{' + blind-state k' if with_k else ''} ===")
    for name in beta:
        if name.startswith(("task:", "k=")): continue
        vals = sorted(d[name] for d in draws if name in d)
        lo, hi = vals[int(.025 * len(vals))], vals[int(.975 * len(vals)) - 1]
        print(f"  {name:64s} {beta[name]:+.3f}   task-cluster 95% CI [{lo:+.3f}, {hi:+.3f}]")
print("\nunits per allele:", {g: {a: sum(u['rules'][g] == a for u in U) for a in al} for g, al in BOARD_GENES.items()})
for r in ("1", "2"):
    us = [u for u in U if u["rules"]["board_rounds"] == r]
    print(f"board_rounds={r}: mean tokens/unit {st.mean(u['tokens'] for u in us):,.0f}  accuracy {st.mean(u['final_ok'] for u in us):.3f}")
