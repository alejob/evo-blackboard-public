"""A52 drift check, one more column: advocate board minus plain board over ALL pools (the advocate board equals the plain
board on pools without a consensus, as in the run), task-clustered, 10,000 draws. Reads the compact pool records; no calls.
Usage: drift_all_pools.py [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random

ROOT = pathlib.Path(__file__).resolve().parents[2]


def task_boot(pairs, B=10000, seed=20261128):
    per: dict = {}
    for t, x in pairs:
        per.setdefault(t, []).append(x)
    ts = sorted(per)
    mean = lambda s: sum(sum(per[t]) for t in s) / sum(len(per[t]) for t in s)  # noqa: E731
    rng = random.Random(seed)
    d = sorted(mean([rng.choice(ts) for _ in ts]) for _ in range(B))
    return [round(mean(ts), 4), round(d[int(0.025 * B)], 4), round(d[int(0.975 * B)], 4)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = [json.loads(l) for l in open(ROOT / "docs/a52_data/drift/pools_compact.jsonl")]
    res = {}
    for e in ("Middle", "Trap", "Easy"):
        X = [r for r in R if r["env"] == e]
        res[e] = {"pools": len(X), "consensus_pools": sum(r["consensus"] for r in X),
                  "A_minus_B_all_pools": task_boot([(r["problem_id"], r["A"] - r["B"]) for r in X]),
                  "A_all_pools": task_boot([(r["problem_id"], r["A"]) for r in X])}
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
