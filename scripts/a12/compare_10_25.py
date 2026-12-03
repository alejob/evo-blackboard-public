"""A12 analysis, written and fake-tested before any 25-agent result was read (2026-09-25).
Compares the reward curve at 25 agents with the 10-agent curve on the SAME tasks, arm for arm, per source.
Difficulty axis for both sizes: the task's solo rate from the A10 atlas (130 draws per task), so bands are identical.
10-agent side: the A10 reward-curve rows (3 pools, every arm). 25-agent side: the A12 rows (3 pools, every arm).
Premium = paired per-pool difference, arm minus voting of the same size; task-clustered bootstrap 95% intervals."""
import argparse, json, pathlib, random, statistics as st
from collections import defaultdict

root = pathlib.Path(__file__).resolve().parents[2]
MAP = {"voting": ("pure_sampling_10", "voting"), "board_D": ("5+5_all", "half_all"), "board_E": ("5+5_all|everyone", "half_all|everyone"),
       "prc_D": ("5+5_all_prc", "half_all_prc"), "prc_E": ("5+5_all_prc|everyone", "half_all_prc|everyone"),
       "read_two": ("5+5_two", "half_two"), "verify": ("5+5_all_verify", "half_all_verify"),
       "eighty_D": ("8+2_all", "eighty_all"), "eighty_E": ("8+2_all|everyone", "eighty_all|everyone"),
       "no_peer": ("no_peer_5", "no_peer"), "blind_grid": ("blind_grid_5", "blind_grid")}
TEN = {"arc1": ["a10_curve_arc1_luna6", "a10_curve_arc1_mid_luna6"], "arc2": ["a10_curve_arc2_luna6"]}
BANDS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01)]


def rows(run):
    p = root / run / "rows.jsonl"
    if not p.exists():
        p = root / "runs/probes" / run / "rows.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def boot(by_task, fn, seed=990012, B=3000):
    ts = sorted(t for t in by_task if by_task[t])
    if not ts: return None
    def stat(sel):
        v = [fn(r) for t in sel for r in by_task[t]]; v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None
    pt = stat(ts); rng = random.Random(seed); d = sorted(x for x in (stat([rng.choice(ts) for _ in ts]) for _ in range(B)) if x is not None)
    return round(pt, 3), round(d[int(.025 * len(d))], 3), round(d[int(.975 * len(d)) - 1], 3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs25", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    atlas = json.loads((root / "runs/probes/a10_task_atlas.json").read_text())
    solo = {t["problem_id"]: t["solo"] for src in atlas.values() for t in src["tasks"]}
    r25 = [r for run in a.runs25 for r in rows(run)]
    src_of = {}
    for src, runs in TEN.items():
        for run in runs:
            for r in rows(run): src_of[r["problem_id"]] = src
    res = {}
    for src in ("arc1", "arc2"):
        ids = sorted({r["problem_id"] for r in r25 if src_of.get(r["problem_id"]) == src})
        if not ids: continue
        t10 = defaultdict(list); t25 = defaultdict(list)
        for run in TEN[src]:
            for r in rows(run):
                if r["problem_id"] in ids: t10[r["problem_id"]].append(r)
        for r in r25:
            if r["problem_id"] in ids: t25[r["problem_id"]].append(r)
        out = {}
        blocks = ([(f"{lo:.1f}-{min(hi, 1):.1f}", [t for t in ids if lo <= solo[t] < hi]) for lo, hi in BANDS]
                  + [("hard tail <.05", [t for t in ids if solo[t] < 0.05]), ("all candidates", ids)])  # hard-tail block added before the full-curve runs
        for lab, ts in blocks:
            if not ts: continue
            b = {"tasks": len(ts), "mean_solo": round(st.mean(solo[t] for t in ts), 3)}
            for name, (k10, k25) in MAP.items():
                b[name + "_10"] = boot({t: t10[t] for t in ts}, lambda r, k=k10: float(r[k]) if k in r else None)
                b[name + "_25"] = boot({t: t25[t] for t in ts}, lambda r, k=k25: float(r[k]) if k in r else None)
                if name != "voting":
                    b[name + "_prem_10"] = boot({t: t10[t] for t in ts}, lambda r, k=k10: float(r[k]) - float(r["pure_sampling_10"]) if k in r else None)
                    b[name + "_prem_25"] = boot({t: t25[t] for t in ts}, lambda r, k=k25: float(r[k]) - float(r["voting"]) if k in r else None)
            out[lab] = b
        res[src] = out
    (root / a.out).write_text(json.dumps(res, indent=1))
    for src, out in res.items():
        print(f"== {src}")
        for lab, b in out.items():
            f = lambda k: f"{b[k][0]:.2f}" if b.get(k) else "  - "
            print(f"  {lab:>14} n={b['tasks']:>2} solo {b['mean_solo']:.2f} | voting 10 {f('voting_10')} 25 {f('voting_25')} | "
                  f"best board (prc D) 10 {f('prc_D_10')} 25 {f('prc_D_25')} | premium 10 {b.get('prc_D_prem_10')} 25 {b.get('prc_D_prem_25')}")


if __name__ == "__main__":
    main()
