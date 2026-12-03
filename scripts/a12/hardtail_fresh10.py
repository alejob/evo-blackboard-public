"""Hard tail with fresh 10-agent pools: registered follow-up to the A12 selection check (2026-09-27; written and
fake-tested before the live runs; reads run outputs only, no model calls). Registration and results:
docs/a12_token_audit_2026-09-27.md, section 6.

Why. The hard tail is the 56 tasks (24 ARC-AGI-1, 32 ARC-AGI-2) that are in both the A12 25-agent runs and the A10
10-agent curve runs and have atlas solo rate below .05 (the rule of token_by_arm.py; task lists in
scripts/a12/fresh10_hardtail_{arc1,arc2}.json). Every earlier 10-agent pool on these tasks fed the rate that classified
them, so the earlier 10-agent values there regress to the mean. Fresh 10-agent pools (scripts/a8/calibrate_a8.py, 3 per
task, seeds 121001 and 121002) give the 10-against-25 comparison an independent 10-agent side. The 25-agent side is the
A12 runs, unchanged. ARC-AGI-1 and ARC-AGI-2 are never pooled.

What. Per benchmark, task-mean accuracy (mean over pools within a task, then over tasks) for: the fresh 10-agent pools
(voting pure_sampling_10, grid board 5+5_all, best board 5+5_all_prc, both boards with everyone voting, solo rate
k10/10); the same fields from the selecting pools (the A10 curve runs, 3 per task); the A12 25-agent pools (voting,
half_all, half_all_prc, solo rate k_all/25). Contrasts are per-task differences with token_by_arm.boot (imported
unchanged: task-clustered bootstrap, B = 10000, seeds 20260927, 1 and 2). Tokens per group in the fresh runs use
token_by_arm.pools and tokblock (imported unchanged): voting = the 10 proposal calls; best board = proposal slots 0 to 4
plus the 5 deliberators of 5+5_all_prc. Descriptive; no thresholds.

Checks (the script stops if one fails): each fresh run's tasks equal its split file and the recomputed tail; every task
has pools 0 to 2 in each source; each fresh run has 20 calls per pool, at most 10% of calls failed after retry, and no
DO_NOT_CITE.md; each fresh pool's k10 recomputes from the logged proposal grids against its own benchmark's answers;
the 25-agent and selecting-pool values reproduce docs/a12_token_audit/token_by_arm.json.

Usage (from the repository root, with the repository's Python):
    python scripts/a12/hardtail_fresh10.py --fresh-arc1 runs/a12/fresh10_hardtail_arc1 \\
        --fresh-arc2 runs/a12/fresh10_hardtail_arc2 --out docs/a12_token_audit/hardtail_fresh10.json
A run that is not citable (DO_NOT_CITE.md) is left out by omitting its option; the other benchmark is analysed alone."""
import argparse
import importlib.util
import json
import pathlib
import statistics as st
import sys
from collections import defaultdict

root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks  # noqa: E402

_spec = importlib.util.spec_from_file_location("token_by_arm", root / "scripts/a12/token_by_arm.py")
tba = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tba)
boot, jl = tba.boot, tba.jl  # token_by_arm.py's bootstrap and reader, unchanged

SOURCES = ("arc1", "arc2")
NAME = {"arc1": "ARC-AGI-1", "arc2": "ARC-AGI-2"}
DATA_ROOT = {"arc1": None, "arc2": root / "data/arc_agi_2"}
REPS, CALLS_PER_POOL = 3, 20  # 10 proposals + 5 deliberators each for 5+5_all and 5+5_all_prc
F10 = {"voting": "pure_sampling_10", "grid_board": "5+5_all", "best_board": "5+5_all_prc",
       "grid_board|everyone": "5+5_all|everyone", "best_board|everyone": "5+5_all_prc|everyone"}
F25 = {"voting": "voting", "grid_board": "half_all", "best_board": "half_all_prc"}
SUMMARY_KEYS = ("model", "pools", "calls", "failed_after_retry", "retried", "parse_errors", "length_outs",
                "other_failures", "transport_retries", "cost_usd", "cost_usd_incl_length_outs")


def check(ok, msg):
    if not ok:
        sys.exit(f"STOP: {msg}")


def hard_tail(src):
    """The rule of token_by_arm.py: in both the A12 25-agent runs and the A10 curve runs, atlas solo rate below .05."""
    atlas = json.load(open(root / "runs/probes/a10_task_atlas.json"))
    solo_atlas = {t["problem_id"]: t["solo"] for s in atlas.values() for t in s["tasks"]}
    c10 = {r["problem_id"] for d in tba.CURVE10[src] for r in jl(root / "runs/probes" / d / "rows.jsonl")}
    p25 = {r["problem_id"] for d in tba.RUNS25[src] for r in jl(root / "runs/a12" / d / "rows.jsonl")}
    tail = sorted(t for t in sorted(p25 & c10) if solo_atlas.get(t, 1) < .05)
    return tail, round(st.mean(solo_atlas[t] for t in tail), 4)


def rows(dirs, fields, n):
    """(problem_id, rep) -> 0/1 value per field, plus the solo rate k/n; a pool may appear only once."""
    out = {}
    for d in dirs:
        for r in jl(d / "rows.jsonl"):
            k = (r["problem_id"], r["rep"])
            check(k not in out, f"pool {k} appears twice ({d})")
            check(r.get("agents", 10) == n, f"{d}: rows are not {n}-agent rows")
            out[k] = {**{f: float(r[key]) for f, key in fields.items()}, "solo": (r["k10"] if n == 10 else r["k_all"]) / n,
                      "k": r["k10"] if n == 10 else r["k_all"]}
    return out


def by_task(pp, ts, label):
    """Per field: task -> mean over that task's pools, which must be reps 0 to REPS - 1. Also exact counts."""
    grouped = defaultdict(list)
    for (t, rep), x in pp.items():
        if t in ts:
            grouped[t].append((rep, x))
    check(set(grouped) == set(ts), f"{label}: tasks missing: {sorted(set(ts) - set(grouped))}")
    check(all(sorted(r for r, _ in v) == list(range(REPS)) for v in grouped.values()), f"{label}: a task lacks pools 0 to {REPS - 1}")
    fields = [f for f in next(iter(grouped.values()))[0][1] if f != "k"]
    means = {f: {t: st.mean(x[f] for _, x in grouped[t]) for t in sorted(ts)} for f in fields}
    xs = [x for v in grouped.values() for _, x in v]
    counts = {"pools": len(xs), "correct pools": {f: int(sum(x[f] for x in xs)) for f in fields if f != "solo"},
              "correct proposals": sum(x["k"] for x in xs)}
    return means, counts


def over_tasks(means):
    return {f: round(st.mean(v.values()), 3) for f, v in means.items()}


def contrasts(f10, a25, ts):
    b10, v10, b25, v25 = f10["best_board"], f10["voting"], a25["best_board"], a25["voting"]
    return {"best board 25 minus best board 10": boot({t: b25[t] - b10[t] for t in ts}),
            "voting 25 minus voting 10": boot({t: v25[t] - v10[t] for t in ts}),
            "premium growth (b25 - v25) - (b10 - v10)": boot({t: (b25[t] - v25[t]) - (b10[t] - v10[t]) for t in ts}),
            "best board 10 minus voting 10": boot({t: b10[t] - v10[t] for t in ts}),
            "best board 10 minus voting 25": boot({t: b10[t] - v25[t] for t in ts}),
            "best board 25 minus voting 25": boot({t: b25[t] - v25[t] for t in ts})}


def fresh_minus_selecting(fr, se, ts):
    out = {f: boot({t: fr[f][t] - se[f][t] for t in ts}) for f in fr}
    out["premium (best board minus voting)"] = boot(
        {t: (fr["best_board"][t] - fr["voting"][t]) - (se["best_board"][t] - se["voting"][t]) for t in ts})
    return out


def fresh_run(d, src, tail, split_ids):
    """Integrity of one fresh run; returns its logged summary fields."""
    check(not (d / "DO_NOT_CITE.md").exists(), f"{d} is marked DO_NOT_CITE")
    s = json.loads((d / "summary.json").read_text())
    check(split_ids == tail, f"{src}: split file differs from the recomputed hard tail")
    ids = sorted({r["problem_id"] for r in jl(d / "rows.jsonl")})
    check(ids == split_ids, f"{d}: tasks differ from the split file")
    check(s["pools"] == REPS * len(tail) and s["calls"] == CALLS_PER_POOL * s["pools"], f"{d}: pools {s['pools']}, calls {s['calls']}")
    check(s["failed_after_retry"] <= .10 * s["calls"], f"{d}: failed after retry {s['failed_after_retry']} of {s['calls']}")
    truth = {t.problem_id: t.test_output for t in load_arc_tasks("evaluation", data_root=DATA_ROOT[src])}
    grids = defaultdict(dict)
    for c in jl(d / "calls.jsonl"):
        if c["phase"] == "propose" and not c.get("is_retry_source"):
            k = (c["problem_id"], c["rep"])
            check(c["slot"] not in grids[k], f"{d}: proposal slot {c['slot']} of {k} logged twice")
            grids[k][c["slot"]] = c["grid"]
    for r in jl(d / "rows.jsonl"):
        g = grids[(r["problem_id"], r["rep"])]
        check(sorted(g) == list(range(10)), f"{d}: {r['problem_id']} rep {r['rep']} lacks 10 proposals")
        check(sum(x == truth[r["problem_id"]] for x in g.values()) == r["k10"],
              f"{d}: k10 of {r['problem_id']} rep {r['rep']} does not recompute against {NAME[src]}")
    return {k: s[k] for k in SUMMARY_KEYS}


def cross_check(src, sel, a25, tok25, b25v25):
    """The selecting-pool and 25-agent hard-tail values must reproduce the committed token_by_arm.json."""
    ref = json.loads((root / "docs/a12_token_audit/token_by_arm.json").read_text())[src]
    tail = ref["accuracy"]["hard tail, 25-agent pools"]
    check(tail["10 from selecting pools (biased; no independent estimate)"] ==
          {"voting": sel["voting"], "board": sel["best_board"], "solo": sel["solo"]}, f"{src}: selecting pools differ from token_by_arm.json")
    check(tail["25"] == {"voting": a25["voting"], "board": a25["best_board"], "solo": a25["solo"]}, f"{src}: 25-agent values differ from token_by_arm.json")
    check(ref["tokens_per_group"]["hard tail, 25 agents"] == tok25, f"{src}: 25-agent tokens differ from token_by_arm.json")
    r = tail["board25_minus_voting25"]
    got = [b25v25["est"], *b25v25["ci95"], *(x for ci in b25v25["ci95_other_seeds"] for x in ci)]
    want = [r["est"], *r["ci95"], *(x for ci in r["ci95_other_seeds"] for x in ci)]
    check(all(abs(a - b) < .0015 for a, b in zip(got, want)), f"{src}: within-25 contrast differs from token_by_arm.json")
    return "ok: selecting-pool and 25-agent accuracy, 25-agent tokens and the within-25 contrast match token_by_arm.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh-arc1", help="fresh ARC-AGI-1 run directory (omit only if that run is not citable)")
    ap.add_argument("--fresh-arc2", help="fresh ARC-AGI-2 run directory (omit only if that run is not citable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sources = [s for s in SOURCES if getattr(a, "fresh_" + s)]
    check(sources, "give --fresh-arc1, --fresh-arc2 or both")
    fresh_dirs = {s: root / getattr(a, "fresh_" + s) for s in sources}
    res = {"note": __doc__.split("\n\n")[0],
           "design": {"fresh runs": {s: str(pathlib.Path(getattr(a, "fresh_" + s))) for s in sources},
                      "split files": {s: f"scripts/a12/fresh10_hardtail_{s}.json" for s in SOURCES},
                      "selecting pools": {s: [f"runs/probes/{d}" for d in tba.CURVE10[s]] for s in SOURCES},
                      "25-agent pools": {s: [f"runs/a12/{d}" for d in tba.RUNS25[s]] for s in SOURCES},
                      "accuracy": "mean over pools within a task, then over tasks",
                      "bootstrap": "token_by_arm.boot: tasks resampled, B = 10000, seeds 20260927 (ci95), 1 and 2 (ci95_other_seeds)",
                      "token attribution": "voting = the 10 proposal calls; best board = proposal slots 0 to 4 + the 5 deliberators of 5+5_all_prc"}}
    for src in sources:
        tail, atlas_solo = hard_tail(src)
        split_ids = json.loads((root / res["design"]["split files"][src]).read_text())["evolution_pool"]
        summary = fresh_run(fresh_dirs[src], src, tail, split_ids)
        ts = set(tail)
        fr, fr_n = by_task(rows([fresh_dirs[src]], F10, 10), ts, "fresh 10-agent pools")
        se, se_n = by_task(rows([root / "runs/probes" / d for d in tba.CURVE10[src]], F10, 10), ts, "selecting pools")
        tw, tw_n = by_task(rows([root / "runs/a12" / d for d in tba.RUNS25[src]], F25, 25), ts, "25-agent pools")
        p25 = {}
        for d in tba.RUNS25[src]:
            p25.update(tba.pools(root / "runs/a12" / d, 25, 13, "half_all_prc", "voting", "half_all_prc"))
        tok25 = tba.tokblock(p25, ts)
        tok10 = tba.tokblock(tba.pools(fresh_dirs[src], 10, 5, "5+5_all_prc", "pure_sampling_10", "5+5_all_prc"), ts)
        acc = {"fresh 10-agent pools": over_tasks(fr), "selecting 10-agent pools (biased)": over_tasks(se),
               "A12 25-agent pools": over_tasks(tw), "atlas solo rate (the classifying rate)": atlas_solo}
        con = contrasts(fr, tw, tail)
        res[src] = {"benchmark": NAME[src], "tasks": len(tail), "fresh run summary (as logged)": summary,
                    "accuracy (task means)": acc,
                    "counts": {"fresh 10-agent pools": fr_n, "selecting 10-agent pools": se_n, "A12 25-agent pools": tw_n},
                    "contrasts, fresh 10-agent pools against A12 25-agent pools": con,
                    "fresh minus selecting 10-agent pools (regression to the mean)": fresh_minus_selecting(fr, se, tail),
                    "tokens per group (thousands)": {"fresh 10-agent pools": tok10, "A12 25-agent pools (reference)": tok25},
                    "cross-check": cross_check(src, acc["selecting 10-agent pools (biased)"], acc["A12 25-agent pools"], tok25,
                                               con["best board 25 minus voting 25"])}
    out = root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    fmt = lambda b: f"{b['est']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]  seeds 1, 2: " + \
        ", ".join(f"[{c[0]:+.3f}, {c[1]:+.3f}]" for c in b["ci95_other_seeds"])
    for src in sources:
        R = res[src]
        print(f"== {R['benchmark']}: {R['tasks']} tasks; fresh run: " +
              ", ".join(f"{k} {R['fresh run summary (as logged)'][k]}" for k in ("pools", "calls", "failed_after_retry", "retried", "length_outs")))
        print(f"  {'task-mean accuracy':<36}" + "".join(f"{f:>21}" for f in [*F10, "solo"]))
        for k, v in R["accuracy (task means)"].items():
            if isinstance(v, dict):
                print(f"  {k:<36}" + "".join(f"{v[f]:>21.3f}" if f in v else f"{'-':>21}" for f in [*F10, "solo"]))
            else:
                print(f"  {k:<36}{v:>21.4f}")
        print("  contrasts, fresh 10 against A12 25 (estimate [95%, seed 20260927]; other seeds):")
        for k, v in R["contrasts, fresh 10-agent pools against A12 25-agent pools"].items():
            print(f"    {k:<44} {fmt(v)}")
        print("  fresh minus selecting 10-agent pools:")
        for k, v in R["fresh minus selecting 10-agent pools (regression to the mean)"].items():
            print(f"    {k:<44} {fmt(v)}")
        for k, v in R["tokens per group (thousands)"].items():
            print(f"  tokens, {k:<34} voting {v['voting_in_out_k'][0]} + {v['voting_in_out_k'][1]} = {v['voting_total_k']}k, "
                  f"board {v['board_in_out_k'][0]} + {v['board_in_out_k'][1]} = {v['board_total_k']}k; board/voting total "
                  f"{v['ratio_total']:.2f}, input {v['ratio_input']:.2f}, output {v['ratio_output']:.2f}, list price {v['ratio_list_price']:.2f}")
        print(f"  cross-check: {R['cross-check']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
