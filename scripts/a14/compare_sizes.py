"""A14 analysis, written and fake-tested before any 50-agent result was read (2026-09-27).
Compares the reward curve at 50 agents with the curves at 25 (A12) and 10 (A10) on the SAME tasks, arm for arm.
Difficulty axis for every size: the task's solo rate from the A10 atlas, so bands are identical to A12's.
Premium = paired per-pool difference, arm minus voting of the same size. Growth 25 -> 50 = per-task mean premium at
50 minus per-task mean premium at 25 (independent pools), averaged over tasks. Task-clustered bootstrap 95% intervals
(B = 10,000, fixed seed) on premiums, growth and the gate; accuracies are point estimates.
10-agent values are reference only: for the middle group they come from the pools that selected the tasks (see
docs/a12_token_audit_2026-09-27.md, section 4). The 25- and 50-agent pools are independent of every task selection.
Token-matched voting at 50: R = mean tokens (prompt + completion) per pool of the designated board (proposal slots
0 to 24 plus the half_all_prc deliberators) over those of 50 voters (slots 0 to 49); the matched group is the
voting@k column with k nearest 50 * R (ties to the larger k), capped at the largest k run.
Gate for the evolution cells (registered in docs/exploratory_a14_reward_map_50_agents_2026-09-27.md): at 50 agents,
HILL-12 prc_D premium >= +0.15 with the interval's lower end > 0, and NO-REWARD-12 prc_D premium <= +0.05."""
import argparse, json, pathlib, random, statistics as st
from collections import defaultdict

root = pathlib.Path(__file__).resolve().parents[2]
MAP = {"voting": ("pure_sampling_10", "voting"), "board_D": ("5+5_all", "half_all"), "board_E": ("5+5_all|everyone", "half_all|everyone"),
       "prc_D": ("5+5_all_prc", "half_all_prc"), "prc_E": ("5+5_all_prc|everyone", "half_all_prc|everyone"),
       "read_two": ("5+5_two", "half_two"), "verify": ("5+5_all_verify", "half_all_verify"),
       "eighty_D": ("8+2_all", "eighty_all"), "eighty_E": ("8+2_all|everyone", "eighty_all|everyone"),
       "no_peer": ("no_peer_5", "no_peer"), "blind_grid": ("blind_grid_5", "blind_grid")}
TEN = ["runs/probes/a10_curve_arc1_luna6", "runs/probes/a10_curve_arc1_mid_luna6", "runs/probes/a10_curve_arc2_luna6"]
TWENTYFIVE = [f"runs/a12/{p}25_{s}" for p in ("curve", "rest") for s in ("arc1", "arc2", "arc1_mid")]
BANDS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01)]
CELLS = {"HILL-12": "scripts/a10/split_hill12.json", "NO-REWARD-12": "scripts/a10/split_noreward12.json"}
GATE = {"HILL-12": ("min", 0.15), "NO-REWARD-12": ("max", 0.05)}
B, SEED = 10000, 20260928


def path(run):
    p = pathlib.Path(run)
    return p if p.is_absolute() else root / p


def rows(run):
    f = path(run) / "rows.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def calls(run):
    f = path(run) / "calls.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def by_task(rs, ts):
    d = defaultdict(list)
    for r in rs:
        if r["problem_id"] in ts: d[r["problem_id"]].append(r)
    return d


def _task_totals(bt, fn):
    sums, cnts = [], []
    for t in sorted(t for t in bt if bt[t]):
        v = [x for x in (fn(r) for r in bt[t]) if x is not None]
        if v: sums.append(sum(v)); cnts.append(len(v))
    return sums, cnts


def point_rows(bt, fn):
    """Pool-weighted mean of fn(row) over the tasks' rows (no interval)."""
    sums, cnts = _task_totals(bt, fn)
    return [round(sum(sums) / sum(cnts), 3)] if cnts else None


def boot_rows(bt, fn, seed=SEED):
    """Pool-weighted mean of fn(row) over the tasks' rows, tasks resampled (B draws, fixed seed)."""
    sums, cnts = _task_totals(bt, fn)
    if not cnts: return None
    n, idx, rng, d = len(cnts), range(len(cnts)), random.Random(seed), []
    for _ in range(B):
        sel = rng.choices(idx, k=n); c = sum(cnts[i] for i in sel)
        if c: d.append(sum(sums[i] for i in sel) / c)
    d.sort()
    return [round(sum(sums) / sum(cnts), 3), round(d[int(.025 * len(d))], 3), round(d[int(.975 * len(d)) - 1], 3)]


def boot_tasks(vals, seed=SEED):
    """Mean over tasks of one value per task, tasks resampled (B draws, fixed seed)."""
    ts = sorted(vals)
    if not ts: return None
    v = [vals[t] for t in ts]; n, idx, rng = len(v), range(len(v)), random.Random(seed)
    d = sorted(sum(v[i] for i in rng.choices(idx, k=n)) / n for _ in range(B))
    return [round(sum(v) / n, 3), round(d[int(.025 * len(d))], 3), round(d[int(.975 * len(d)) - 1], 3)]


def prem_fn(key, vote):
    return lambda r: (float(r[key]) - float(r[vote])) if key in r and vote in r else None


def task_mean_prem(bt, key, vote):
    out = {}
    for t, rs in bt.items():
        v = [float(r[key]) - float(r[vote]) for r in rs if key in r and vote in r]
        if v: out[t] = st.mean(v)
    return out


def matched_voting(c50, r50, ts):
    """R and the voting@k column matched to the designated board's tokens, from the 50-agent call logs."""
    tok = defaultdict(lambda: [0, 0])  # (pid, rep) -> [board tokens, 50-voter tokens]
    for c in c50:
        if c["problem_id"] not in ts: continue
        t = c.get("prompt_tokens", 0) + c.get("completion_tokens", 0); k = (c["problem_id"], c["rep"])
        if c["phase"] == "propose":
            if c["slot"] < 50: tok[k][1] += t
            if c["slot"] < 25: tok[k][0] += t
        elif c["phase"] == "half_all_prc":
            tok[k][0] += t
    pools = [v for v in tok.values() if v[1] > 0]
    if not pools: return None
    R = st.mean(v[0] for v in pools) / st.mean(v[1] for v in pools)
    cols = sorted(int(k.split("@")[1]) for k in (r50[0] if r50 else {}) if k.startswith("voting@"))
    if not cols: return {"R": round(R, 3), "k_star": None, "note": "no voting@k columns"}
    target = 50 * R
    k_star = min(cols, key=lambda k: (abs(k - target), -k))
    return {"R": round(R, 3), "target_k": round(target, 1), "k_star": k_star, "capped": target > max(cols) + 2.5, "columns": cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs50", nargs="+", required=True); ap.add_argument("--runs25", nargs="+", default=TWENTYFIVE)
    ap.add_argument("--runs10", nargs="+", default=TEN); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    atlas = json.loads((root / "runs/probes/a10_task_atlas.json").read_text())
    solo = {t["problem_id"]: t["solo"] for src in atlas.values() for t in src["tasks"]}
    src_of = {t["problem_id"]: src for src, v in atlas.items() for t in v["tasks"]}
    r10 = [r for run in a.runs10 for r in rows(run)]; r25 = [r for run in a.runs25 for r in rows(run)]
    r50 = [r for run in a.runs50 for r in rows(run)]; c50 = [c for run in a.runs50 for c in calls(run)]
    cells = {name: set(json.loads((root / f).read_text())["evolution_pool"]) for name, f in CELLS.items()}
    res = {"note": __doc__.split("\n")[0], "runs50": a.runs50, "pools50": len(r50), "tasks50": len({r["problem_id"] for r in r50}), "by_source": {}, "gate": {}}
    for src in ("arc1", "arc2"):
        ids = sorted({r["problem_id"] for r in r50 if src_of.get(r["problem_id"]) == src})
        if not ids: continue
        ids_set = set(ids)
        blocks = ([(f"{lo:.1f}-{min(hi, 1):.1f}", [t for t in ids if lo <= solo[t] < hi]) for lo, hi in BANDS]
                  + [("hard tail <.05", [t for t in ids if solo[t] < 0.05]), ("all tasks run at 50", ids)])
        mv = matched_voting(c50, [r for r in r50 if r["problem_id"] in ids_set], ids_set)
        out = {"token_matching": mv}
        for lab, ts in blocks:
            if not ts: continue
            ts = set(ts); b10, b25, b50 = by_task(r10, ts), by_task(r25, ts), by_task(r50, ts)
            blk = {"tasks": len(ts), "tasks_with_25": len(b25), "mean_solo": round(st.mean(solo[t] for t in ts), 3)}
            for name, (k10, kN) in MAP.items():
                blk[name + "_10"] = point_rows(b10, lambda r, k=k10: float(r[k]) if k in r else None)
                blk[name + "_25"] = point_rows(b25, lambda r, k=kN: float(r[k]) if k in r else None)
                blk[name + "_50"] = point_rows(b50, lambda r, k=kN: float(r[k]) if k in r else None)
                if name != "voting":
                    blk[name + "_prem_10"] = point_rows(b10, prem_fn(k10, "pure_sampling_10"))
                    blk[name + "_prem_25"] = boot_rows(b25, prem_fn(kN, "voting"))
                    blk[name + "_prem_50"] = boot_rows(b50, prem_fn(kN, "voting"))
                    p25, p50 = task_mean_prem(b25, kN, "voting"), task_mean_prem(b50, kN, "voting")
                    both = sorted(set(p25) & set(p50))
                    blk[name + "_growth_25_to_50"] = boot_tasks({t: p50[t] - p25[t] for t in both}) if both else None
            if mv and mv.get("k_star"):
                kk = f"voting@{mv['k_star']}"
                blk["voting_matched_50"] = point_rows(b50, lambda r, k=kk: float(r[k]) if k in r else None)
                blk["prc_D_prem_matched_50"] = boot_rows(b50, prem_fn("half_all_prc", kk))
                blk["voting_curve_50"] = {c: (point_rows(b50, lambda r, k=f"voting@{c}": float(r[k]) if k in r else None) or [None])[0] for c in mv["columns"]}
            out[lab] = blk
        res["by_source"][src] = out
    for name, ts in cells.items():
        b25, b50 = by_task(r25, ts), by_task(r50, ts)
        if not b50: continue
        p50 = boot_rows(b50, prem_fn("half_all_prc", "voting")); kind, thr = GATE[name]
        ok = None if p50 is None else ((p50[0] >= thr and p50[1] > 0) if kind == "min" else (p50[0] <= thr))
        g = {"tasks_at_50": len(b50), "pools_at_50": sum(len(v) for v in b50.values()),
             "voting_50": point_rows(b50, lambda r: float(r["voting"])), "prc_D_50": point_rows(b50, lambda r: float(r["half_all_prc"])),
             "prc_D_prem_50": p50, "prc_D_prem_25": boot_rows(b25, prem_fn("half_all_prc", "voting")),
             "rule": f"prc_D premium {'>=' if kind == 'min' else '<='} {thr:+.2f}" + (" and lower end > 0" if kind == "min" else ""), "passes": ok}
        mv = res["by_source"].get("arc1", {}).get("token_matching")
        if mv and mv.get("k_star"):
            g["prc_D_prem_matched_50 (descriptive)"] = boot_rows(b50, prem_fn("half_all_prc", f"voting@{mv['k_star']}"))
        res["gate"][name] = g
    if len(res["gate"]) == 2:
        res["gate"]["verdict"] = ("PROCEED: evolution at 50 on the same cells" if all(res["gate"][c]["passes"] for c in CELLS)
                                  else "STOP: re-select cells from the 50-agent map and register again before any evolution")
    op = path(a.out); op.parent.mkdir(parents=True, exist_ok=True); op.write_text(json.dumps(res, indent=1))
    f = lambda v: "  -  " if not v else f"{v[0]:+.3f} [{v[1]:+.2f}, {v[2]:+.2f}]"
    g0 = lambda v: " - " if not v else f"{v[0]:.3f}"
    print(f"pools at 50: {res['pools50']} on {res['tasks50']} tasks")
    for src, out in res["by_source"].items():
        print(f"== {src}  token matching: {out.get('token_matching')}")
        for lab, b in out.items():
            if lab == "token_matching": continue
            print(f"  {lab:>20} n={b['tasks']:>3} solo {b['mean_solo']:.2f} | voting 10/25/50 {g0(b['voting_10'])} {g0(b['voting_25'])} {g0(b['voting_50'])} | "
                  f"prc_D prem 25 {f(b.get('prc_D_prem_25'))} 50 {f(b.get('prc_D_prem_50'))} growth {f(b.get('prc_D_growth_25_to_50'))} | matched {f(b.get('prc_D_prem_matched_50'))}")
    for name, g in res["gate"].items():
        print(f"GATE {name}: {g}" if name == "verdict" else f"GATE {name}: prem50 {f(g['prc_D_prem_50'])} (25: {f(g['prc_D_prem_25'])}) rule {g['rule']} -> {g['passes']}")


if __name__ == "__main__":
    main()
