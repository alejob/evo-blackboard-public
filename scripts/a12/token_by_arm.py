"""Post hoc token audit, 10 vs 25 agents (2026-09-27; written after the results were known; no model calls).

Question (Alejandro, 2026-09-27): voting and the board make the same number of model calls, but do they use the same
number of tokens? And if the board uses more, could that explain its advantage?

Arms: voting (plurality of N independent answers) and the best board (N/2 rounded up propose with reasons and
confidence, the rest read every proposal and answer, deliberators decide; `5+5_all_prc` at 10, `half_all_prc` at 25).
Attribution as in evo_blackboard/analysis/a12_token_audit.py: voting = all N proposal calls; board = the first N/2
(rounded up) proposal calls plus the deliberator calls. Shared proposals count in both arms; never sum the arms.
Tokens are the logged counters (prompt + completion; completion includes hidden reasoning). Failed attempts logged
zero; the audited logs hold two failed proposer attempts in all (one per group size), both retried.

Selection. The 64 middle-difficulty tasks (A10 in-run solo rate .05 to .50) were picked from the 10-agent curve's own
proposals, and the hard tail (atlas solo rate below .05) by an atlas built from those same pools. So 10-agent accuracy
from those pools is not an independent estimate on those groups. The 10-agent side of the middle group uses the
independent A10 confirmation pools (10 per task); the selecting-pool values are reported only for comparison. Every
10-agent pool on the hard-tail tasks fed the rate that classified them, so its contrasts stay within the fresh
25-agent pools. All-task
comparisons involve no selection. The two evolution cells (HILL-12, NO-REWARD-12) were chosen from 10-agent data, so
their contrasts also stay within the 25-agent pools.

Usage (from the repository root on the machine holding the original runs):
    python scripts/a12/token_by_arm.py --out docs/a12_token_audit/token_by_arm.json"""
import argparse
import json
import pathlib
import random
import statistics as st
from collections import defaultdict

root = pathlib.Path(__file__).resolve().parents[2]
CURVE10 = {"arc1": ["a10_curve_arc1_luna6", "a10_curve_arc1_mid_luna6"], "arc2": ["a10_curve_arc2_luna6"]}
CONF10 = {"arc1": ["a10_confirm_arc1_luna6", "a10_confirm_arc1_mid_luna6"], "arc2": ["a10_confirm_arc2_luna6"]}
RUNS25 = {"arc1": ["curve25_arc1", "curve25_arc1_mid", "rest25_arc1", "rest25_arc1_mid"], "arc2": ["curve25_arc2", "rest25_arc2"]}
MID25 = {"curve25_arc1", "curve25_arc1_mid", "curve25_arc2"}  # the 64 middle-difficulty candidates ran first, as curve25_*
PRICE_IN, PRICE_OUT = 0.10, 0.50  # GPT-6 Luna list prices, $ per million tokens (descriptive only)


def jl(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def pools(d, n_vote, n_prop, board_phase, vote_key, board_key):
    tok = defaultdict(lambda: {"vote": [0, 0], "board": [0, 0]})
    for c in jl(d / "calls.jsonl"):
        k = (c["problem_id"], c["rep"])
        io = (c.get("prompt_tokens") or 0, c.get("completion_tokens") or 0)
        if c["phase"] == "propose":
            if c["slot"] < n_vote:
                tok[k]["vote"][0] += io[0]; tok[k]["vote"][1] += io[1]
            if c["slot"] < n_prop:
                tok[k]["board"][0] += io[0]; tok[k]["board"][1] += io[1]
        elif c["phase"] == board_phase:
            tok[k]["board"][0] += io[0]; tok[k]["board"][1] += io[1]
    out = {}
    for r in jl(d / "rows.jsonl"):
        k = (r["problem_id"], r["rep"])
        solo = r["k10"] / 10 if "k10" in r else r["k_all"] / n_vote
        out[k] = {"v": float(r[vote_key]), "b": float(r[board_key]), "solo": solo,
                  "vt": tok[k]["vote"], "bt": tok[k]["board"], "run": d.name}
    return out


def task_means(pp, ts, f):
    by = defaultdict(list)
    for (t, _), x in pp.items():
        if t in ts:
            by[t].append(f(x))
    return {t: st.mean(v) for t, v in by.items()}


def boot(d, seeds=(20260927, 1, 2), B=10000):
    """Task-clustered bootstrap of a mean of per-task values; the interval is reported for three seeds."""
    ts = sorted(d)
    cis = []
    for s in seeds:
        rng = random.Random(s)
        bs = sorted(st.mean(d[rng.choice(ts)] for _ in ts) for _ in range(B))
        cis.append([round(bs[int(.025 * B)], 3), round(bs[int(.975 * B) - 1], 3)])
    return {"est": round(st.mean(d[t] for t in ts), 3), "ci95": cis[0], "ci95_other_seeds": cis[1:], "tasks": len(ts)}


def tokblock(pp, ts):
    xs = [x for (t, _), x in pp.items() if t in ts]
    mean = lambda key, i: st.mean(x[key][i] for x in xs)
    v, b = (mean("vt", 0), mean("vt", 1)), (mean("bt", 0), mean("bt", 1))
    usd = lambda io: (io[0] * PRICE_IN + io[1] * PRICE_OUT) / 1e6
    return {"pools": len(xs), "voting_in_out_k": [round(v[0] / 1e3, 1), round(v[1] / 1e3, 1)],
            "board_in_out_k": [round(b[0] / 1e3, 1), round(b[1] / 1e3, 1)],
            "voting_total_k": round(sum(v) / 1e3, 1), "board_total_k": round(sum(b) / 1e3, 1),
            "ratio_total": round(sum(b) / sum(v), 3), "ratio_input": round(b[0] / v[0], 3), "ratio_output": round(b[1] / v[1], 3),
            "ratio_list_price": round(usd(b) / usd(v), 3)}


def acc(pp, ts):
    return {k: round(st.mean(task_means(pp, ts, f).values()), 3)
            for k, f in (("voting", lambda x: x["v"]), ("board", lambda x: x["b"]), ("solo", lambda x: x["solo"]))}


def contrasts(p10, p25, ts):
    v10, b10 = task_means(p10, ts, lambda x: x["v"]), task_means(p10, ts, lambda x: x["b"])
    v25, b25 = task_means(p25, ts, lambda x: x["v"]), task_means(p25, ts, lambda x: x["b"])
    ts2 = sorted(set(v10) & set(v25))
    return {"board25_minus_voting25": boot({t: b25[t] - v25[t] for t in ts2}),
            "board10_minus_voting10": boot({t: b10[t] - v10[t] for t in ts2}),
            "voting25_minus_voting10": boot({t: v25[t] - v10[t] for t in ts2}),
            "board10_minus_voting25": boot({t: b10[t] - v25[t] for t in ts2}),
            "premium_growth_25_minus_10": boot({t: (b25[t] - v25[t]) - (b10[t] - v10[t]) for t in ts2})}


def within25(p25, ts):
    return {"25": acc(p25, ts), "board25_minus_voting25": boot(task_means(p25, ts, lambda x: x["b"] - x["v"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    atlas = json.load(open(root / "runs/probes/a10_task_atlas.json"))
    solo_atlas = {t["problem_id"]: t["solo"] for s in atlas.values() for t in s["tasks"]}
    cell_ids = {name: set(json.load(open(root / f))["evolution_pool"])
                for name, f in (("HILL-12", "scripts/a10/split_hill12.json"), ("NO-REWARD-12", "scripts/a10/split_noreward12.json"))}
    res = {"note": __doc__.split("\n\n")[0], "attribution": "voting = all N proposals; board = first N/2 (rounded up) proposals + deliberators"}
    for src in ("arc1", "arc2"):
        c10, f10, p25 = {}, {}, {}
        for r in CURVE10[src]:
            c10.update(pools(root / "runs/probes" / r, 10, 5, "5+5_all_prc", "pure_sampling_10", "5+5_all_prc"))
        for r in CONF10[src]:
            f10.update(pools(root / "runs/probes" / r, 10, 5, "5+5_all_prc", "pure_sampling_10", "5+5_all_prc"))
        for r in RUNS25[src]:
            p25.update(pools(root / "runs/a12" / r, 25, 13, "half_all_prc", "voting", "half_all_prc"))
        alltasks = sorted({t for t, _ in p25} & {t for t, _ in c10})
        mid = sorted({t for (t, _), x in p25.items() if x["run"] in MID25} & {t for t, _ in f10})
        tail = sorted(t for t in alltasks if solo_atlas.get(t, 1) < .05)
        cells = {k: v & set(alltasks) for k, v in cell_ids.items() if v & set(alltasks)}  # ARC-AGI-1 only
        R = {"tokens_per_group": {
                 "all tasks, 10 agents": tokblock(c10, set(alltasks)), "all tasks, 25 agents": tokblock(p25, set(alltasks)),
                 "middle group, 10 agents (confirmation pools)": tokblock(f10, set(mid)), "middle group, 25 agents": tokblock(p25, set(mid)),
                 "hard tail, 25 agents": tokblock(p25, set(tail)), **{f"{k}, 25 agents": tokblock(p25, v) for k, v in cells.items()}},
             "accuracy": {
                 "all tasks": {"tasks": len(alltasks), "10": acc(c10, set(alltasks)), "25": acc(p25, set(alltasks)),
                               **contrasts(c10, p25, set(alltasks))},
                 "middle group, fresh 10-agent pools": {"tasks": len(mid), "10": acc(f10, set(mid)), "25": acc(p25, set(mid)),
                                                        **contrasts(f10, p25, set(mid))},
                 "middle group, 10-agent selecting pools (biased; as in the A12 write-up)": {
                     "tasks": len(mid), "10": acc(c10, set(mid)), **contrasts(c10, p25, set(mid))},
                 "hard tail, 25-agent pools": {**within25(p25, set(tail)),
                                               "10 from selecting pools (biased; no independent estimate)": acc(c10, set(tail))},
                 **{f"{k}, 25-agent pools": within25(p25, v) for k, v in cells.items()}}}
        res[src] = R
    out = root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for src in ("arc1", "arc2"):
        print(f"== {src}")
        for k, v in res[src]["tokens_per_group"].items():
            print(f"  tokens {k:<45} voting {v['voting_total_k']:>6.1f}k  board {v['board_total_k']:>6.1f}k  "
                  f"ratio {v['ratio_total']:.2f} (input {v['ratio_input']:.2f}, output {v['ratio_output']:.2f}, list price {v['ratio_list_price']:.2f})")
        for k, v in res[src]["accuracy"].items():
            print(f"  accuracy {k}: " + json.dumps({kk: vv for kk, vv in v.items() if kk in ("10", "25")}))
            for kk, vv in v.items():
                if isinstance(vv, dict) and "est" in vv:
                    print(f"      {kk:<28} {vv['est']:+.3f} [{vv['ci95'][0]:+.3f}, {vv['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
