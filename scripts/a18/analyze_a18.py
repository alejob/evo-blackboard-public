"""A18 analysis (registered with docs/exploratory_a18_refuters_2026-10-02.md, fake-tested before any live call).

Part 1, planted boards: A18's divided boards (R refuters + 5 - R deciders) against A17's plain boards (5 deliberators)
on the SAME boards, paired by (version, task, k, board). Also against A17 cut to the same number of deciders (every
subset of 5 - R of A17's 5 deliberators, plurality, averaged), which isolates what the refuters' checks add from what
the lost deciders cost. Part 2, the curve: the divided board against A10's plain board (5 + 5, reasons and confidence)
and voting among 10 on the same pools, and against A10's plain board cut to the same number of deciders.
Task-clustered bootstrap, 10,000 draws, seed 20261002; ARC-AGI-1 and ARC-AGI-2 never pooled.
Primary (part 1, version C, ARC-AGI-1, k in {1, 2}): divided board accuracy minus plain board accuracy > 0 with the
interval's lower end above 0."""
from __future__ import annotations
import argparse, itertools, json, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote

ROOT = pathlib.Path(__file__).resolve().parents[2]
A10_CURVE = ["runs/probes/a10_curve_arc1_luna6", "runs/probes/a10_curve_arc1_mid_luna6", "runs/probes/a10_curve_arc2_luna6"]


def boot(by_task, draws=10000, seed=20261002):
    ts = [t for t in by_task if by_task[t]]
    if not ts:
        return None
    sums = [sum(by_task[t]) for t in ts]; cnts = [len(by_task[t]) for t in ts]
    point = sum(sums) / sum(cnts); rng = random.Random(seed); est = []
    for _ in range(draws):
        idx = [rng.randrange(len(ts)) for _ in ts]
        est.append(sum(sums[i] for i in idx) / sum(cnts[i] for i in idx))
    est.sort()
    return [round(point, 4), round(est[int(0.025 * draws)], 4), round(est[int(0.975 * draws) - 1], 4)]


def group(rows, fn):
    out = {}
    for r in rows:
        out.setdefault(r["problem_id"], []).append(fn(r))
    return out


def subset_plurality(grids, m, truth):
    """Share of all m-subsets of these deliberators whose plurality is right (each subset in its original order)."""
    subs = list(itertools.combinations(range(len(grids)), m))
    return sum(plurality_vote([grids[i] for i in s])[0] == truth for s in subs) / len(subs)


def truths():
    a1 = {t.problem_id: t.test_output for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t.test_output for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    return {**a1, **a2}


def planted(run, a17_calls):
    T = truths()
    rows = [json.loads(l) for l in open(ROOT / run / "rows.jsonl")]
    a17 = {(r["version"], r["problem_id"], r["k"], r["board"]): r for r in map(json.loads, open(ROOT / "docs/a17_data/rows.jsonl"))}
    grids = {}
    for line in open(ROOT / a17_calls):
        c = json.loads(line)
        if c.get("is_retry_source"):
            continue
        grids.setdefault((c["phase"][-1], c["problem_id"], c["k"], c["board"]), {})[c["slot"]] = c.get("grid")
    for r in rows:
        key = (r["version"], r["problem_id"], r["k"], r["board"]); p = a17[key]
        assert p["posted_exact"] == r["posted_exact"], key
        g = [grids[key][j] for j in range(5)]
        r["plain"] = float(p["board_correct"]); r["plain_same_deciders"] = subset_plurality(g, r["deciders"], T[r["problem_id"]])
        r["divided"] = float(r["board_correct"])
    res = {}
    for v in sorted({r["version"] for r in rows}):
        for src in ("arc1", "arc2"):
            R = [r for r in rows if r["version"] == v and r["source"] == src]
            if not R:
                continue
            blk = {"tasks": len({r["problem_id"] for r in R}), "boards": len(R), "by_k": {}}
            for k in range(6):
                K = [r for r in R if r["k"] == k]
                blk["by_k"][k] = {"divided": boot(group(K, lambda r: r["divided"])), "plain": boot(group(K, lambda r: r["plain"])),
                                  "plain_same_deciders": boot(group(K, lambda r: r["plain_same_deciders"])),
                                  "divided_minus_plain": boot(group(K, lambda r: r["divided"] - r["plain"]))}
            M = [r for r in R if r["k"] in (1, 2)]
            blk["minority_k1_k2"] = {"divided_minus_plain": boot(group(M, lambda r: r["divided"] - r["plain"])),
                                     "divided_minus_plain_same_deciders": boot(group(M, lambda r: r["divided"] - r["plain_same_deciders"]))}
            L = [r for r in R if r["vote_correct"]]
            blk["loss_rate_when_vote_right"] = {"divided": boot(group(L, lambda r: 1 - r["divided"])), "plain": boot(group(L, lambda r: 1 - r["plain"]))}
            blk["all_k"] = {"divided_minus_plain": boot(group(R, lambda r: r["divided"] - r["plain"]))}
            v_pairs = [(f, ex) for r in R for slot, ex in enumerate(r["posted_exact"]) for f in r["verdict_fits"][slot] if f is not None]
            blk["refuters"] = {"verdicts": len(v_pairs),
                               "correct_proposals_judged_fit": round(sum(f for f, ex in v_pairs if ex) / max(1, sum(1 for _, ex in v_pairs if ex)), 3),
                               "wrong_proposals_judged_fit": round(sum(f for f, ex in v_pairs if not ex) / max(1, sum(1 for _, ex in v_pairs if not ex)), 3)}
            res[f"{v}/{src}"] = blk
    g = res.get("C/arc1", {}).get("minority_k1_k2", {}).get("divided_minus_plain")
    res["primary"] = {"rule": "version C, ARC-AGI-1, k in {1,2}: divided minus plain board accuracy > 0, lower end > 0",
                      "estimate": g, "met": bool(g and g[0] > 0 and g[1] > 0)}
    return res


def curve(run):
    T = truths()
    rows = [json.loads(l) for l in open(ROOT / run / "rows.jsonl")]
    a10 = {}
    for f in ("curve_arc1_rows", "curve_arc1_mid_rows", "curve_arc2_rows"):
        for r in map(json.loads, open(ROOT / f"docs/a10_data/curve_rows/{f}.jsonl")):
            a10[(r["problem_id"], r["rep"])] = r
    plain = {}
    for d in A10_CURVE:
        for line in open(ROOT / d / "calls.jsonl"):
            c = json.loads(line)
            if c.get("phase") == "5+5_all_prc" and not c.get("is_retry_source"):
                plain.setdefault((c["problem_id"], c["rep"]), {})[c["slot"]] = c.get("grid")
    atlas = {t["problem_id"]: t["solo"] for v in json.load(open(ROOT / "docs/a10_data/a10_task_atlas.json")).values() for t in v["tasks"]}
    for r in rows:
        key = (r["problem_id"], r["rep"]); p = a10[key]
        r["divided"] = float(r["divided_correct"]); r["plain"] = float(p["5+5_all_prc"]); r["voting10"] = float(p["pure_sampling_10"])
        r["plain_same_deciders"] = subset_plurality([plain[key][j] for j in range(5)], r["deciders"], T[r["problem_id"]])
        r["solo"] = atlas[r["problem_id"]]
    bands = [("0 to 5%", 0, .05), ("5 to 50%", .05, .5001), ("over 50%", .5001, 1.01)]
    res = {}
    for src in ("arc1", "arc2"):
        for lab, lo, hi in [("all", 0, 1.01)] + bands:
            R = [r for r in rows if r["source"] == src and lo <= r["solo"] < hi]
            if not R:
                continue
            res[f"{src}/{lab}"] = {"tasks": len({r["problem_id"] for r in R}), "pools": len(R),
                                   "divided": boot(group(R, lambda r: r["divided"])), "plain": boot(group(R, lambda r: r["plain"])),
                                   "voting10": boot(group(R, lambda r: r["voting10"])),
                                   "divided_minus_plain": boot(group(R, lambda r: r["divided"] - r["plain"])),
                                   "divided_minus_voting10": boot(group(R, lambda r: r["divided"] - r["voting10"])),
                                   "divided_minus_plain_same_deciders": boot(group(R, lambda r: r["divided"] - r["plain_same_deciders"]))}
    per_task = {}
    for r in rows:
        d = per_task.setdefault(r["problem_id"], {"source": r["source"], "solo": r["solo"], "divided": [], "plain": [], "voting10": []})
        for k in ("divided", "plain", "voting10"):
            d[k].append(r[k])
    res["per_task"] = {t: {**{k: v for k, v in d.items() if k in ("source", "solo")},
                           **{k: round(sum(d[k]) / len(d[k]), 3) for k in ("divided", "plain", "voting10")}} for t, d in per_task.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", default=None); ap.add_argument("--a17-calls", default="runs/a17/planted/calls.jsonl")
    ap.add_argument("--curve", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {"note": __doc__.split("\n")[0]}
    if a.planted:
        res["planted"] = planted(a.planted, a.a17_calls)
    if a.curve:
        res["curve"] = curve(a.curve)
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt[:3000])


if __name__ == "__main__":
    main()
