"""A19 analysis (draft registration: docs/exploratory_a19_tool_two_by_two_2026-10-03.md; fake-tested before any live call).

The two-by-two, on the same boards (part 1) and pools (part 2):
                 no tool                                        tool (rule runner)
  generalists    G0  plain board, 5 deliberators (A17; A10)     G1  3 generalists: code, box, decide (A19)
  specialists    S0  2 refuters + 3 deciders (A18)              S1  2 coders + 3 deciders (A19)
G0(3): every 3 of G0's 5 deliberators (plurality, averaged), as A18 did. G1(3): G1's board (6 calls). G1(2): every 2 of
G1's 3 generalists (4 calls), so G1(2) and G1(3) bracket S1's 5 calls.
Task-clustered bootstrap, A18's (tasks resampled; a task keeps all its boards), 10,000 draws, seed 20261003; ARC-AGI-1
and ARC-AGI-2 never pooled. Every estimate is [point, 2.5%, 97.5%].

Primary (part 1, version A, ARC-AGI-1, k in {1, 2}): S1 minus G0 board accuracy; met if the interval lies above 0.
Secondary (descriptive): the two-by-two contrasts S1-S0, G1(3)-G0(3), S1-G1(3), S1-G1(2) and the interaction
(S1-S0)-(G1(3)-G0(3)) on that slice, on version C and at k = 0; verdict quality per cell; the drop rate (board wrong
where the vote is right); part 2 by benchmark and solve-rate band; tokens per board per cell.
Gate for a next step (descriptive): on part 2, ARC-AGI-1, all tasks, S1 beats G0 with the interval of S1 - G0 above 0,
and S1 beats G1(3) (point estimate).
Usage: analyze_a19.py [--planted DIR ...] [--curve DIR ...] [--out FILE]   (several DIRs: cells run separately)"""
from __future__ import annotations
import argparse, collections, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a18.analyze_a18 import A10_CURVE, boot as a18_boot, group, subset_plurality, truths

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 20261003
FITS, FAILS, CNV = "FITS", "FAILS", "COULD NOT VERIFY"
CONTRASTS = (("S1-G0", "S1", "G0"), ("S1-S0", "S1", "S0"), ("G1(3)-G0(3)", "G1_3", "G0_3"), ("S1-G1(3)", "S1", "G1_3"),
             ("S1-G1(2)", "S1", "G1_2"), ("G1(3)-G0", "G1_3", "G0"), ("S0-G0", "S0", "G0"))
ARMS = ("S1", "S0", "G0", "G0_3", "G1_3", "G1_2")


def boot(by_task):
    return a18_boot(by_task, seed=SEED)


def _path(p: str) -> pathlib.Path:
    return ROOT / p


def load_rows(dirs: list[str], key) -> list[dict]:
    """Rows of one or more A19 runs, merged by board (cells may have been run separately). Refuses a cell twice."""
    merged: dict = {}
    for d in dirs:
        for r in map(json.loads, open(_path(d) / "rows.jsonl")):
            k = key(r)
            if k in merged:
                for cell in ("S1", "G1"):
                    if cell in r:
                        if cell in merged[k]:
                            raise SystemExit(f"cell {cell} appears twice for {k}")
                        merged[k][cell] = r[cell]
                if merged[k]["posted_exact"] != r["posted_exact"]:
                    raise SystemExit(f"runs disagree on the posted proposals of {k}")
            else:
                merged[k] = dict(r)
    return list(merged.values())


def iter_programs(dirs: list[str]):
    """Program records, streamed (a live part 1 holds about 57,000 of them)."""
    for d in dirs:
        p = _path(d) / "programs.jsonl"
        if p.exists():
            with open(p) as f:
                for line in f:
                    yield json.loads(line)


def arms_of(r: dict) -> dict:
    """Per-board values (0/1, or a share for the subset arms) of every arm present on this row."""
    v = {k: r[k] for k in ("G0", "G0_3", "S0") if r.get(k) is not None}
    if "S1" in r:
        v["S1"] = float(r["S1"]["board_correct"])
    if "G1" in r:
        v["G1_3"] = float(r["G1"]["board_correct"])
        v["G1_2"] = sum(r["G1"]["pairs_correct"]) / len(r["G1"]["pairs_correct"])
    return v


def block(R: list[dict]) -> dict:
    """Accuracy of every arm, the two-by-two contrasts and the interaction, over the rows R."""
    vals = [(r["problem_id"], arms_of(r)) for r in R]
    out = {"tasks": len({p for p, _ in vals}), "boards": len(vals), "accuracy": {}, "contrasts": {}}

    def by_task(fn):
        d: dict = {}
        for p, v in vals:
            x = fn(v)
            if x is not None:
                d.setdefault(p, []).append(x)
        return d

    for arm in ARMS:
        out["accuracy"][arm] = boot(by_task(lambda v, arm=arm: v.get(arm)))
    for name, x, y in CONTRASTS:
        out["contrasts"][name] = boot(by_task(lambda v, x=x, y=y: v[x] - v[y] if x in v and y in v else None))
    out["contrasts"]["interaction"] = boot(by_task(
        lambda v: (v["S1"] - v["S0"]) - (v["G1_3"] - v["G0_3"]) if all(a in v for a in ("S1", "S0", "G1_3", "G0_3")) else None))
    return out


def drop_rates(R: list[dict]) -> dict:
    """Board wrong where the vote on the same posted proposals is right."""
    L = [r for r in R if r["vote_correct"]]
    out = {"boards": len(L)}
    for arm in ARMS:
        d: dict = {}
        for r in L:
            v = arms_of(r).get(arm)
            if v is not None:
                d.setdefault(r["problem_id"], []).append(1 - v)
        out[arm] = boot(d)
    return out


def verdict_quality(R: list[dict]) -> dict:
    """Per cell: verdict rates on correct and on wrong posted proposals, and fidelity (the program reproduced the
    proposal's posted answer), over every (proposal, program) pair."""
    out = {}
    for cell in ("S1", "G1"):
        pairs = [(v, f, ex) for r in R if cell in r for slot, ex in enumerate(r["posted_exact"])
                 for v, f in zip(r[cell]["verdicts"][slot], r[cell]["fidelity"][slot])]
        if not pairs:
            continue
        blk = {"programs": len(pairs)}
        for lab, want in (("correct_proposals", True), ("wrong_proposals", False)):
            P = [(v, f) for v, f, ex in pairs if ex == want]
            n = max(1, len(P))
            blk[lab] = {"n": len(P), **{v: round(sum(1 for x, _ in P if x == v) / n, 3) for v in (FITS, FAILS, CNV)},
                        "fidelity": round(sum(1 for _, f in P if f) / n, 3)}
        out[cell] = blk
    return out


def program_diagnostics(progs) -> dict:
    """Box outcomes per cell, the commonest validator refusals, constant-output programs among FAILS, sizes."""
    acc: dict = {}
    for p in progs:
        a = acc.setdefault(p["cell"], {"programs": 0, "no_program": 0, "status": collections.Counter(),
                                       "reasons": collections.Counter(), "refusals": collections.Counter(), "fails": 0,
                                       "fails_constant": 0, "written": 0, "chars": 0, "seconds": 0.0, "peak": 0.0})
        a["programs"] += 1
        a["no_program"] += not p["code_chars"]
        if p["status"]:
            a["status"][p["status"]] += 1
        a["reasons"][p["reason"] or p["verdict"]] += 1
        for e in p.get("validator_errors") or []:
            a["refusals"][e.split(":")[0] if e.startswith(("unknown name", "import not allowed")) else e] += 1
        if p["verdict"] == FAILS:
            a["fails"] += 1
            a["fails_constant"] += bool(p["constant_output"])
        if p["code_chars"]:
            a["written"] += 1
            a["chars"] += p["code_chars"]
        a["seconds"] += p.get("seconds") or 0.0
        a["peak"] = max(a["peak"], p.get("peak_mb") or 0.0)
    return {cell: {"programs": a["programs"], "no_program": a["no_program"], "box_status": dict(a["status"]),
                   "verdict_reasons": dict(a["reasons"]), "top_validator_refusals": a["refusals"].most_common(12),
                   "fails_from_constant_output": round(a["fails_constant"] / max(1, a["fails"]), 3),
                   "mean_code_chars": round(a["chars"] / max(1, a["written"])),
                   "box_seconds_mean": round(a["seconds"] / max(1, a["programs"]), 3), "peak_mb_max": a["peak"]}
            for cell, a in sorted(acc.items())}


def _tokens_from_calls(path: pathlib.Path, key, keep) -> dict:
    """Total tokens per board from a call log (failed attempts carry none)."""
    out: dict = {}
    if not path.exists():
        return out
    for line in open(path):
        c = json.loads(line)
        if not keep(c):
            continue
        t = out.setdefault(key(c), [0, 0, 0])
        t[0] += c.get("prompt_tokens") or 0
        t[1] += c.get("completion_tokens") or 0
        t[2] += 0 if c.get("is_retry_source") else 1
    return out


def token_table(R: list[dict], external: dict[str, dict], key) -> dict:
    """Mean tokens per board for each cell on these boards (non-proposer calls only; the posted proposals are shared)."""
    out = {}
    for cell in ("S1", "G1"):
        T = [r[cell]["tokens"] for r in R if cell in r]
        if T:
            out[cell] = {"boards": len(T), "prompt": round(sum(t["prompt"] for t in T) / len(T)),
                         "completion": round(sum(t["completion"] for t in T) / len(T)),
                         "total": round(sum(t["prompt"] + t["completion"] for t in T) / len(T)),
                         "calls": round(sum(t["calls"] for t in T) / len(T), 2),
                         "by_role": {role: {"prompt": round(sum(r[cell]["tokens_by_role"][role]["prompt"] for r in R if cell in r) / len(T)),
                                            "completion": round(sum(r[cell]["tokens_by_role"][role]["completion"] for r in R if cell in r) / len(T))}
                                     for role in ("code", "decide")}}
    for cell, table in external.items():
        T = [table[key(r)] for r in R if key(r) in table]
        if T:
            out[cell] = {"boards": len(T), "prompt": round(sum(t[0] for t in T) / len(T)),
                         "completion": round(sum(t[1] for t in T) / len(T)),
                         "total": round(sum(t[0] + t[1] for t in T) / len(T)), "calls": round(sum(t[2] for t in T) / len(T), 2)}
    return out


# ------------------------------------------------------------------------------------------------- part 1 (planted)

def planted(dirs, a17_rows, a17_calls, a18_rows, a18_calls) -> dict:
    T = truths()
    key = lambda r: (r["version"], r["problem_id"], r["k"], r["board"])  # noqa: E731
    rows = load_rows(dirs, key)
    a17 = {key(r): r for r in map(json.loads, open(_path(a17_rows)))}
    a18 = {key(r): r for r in map(json.loads, open(_path(a18_rows)))}
    grids: dict = {}
    for line in open(_path(a17_calls)):
        c = json.loads(line)
        if not c.get("is_retry_source"):
            grids.setdefault((c["phase"][-1], c["problem_id"], c["k"], c["board"]), {})[c["slot"]] = c.get("grid")
    for r in rows:
        k = key(r)
        if a17[k]["posted_exact"] != r["posted_exact"] or a18[k]["posted_exact"] != r["posted_exact"]:
            raise SystemExit(f"board {k} differs from A17's or A18's; refusing to compare")
        r["G0"] = float(a17[k]["board_correct"])
        r["G0_3"] = subset_plurality([grids[k][j] for j in range(5)], 3, T[r["problem_id"]])
        r["S0"] = float(a18[k]["board_correct"])
    res: dict = {"boards": len(rows), "cells_run": sorted({c for r in rows for c in ("S1", "G1") if c in r})}
    tok_key = lambda c: (c["phase"][-1], c["problem_id"], c["k"], c["board"])  # noqa: E731
    external = {"G0": _tokens_from_calls(_path(a17_calls), tok_key, lambda c: True),
                "S0": _tokens_from_calls(_path(a18_calls), tok_key, lambda c: True)}
    for v in sorted({r["version"] for r in rows}):
        for src in ("arc1", "arc2"):
            R = [r for r in rows if r["version"] == v and r["source"] == src]
            if not R:
                continue
            res[f"{v}/{src}"] = {"tasks": len({r["problem_id"] for r in R}), "boards": len(R),
                                 "minority_k1_k2": block([r for r in R if r["k"] in (1, 2)]),
                                 "k0": block([r for r in R if r["k"] == 0]),
                                 "all_k": block(R),
                                 "by_k": {k: block([r for r in R if r["k"] == k])["accuracy"] for k in range(6)},
                                 "drop_rate_when_vote_right": drop_rates(R),
                                 "verdict_quality": verdict_quality(R),
                                 "tokens_per_board": token_table(R, external, key)}
    g = res.get("A/arc1", {}).get("minority_k1_k2", {}).get("contrasts", {}).get("S1-G0")
    res["primary"] = {"rule": "version A, ARC-AGI-1, k in {1,2}: S1 minus G0 board accuracy; met if the 95% interval lies above 0",
                      "estimate": g, "met": bool(g and g[1] > 0)}
    res["programs"] = program_diagnostics(iter_programs(dirs))
    return res


# ---------------------------------------------------------------------------------------------------- part 2 (curve)

def curve(dirs, a18_rows, a18_calls) -> dict:
    T = truths()
    key = lambda r: (r["problem_id"], r["rep"])  # noqa: E731
    rows = load_rows(dirs, key)
    a10 = {}
    for f in ("curve_arc1_rows", "curve_arc1_mid_rows", "curve_arc2_rows"):
        for r in map(json.loads, open(ROOT / f"docs/a10_data/curve_rows/{f}.jsonl")):
            a10[key(r)] = r
    a18 = {key(r): r for r in map(json.loads, open(_path(a18_rows)))}
    plain: dict = {}
    g0_tokens: dict = {}
    prop_tokens: dict = {}
    for d in A10_CURVE:
        for line in open(ROOT / d / "calls.jsonl"):
            c = json.loads(line)
            k = (c["problem_id"], c["rep"])
            if c.get("phase") == "5+5_all_prc":
                if not c.get("is_retry_source"):
                    plain.setdefault(k, {})[c["slot"]] = c.get("grid")
                t = g0_tokens.setdefault(k, [0, 0, 0])
            elif c.get("phase") == "propose" and c["slot"] < 5:
                t = prop_tokens.setdefault(k, [0, 0, 0])
            else:
                continue
            t[0] += c.get("prompt_tokens") or 0
            t[1] += c.get("completion_tokens") or 0
            t[2] += 0 if c.get("is_retry_source") else 1
    atlas = {t["problem_id"]: t["solo"] for v in json.load(open(ROOT / "docs/a10_data/a10_task_atlas.json")).values() for t in v["tasks"]}
    for r in rows:
        k = key(r)
        if a18[k]["posted_exact"] != r["posted_exact"]:
            raise SystemExit(f"pool {k} differs from A18's; refusing to compare")
        r["G0"] = float(a10[k]["5+5_all_prc"])
        r["voting10"] = float(a10[k]["pure_sampling_10"])
        r["G0_3"] = subset_plurality([plain[k][j] for j in range(5)], 3, T[r["problem_id"]])
        r["S0"] = float(a18[k]["divided_correct"])
        r["solo"] = atlas[r["problem_id"]]
    external = {"G0": g0_tokens, "S0": _tokens_from_calls(_path(a18_calls), lambda c: (c["problem_id"], c["rep"]), lambda c: True),
                "proposers_shared": prop_tokens}
    bands = [("all", 0, 1.01), ("0 to 5%", 0, .05), ("5 to 50%", .05, .5001), ("over 50%", .5001, 1.01)]
    res: dict = {"pools": len(rows), "cells_run": sorted({c for r in rows for c in ("S1", "G1") if c in r})}
    for src in ("arc1", "arc2"):
        for lab, lo, hi in bands:
            R = [r for r in rows if r["source"] == src and lo <= r["solo"] < hi]
            if not R:
                continue
            blk = block(R)
            for arm in ("S1", "G1_3"):
                d: dict = {}
                for r in R:
                    v = arms_of(r)
                    if arm in v:
                        d.setdefault(r["problem_id"], []).append(v[arm] - r["voting10"])
                blk["contrasts"][f"{'G1(3)' if arm == 'G1_3' else arm}-voting10"] = boot(d)
            blk["accuracy"]["voting10"] = boot(group(R, lambda r: r["voting10"]))
            if lab == "all":
                blk["verdict_quality"] = verdict_quality(R)
                blk["drop_rate_when_vote_right"] = drop_rates(R)
                blk["tokens_per_pool"] = token_table(R, external, key)
            res[f"{src}/{lab}"] = blk
    g = res.get("arc1/all", {}).get("contrasts", {})
    s1_g0, s1_g13 = g.get("S1-G0"), g.get("S1-G1(3)")
    res["gate"] = {"rule": "part 2, ARC-AGI-1, all tasks: S1 - G0 interval above 0, and S1 - G1(3) point estimate above 0",
                   "S1-G0": s1_g0, "S1-G1(3)": s1_g13,
                   "met": bool(s1_g0 and s1_g0[1] > 0 and s1_g13 and s1_g13[0] > 0)}
    per_task: dict = {}
    for r in rows:
        d = per_task.setdefault(r["problem_id"], {"source": r["source"], "solo": r["solo"], "vals": collections.defaultdict(list)})
        for arm, x in {**arms_of(r), "voting10": r["voting10"]}.items():
            d["vals"][arm].append(x)
    res["per_task"] = {t: {"source": d["source"], "solo": d["solo"], **{a: round(sum(x) / len(x), 3) for a, x in d["vals"].items()}}
                       for t, d in per_task.items()}
    res["programs"] = program_diagnostics(iter_programs(dirs))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", nargs="+", default=None); ap.add_argument("--curve", nargs="+", default=None)
    ap.add_argument("--a17-rows", default="docs/a17_data/rows.jsonl"); ap.add_argument("--a17-calls", default="runs/a17/planted/calls.jsonl")
    ap.add_argument("--a18-planted-rows", default="docs/a18_data/planted_rows.jsonl")
    ap.add_argument("--a18-planted-calls", default="runs/a18/planted/calls.jsonl")
    ap.add_argument("--a18-curve-rows", default="docs/a18_data/curve_rows.jsonl")
    ap.add_argument("--a18-curve-calls", default="runs/a18/curve/calls.jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {"note": __doc__.split("\n")[0], "bootstrap": {"draws": 10000, "seed": SEED}}
    if a.planted:
        res["planted"] = planted(a.planted, a.a17_rows, a.a17_calls, a.a18_planted_rows, a.a18_planted_calls)
    if a.curve:
        res["curve"] = curve(a.curve, a.a18_curve_rows, a.a18_curve_calls)
    txt = json.dumps(res, indent=1)
    if a.out:
        _path(a.out).write_text(txt)
    print(txt[:4000])


if __name__ == "__main__":
    main()
