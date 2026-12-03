"""A21 analysis (registration: docs/exploratory_a21_calibrated_report_2026-10-03.md; fake-tested before any live call).

Arms on the same boards (part 1) and pools (part 2):
  S1cal  A21: A19's specialists' programs and tool reports, deciders redrawn with the calibrated report
  S1     A19: the same programs and reports, A19's report text      S0  A18: 2 refuters + 3 deciders
  G0     A17's plain board (part 1), A10's plain board (part 2)     G0(3), G1(3): as in A19
Task-clustered bootstrap, A19's (tasks resampled; a task keeps all its boards), 10,000 draws, seed 20261003; ARC-AGI-1
and ARC-AGI-2 never pooled. Every estimate is [point, 2.5%, 97.5%].

Primary (part 1, version A, ARC-AGI-1, all boards): S1cal minus S1 board accuracy; met if the interval lies above 0.
Secondary (descriptive):
  - S1cal - S1, S1cal - G0, S1cal - S0, S1cal - G1(3), and S1 - G0 for reference, in every part-1 cell at k = 1 or 2,
    k = 0 and all k; on part 2 by benchmark and A10 solve-rate band, with S1cal - voting10;
  - the drop rate (board wrong where the vote on the same posted proposals is right);
  - board accuracy by what the tool said about the correct answer (some FITS; FAILS but no FITS; only COULD NOT VERIFY),
    S1 and S1cal, part 1, boards with 1 to 4 correct answers posted.
Gate (decision rule): part 2, ARC-AGI-1, all tasks: S1cal - G0 interval above 0.
Usage: analyze_a21.py --planted DIR --curve DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a18.analyze_a18 import A10_CURVE, group, subset_plurality, truths
from scripts.a19.analyze_a19 import arms_of, boot

ROOT = pathlib.Path(__file__).resolve().parents[2]
FITS, FAILS, CNV = "FITS", "FAILS", "COULD NOT VERIFY"
ARMS = ("S1cal", "S1", "S0", "G0", "G0_3", "G1_3")
CONTRASTS = (("S1cal-S1", "S1cal", "S1"), ("S1cal-G0", "S1cal", "G0"), ("S1cal-S0", "S1cal", "S0"),
             ("S1cal-G1(3)", "S1cal", "G1_3"), ("S1-G0", "S1", "G0"))
CLASSES = ("correct has a FITS", "correct: FAILS, no FITS", "correct: only COULD NOT VERIFY")


def _p(x: str) -> pathlib.Path:
    return ROOT / x


def arms(r: dict) -> dict:
    v = arms_of(r)
    if "S1cal" in r:
        v["S1cal"] = float(r["S1cal"]["board_correct"])
    return v


def attach_a21(rows: list[dict], a21_dir: str, key) -> list[dict]:
    """A21's S1cal results joined to A19's rows by board; the posted proposals must agree."""
    a21 = {key(r): r for r in map(json.loads, open(_p(a21_dir) / "rows.jsonl"))}
    out = []
    for r in rows:
        x = a21.get(key(r))
        if x is None:
            continue
        if x["posted_exact"] != r["posted_exact"]:
            raise SystemExit(f"A21 and A19 disagree on the posted proposals of {key(r)}")
        out.append({**r, "S1cal": x["S1cal"]})
    return out


def block(R: list[dict]) -> dict:
    vals = [(r["problem_id"], arms(r)) for r in R]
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
    return out


def drop_rates(R: list[dict]) -> dict:
    L = [r for r in R if r["vote_correct"]]
    out = {"boards": len(L)}
    for arm in ARMS:
        d: dict = {}
        for r in L:
            v = arms(r).get(arm)
            if v is not None:
                d.setdefault(r["problem_id"], []).append(1 - v)
        out[arm] = boot(d)
    return out


def verdict_class(r: dict) -> str:
    """What S1's tool reports (the same in S1 and S1cal) said about the board's correct proposals."""
    cor = [v for slot, ex in enumerate(r["posted_exact"]) if ex for v in r["S1"]["verdicts"][slot]]
    if FITS in cor:
        return CLASSES[0]
    return CLASSES[1] if FAILS in cor else CLASSES[2]


def by_verdict_class(R: list[dict]) -> dict:
    L = [r for r in R if 1 <= sum(r["posted_exact"]) <= 4]
    out = {}
    for c in CLASSES:
        C = [r for r in L if verdict_class(r) == c]
        out[c] = {"boards": len(C), **{arm: boot(group(C, lambda r, arm=arm: arms(r).get(arm))) for arm in ("S1", "S1cal")},
                  "S1cal-S1": boot(group(C, lambda r: arms(r)["S1cal"] - arms(r)["S1"]))}
    return out


def planted(a21_dir: str, a19_rows: str, a17_rows: str, a17_calls: str, a18_rows: str) -> dict:
    T = truths()
    key = lambda r: (r["version"], r["problem_id"], r["k"], r["board"])  # noqa: E731
    a17 = {key(r): r for r in map(json.loads, open(_p(a17_rows)))}
    a18 = {key(r): r for r in map(json.loads, open(_p(a18_rows)))}
    grids: dict = {}
    for line in open(_p(a17_calls)):
        c = json.loads(line)
        if not c.get("is_retry_source"):
            grids.setdefault((c["phase"][-1], c["problem_id"], c["k"], c["board"]), {})[c["slot"]] = c.get("grid")
    rows = []
    for r in map(json.loads, open(_p(a19_rows))):
        k = key(r)
        if a17[k]["posted_exact"] != r["posted_exact"] or a18[k]["posted_exact"] != r["posted_exact"]:
            raise SystemExit(f"board {k} differs from A17's or A18's; refusing to compare")
        rows.append({**r, "G0": float(a17[k]["board_correct"]), "S0": float(a18[k]["board_correct"]),
                     "G0_3": subset_plurality([grids[k][j] for j in range(5)], 3, T[r["problem_id"]])})
    rows = attach_a21(rows, a21_dir, key)
    res: dict = {"boards": len(rows)}
    for v in ("A", "C"):
        for src in ("arc1", "arc2"):
            R = [r for r in rows if r["version"] == v and r["source"] == src]
            if not R:
                continue
            res[f"{v}/{src}"] = {"tasks": len({r["problem_id"] for r in R}), "boards": len(R),
                                 "minority_k1_k2": block([r for r in R if r["k"] in (1, 2)]),
                                 "k0": block([r for r in R if r["k"] == 0]), "all_k": block(R),
                                 "drop_rate_when_vote_right": drop_rates(R), "by_verdict_class": by_verdict_class(R)}
    g = res.get("A/arc1", {}).get("all_k", {}).get("contrasts", {}).get("S1cal-S1")
    res["primary"] = {"rule": "part 1, version A, ARC-AGI-1, all boards: S1cal minus S1 board accuracy; met if the 95% interval lies above 0",
                      "estimate": g, "met": bool(g and g[1] > 0)}
    return res


def curve(a21_dir: str, a19_rows: str, a18_rows: str) -> dict:
    T = truths()
    key = lambda r: (r["problem_id"], r["rep"])  # noqa: E731
    a10 = {}
    for f in ("curve_arc1_rows", "curve_arc1_mid_rows", "curve_arc2_rows"):
        for r in map(json.loads, open(ROOT / f"docs/a10_data/curve_rows/{f}.jsonl")):
            a10[key(r)] = r
    a18 = {key(r): r for r in map(json.loads, open(_p(a18_rows)))}
    plain: dict = {}
    for d in A10_CURVE:
        for line in open(ROOT / d / "calls.jsonl"):
            c = json.loads(line)
            if c.get("phase") == "5+5_all_prc" and not c.get("is_retry_source"):
                plain.setdefault((c["problem_id"], c["rep"]), {})[c["slot"]] = c.get("grid")
    atlas = {t["problem_id"]: t["solo"] for v in json.load(open(ROOT / "docs/a10_data/a10_task_atlas.json")).values() for t in v["tasks"]}
    rows = []
    for r in map(json.loads, open(_p(a19_rows))):
        k = key(r)
        if a18[k]["posted_exact"] != r["posted_exact"]:
            raise SystemExit(f"pool {k} differs from A18's; refusing to compare")
        rows.append({**r, "G0": float(a10[k]["5+5_all_prc"]), "voting10": float(a10[k]["pure_sampling_10"]),
                     "G0_3": subset_plurality([plain[k][j] for j in range(5)], 3, T[r["problem_id"]]),
                     "S0": float(a18[k]["divided_correct"]), "solo": atlas[r["problem_id"]]})
    rows = attach_a21(rows, a21_dir, key)
    bands = [("all", 0, 1.01), ("0 to 5%", 0, .05), ("5 to 50%", .05, .5001), ("over 50%", .5001, 1.01)]
    res: dict = {"pools": len(rows)}
    for src in ("arc1", "arc2"):
        for lab, lo, hi in bands:
            R = [r for r in rows if r["source"] == src and lo <= r["solo"] < hi]
            if not R:
                continue
            blk = block(R)
            for arm in ("S1cal", "S1"):
                blk["contrasts"][f"{arm}-voting10"] = boot(group(R, lambda r, arm=arm: arms(r)[arm] - r["voting10"]))
            blk["accuracy"]["voting10"] = boot(group(R, lambda r: r["voting10"]))
            if lab == "all":
                blk["drop_rate_when_vote_right"] = drop_rates(R)
            res[f"{src}/{lab}"] = blk
    g = res.get("arc1/all", {}).get("contrasts", {}).get("S1cal-G0")
    res["gate"] = {"rule": "part 2, ARC-AGI-1, all tasks: S1cal - G0 interval above 0", "S1cal-G0": g,
                   "met": bool(g and g[1] > 0)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", required=True); ap.add_argument("--curve", required=True)
    ap.add_argument("--a19-planted-rows", default="docs/a19_data/planted_rows.jsonl")
    ap.add_argument("--a19-curve-rows", default="docs/a19_data/curve_rows.jsonl")
    ap.add_argument("--a17-rows", default="docs/a17_data/rows.jsonl"); ap.add_argument("--a17-calls", default="runs/a17/planted/calls.jsonl")
    ap.add_argument("--a18-planted-rows", default="docs/a18_data/planted_rows.jsonl")
    ap.add_argument("--a18-curve-rows", default="docs/a18_data/curve_rows.jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {"note": __doc__.split("\n")[0], "bootstrap": {"draws": 10000, "seed": 20261003},
           "planted": planted(a.planted, a.a19_planted_rows, a.a17_rows, a.a17_calls, a.a18_planted_rows),
           "curve": curve(a.curve, a.a19_curve_rows, a.a18_curve_rows)}
    txt = json.dumps(res, indent=1)
    if a.out:
        _p(a.out).write_text(txt)
    print(txt[:3000])


if __name__ == "__main__":
    main()
