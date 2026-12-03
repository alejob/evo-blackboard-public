"""A22 analysis (registration: docs/exploratory_a22_devils_advocate_2026-10-03.md; fake-tested before any live call).

Arms on the same boards (part 1, A17's planted boards) and pools (part 2, A10's curve):
  DA      A22: 1 devil's advocate + 4 deciders (always on)
  DAtrig  the triggered advocate: DA where 3 or more of the 5 posted answers agree, the plain board elsewhere
  G0      the plain board, 5 deliberators (A17; A10)      G0(4): every 4 of G0's 5 deliberators (plurality, averaged)
  S0      A18's refuters (2 + 3 deciders)                  S1: A19's coders with the tool (2 + 3 deciders)
Consensus: how many of the 5 posted answers give the leading answer (the grid posted most often; ties to the lowest
board slot; unreadable proposals abstain), and whether the leading answer is correct.
Task-clustered bootstrap as A18 and A19 (tasks resampled; a task keeps all its boards), 10,000 draws, seed 20261003;
ARC-AGI-1 and ARC-AGI-2 never pooled. Every estimate is [point, 2.5%, 97.5%].

Primary (part 1, versions A and C together, ARC-AGI-1, boards where 3 or more posted answers agree on a wrong answer):
DA minus G0 board accuracy; met if the interval lies above 0.
Key estimate: the break-even share of wrong consensus, p* = cost / (cost + gain), where gain = DA - G0 on boards whose
3-or-more consensus is wrong and cost = G0 - DA on boards whose 3-or-more consensus is right (part 1, per benchmark;
both pieces resampled jointly by task). The advocate pays on average where more than p* of such consensuses are wrong.
Compared with the share of wrong consensus on natural boards (the curve; version A).
Secondary (descriptive): DA - G0, DA - G0(4), S0 - G0 and S1 - G0 by consensus (the leader posted by 1-2, 3, 4 or 5 of
5) and the leader's correctness; DAtrig and DA against G0 on version A, version C and the curve (all boards, and A's
k = 1 or 2 slice for comparison with A18 and A19); the drop rate; what the advocate named and what the deciders did.
Usage: analyze_a22.py --planted DIR --curve DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a18.analyze_a18 import A10_CURVE, group, subset_plurality, truths
from scripts.a19.analyze_a19 import boot

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 20261003
ARMS = ("DA", "DAtrig", "G0", "G0_4", "S0", "S1")
BANDS = (("1-2 of 5", 1, 2), ("3 of 5", 3, 3), ("4 of 5", 4, 4), ("5 of 5", 5, 5))


def _p(x: str) -> pathlib.Path:
    return ROOT / x


def finish(r: dict) -> dict:
    r["DA"] = float(r["DA_row"]["board_correct"])
    r["DAtrig"] = r["DA"] if r["lead_count"] >= 3 else r["G0"]
    return r


def planted_rows(a22_dir: str) -> list[dict]:
    T = truths()
    key = lambda r: (r["version"], r["problem_id"], r["k"], r["board"])  # noqa: E731
    a17 = {key(r): r for r in map(json.loads, open(_p("docs/a17_data/rows.jsonl")))}
    a18 = {key(r): r for r in map(json.loads, open(_p("docs/a18_data/planted_rows.jsonl")))}
    a19 = {key(r): r for r in map(json.loads, open(_p("docs/a19_data/planted_rows.jsonl")))}
    grids: dict = {}
    for line in open(_p("runs/a17/planted/calls.jsonl")):
        c = json.loads(line)
        if not c.get("is_retry_source"):
            grids.setdefault((c["phase"][-1], c["problem_id"], c["k"], c["board"]), {})[c["slot"]] = c.get("grid")
    out = []
    for r in map(json.loads, open(_p(a22_dir) / "rows.jsonl")):
        k = key(r)
        if any(x[k]["posted_exact"] != r["posted_exact"] for x in (a17, a18, a19)):
            raise SystemExit(f"board {k} differs from A17's, A18's or A19's; refusing to compare")
        out.append(finish({**{f: r[f] for f in ("problem_id", "source", "version", "k", "posted_exact", "vote_correct",
                                                  "lead_count", "lead_correct")}, "DA_row": r["DA"],
                           "G0": float(a17[k]["board_correct"]), "S0": float(a18[k]["board_correct"]),
                           "S1": float(a19[k]["S1"]["board_correct"]),
                           "G0_4": subset_plurality([grids[k][j] for j in range(5)], 4, T[r["problem_id"]])}))
    return out


def curve_rows(a22_dir: str) -> list[dict]:
    T = truths()
    key = lambda r: (r["problem_id"], r["rep"])  # noqa: E731
    a10 = {}
    for f in ("curve_arc1_rows", "curve_arc1_mid_rows", "curve_arc2_rows"):
        for r in map(json.loads, open(ROOT / f"docs/a10_data/curve_rows/{f}.jsonl")):
            a10[key(r)] = r
    a18 = {key(r): r for r in map(json.loads, open(_p("docs/a18_data/curve_rows.jsonl")))}
    a19 = {key(r): r for r in map(json.loads, open(_p("docs/a19_data/curve_rows.jsonl")))}
    plain: dict = {}
    for d in A10_CURVE:
        for line in open(ROOT / d / "calls.jsonl"):
            c = json.loads(line)
            if c.get("phase") == "5+5_all_prc" and not c.get("is_retry_source"):
                plain.setdefault((c["problem_id"], c["rep"]), {})[c["slot"]] = c.get("grid")
    atlas = {t["problem_id"]: t["solo"] for v in json.load(open(ROOT / "docs/a10_data/a10_task_atlas.json")).values() for t in v["tasks"]}
    out = []
    for r in map(json.loads, open(_p(a22_dir) / "rows.jsonl")):
        k = key(r)
        if a18[k]["posted_exact"] != r["posted_exact"] or a19[k]["posted_exact"] != r["posted_exact"]:
            raise SystemExit(f"pool {k} differs from A18's or A19's; refusing to compare")
        out.append(finish({**{f: r[f] for f in ("problem_id", "source", "posted_exact", "vote_correct", "lead_count",
                                                  "lead_correct")}, "DA_row": r["DA"],
                           "G0": float(a10[k]["5+5_all_prc"]), "voting10": float(a10[k]["pure_sampling_10"]),
                           "S0": float(a18[k]["divided_correct"]), "S1": float(a19[k]["S1"]["board_correct"]),
                           "G0_4": subset_plurality([plain[k][j] for j in range(5)], 4, T[r["problem_id"]]),
                           "solo": atlas[r["problem_id"]]}))
    return out


def diff(R, x, y):
    return boot(group(R, lambda r: r[x] - r[y])) if R else None


def acc(R, x):
    return boot(group(R, lambda r: r[x])) if R else None


def by_consensus(R: list[dict]) -> dict:
    out = {}
    for right in (True, False):
        for lab, lo, hi in BANDS:
            S = [r for r in R if r["lead_correct"] == right and lo <= r["lead_count"] <= hi]
            if S:
                out[f"leader {'right' if right else 'wrong'}, {lab}"] = {
                    "boards": len(S), "tasks": len({r["problem_id"] for r in S}), "G0": acc(S, "G0"), "DA": acc(S, "DA"),
                    "DA-G0": diff(S, "DA", "G0"), "DA-G0(4)": diff(S, "DA", "G0_4"), "S0-G0": diff(S, "S0", "G0"),
                    "S1-G0": diff(S, "S1", "G0")}
    return out


def break_even(R: list[dict]) -> dict:
    """p* = cost / (cost + gain) on boards where 3 or more posted answers agree; tasks resampled jointly."""
    S = [r for r in R if r["lead_count"] >= 3]
    tasks = sorted({r["problem_id"] for r in S})
    per = {t: ([r["DA"] - r["G0"] for r in S if r["problem_id"] == t and not r["lead_correct"]],
               [r["G0"] - r["DA"] for r in S if r["problem_id"] == t and r["lead_correct"]]) for t in tasks}

    def pstar(sample):
        g = [x for t in sample for x in per[t][0]]; c = [x for t in sample for x in per[t][1]]
        if not g or not c:
            return None
        gain, cost = sum(g) / len(g), sum(c) / len(c)
        if gain <= 0:
            return 1.0          # the advocate never pays
        if cost <= 0:
            return 0.0          # the advocate always pays
        return cost / (cost + gain)
    point = pstar(tasks)
    rng = random.Random(SEED); draws = []
    for _ in range(10000):
        v = pstar([rng.choice(tasks) for _ in tasks])
        if v is not None:
            draws.append(v)
    draws.sort()
    q = lambda f: round(draws[int(f * (len(draws) - 1))], 4) if draws else None  # noqa: E731
    return {"boards": len(S), "gain_DA-G0_if_wrong": diff([r for r in S if not r["lead_correct"]], "DA", "G0"),
            "cost_G0-DA_if_right": diff([r for r in S if r["lead_correct"]], "G0", "DA"),
            "p_star": [None if point is None else round(point, 4), q(.025), q(.975)]}


def wrong_share(R: list[dict]) -> dict:
    out = {}
    for thr in (3, 4):
        S = [r for r in R if r["lead_count"] >= thr]
        out[f"{thr}+ of 5 agree"] = {"boards": len(S), "leader_wrong": sum(1 for r in S if not r["lead_correct"]),
                                     "share_wrong": round(sum(1 for r in S if not r["lead_correct"]) / len(S), 3) if S else None}
    return out


def arms_block(R: list[dict]) -> dict:
    return {"boards": len(R), "tasks": len({r["problem_id"] for r in R}),
            "accuracy": {a: acc(R, a) for a in ARMS},
            "contrasts": {"DAtrig-G0": diff(R, "DAtrig", "G0"), "DA-G0": diff(R, "DA", "G0"), "DA-G0(4)": diff(R, "DA", "G0_4"),
                          "DAtrig-S0": diff(R, "DAtrig", "S0"), "DAtrig-S1": diff(R, "DAtrig", "S1")}}


def drop_rates(R: list[dict]) -> dict:
    L = [r for r in R if r["vote_correct"]]
    return {"boards": len(L), **{a: boot(group(L, lambda r, a=a: 1 - r[a])) for a in ("DA", "DAtrig", "G0", "S0", "S1")}}


def advocate_diagnostics(R: list[dict]) -> dict:
    named = [r for r in R if r["DA_row"]["alternative_slot"] is not None]
    lead3 = [r for r in R if r["lead_count"] >= 3]
    return {"boards": len(R), "advocate_failed_or_unreadable": sum(1 for r in R if r["DA_row"]["advocate_failed"] or r["DA_row"]["advocate_unreadable"]),
            "named_an_alternative": len(named),
            "alternative_correct": sum(1 for r in named if r["DA_row"]["alternative_correct"]),
            "named_alternative_when_leader_right": sum(1 for r in lead3 if r["lead_correct"] and r["DA_row"]["alternative_slot"] is not None),
            "lead3_leader_right": sum(1 for r in lead3 if r["lead_correct"]),
            "named_correct_alternative_when_leader_wrong": sum(1 for r in lead3 if not r["lead_correct"] and r["DA_row"]["alternative_correct"]),
            "lead3_leader_wrong": sum(1 for r in lead3 if not r["lead_correct"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", required=True); ap.add_argument("--curve", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    P, C = planted_rows(a.planted), curve_rows(a.curve)
    res = {"note": __doc__.split("\n")[0], "bootstrap": {"draws": 10000, "seed": SEED}, "planted": {}, "curve": {}}
    for src in ("arc1", "arc2"):
        R = [r for r in P if r["source"] == src]
        res["planted"][src] = {"by_consensus": by_consensus(R), "break_even": break_even(R),
                               "version_A": arms_block([r for r in R if r["version"] == "A"]),
                               "version_A_k1_k2": arms_block([r for r in R if r["version"] == "A" and r["k"] in (1, 2)]),
                               "version_C": arms_block([r for r in R if r["version"] == "C"]),
                               "wrong_consensus_share_version_A": wrong_share([r for r in R if r["version"] == "A"]),
                               "drop_rate_version_A": drop_rates([r for r in R if r["version"] == "A"]),
                               "advocate": advocate_diagnostics(R)}
        Q = [r for r in C if r["source"] == src]
        res["curve"][src] = {"by_consensus": by_consensus(Q), "all": arms_block(Q),
                             "middle_band": arms_block([r for r in Q if .05 <= r["solo"] < .5001]),
                             "wrong_consensus_share": wrong_share(Q), "drop_rate": drop_rates(Q), "advocate": advocate_diagnostics(Q)}
        for blk in (res["curve"][src]["all"], res["curve"][src]["middle_band"]):
            S = Q if blk is res["curve"][src]["all"] else [r for r in Q if .05 <= r["solo"] < .5001]
            blk["accuracy"]["voting10"] = acc(S, "voting10")
            blk["contrasts"]["DAtrig-voting10"] = diff(S, "DAtrig", "voting10")
    g = res["planted"]["arc1"]["by_consensus"]
    wrong = [r for r in P if r["source"] == "arc1" and r["lead_count"] >= 3 and not r["lead_correct"]]
    est = diff(wrong, "DA", "G0")
    res["primary"] = {"rule": "part 1 (versions A and C), ARC-AGI-1, 3 or more posted answers agree on a wrong answer: DA minus G0; met if the interval lies above 0",
                      "boards": len(wrong), "estimate": est, "met": bool(est and est[1] > 0)}
    txt = json.dumps(res, indent=1)
    if a.out:
        _p(a.out).write_text(txt)
    print(txt[:2500])


if __name__ == "__main__":
    main()
