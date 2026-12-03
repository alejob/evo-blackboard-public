"""A26 analysis (registration: docs/exploratory_a26_supervisor_2026-10-05.md; fake-tested before any live call).

Unit: one advocate case (planted: 1,060 ARC-AGI-1 consensus boards x 3 draws; natural: A25's 661 boards). For each case,
"supervisor" is the supervisor board's outcome (the banked advocate outcome where the case passed; the new deciders'
plurality where it was withheld), "advocate" the banked advocate board's and "plain" the banked plain board's. Task-
clustered bootstrap (tasks resampled, a task keeps all its cases), 10,000 draws, seed 20261005; every estimate is
[point, 2.5%, 97.5%].

Primary (planted): supervisor minus advocate on cases whose leading answer is RIGHT, the cost the supervisor is meant to
cut; met if the interval lies above 0.
Registered secondaries (planted): supervisor minus advocate where the leader is wrong (the gain it must keep); cost and
gain against the plain board for both boards and the break-even share p* = cost / (cost + gain) for each (A22's rules;
both pieces resampled jointly by task), with the paired difference p*(supervisor) - p*(advocate); the verdicts by the
leader's status; the effect where the case was withheld; tokens. Interpretation fixed now: the layer pays if the primary
is met and p*(supervisor) is below p*(advocate); only then is a third level worth testing.
Natural (secondary): supervisor minus advocate and supervisor minus plain, by environment (trap, reliable) and, on trap
boards, by the leader's status.
Usage: analyze_a26.py --planted DIR [--natural DIR] [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED, B = 20261005, 10000


def _q(draws: list[float], f: float):
    return round(draws[int(f * (len(draws) - 1))], 4) if draws else None


def boot(R: list[dict], f) -> list | None:
    """Mean of f(row) over rows, task-clustered."""
    per: dict = {}
    for r in R:
        per.setdefault(r["problem_id"], []).append(f(r))
    ts = sorted(per)
    if not ts:
        return None
    mean = lambda s: sum(sum(per[t]) for t in s) / sum(len(per[t]) for t in s)  # noqa: E731
    rng = random.Random(SEED)
    draws = sorted(mean([rng.choice(ts) for _ in ts]) for _ in range(B))
    return [round(mean(ts), 4), _q(draws, .025), _q(draws, .975)]


def break_even(R: list[dict]) -> dict:
    """p* = cost / (cost + gain) for the advocate board and the supervisor board, and their paired difference (A22's
    rules: gain <= 0 gives 1.0, cost <= 0 gives 0.0); right- and wrong-leader cases resampled jointly by task."""
    tasks = sorted({r["problem_id"] for r in R})
    per = {t: [r for r in R if r["problem_id"] == t] for t in tasks}

    def pstar(sample, inst):
        g = [r[inst] - r["plain"] for t in sample for r in per[t] if not r["lead_correct"]]
        c = [r["plain"] - r[inst] for t in sample for r in per[t] if r["lead_correct"]]
        if not g or not c:
            return None
        gain, cost = sum(g) / len(g), sum(c) / len(c)
        return 1.0 if gain <= 0 else 0.0 if cost <= 0 else cost / (cost + gain)
    point = {i: pstar(tasks, i) for i in ("advocate", "supervisor")}
    rng = random.Random(SEED)
    d = {"advocate": [], "supervisor": [], "difference": []}
    for _ in range(B):
        s = [rng.choice(tasks) for _ in tasks]
        a, b = pstar(s, "advocate"), pstar(s, "supervisor")
        if a is not None and b is not None:
            d["advocate"].append(a); d["supervisor"].append(b); d["difference"].append(b - a)
    out = {}
    for k, v in d.items():
        v.sort()
        p = (point["supervisor"] - point["advocate"]) if k == "difference" and None not in point.values() else point.get(k)
        out[k] = [None if p is None else round(p, 4), _q(v, .025), _q(v, .975)]
    return out


def verdicts(R: list[dict]) -> dict:
    out = {}
    for name, keep in (("leader_right", lambda r: r["lead_correct"]), ("leader_wrong", lambda r: not r["lead_correct"])):
        S = [r for r in R if keep(r)]
        c: dict = {}
        for r in S:
            c[r["verdict"]] = c.get(r["verdict"], 0) + 1
        out[name] = {"cases": len(S), "verdicts": dict(sorted(c.items())),
                     "share_withheld": round(sum(r["withheld"] for r in S) / max(1, len(S)), 3)}
    return out


def tokens(R: list[dict]) -> dict:
    n = max(1, len(R))
    return {k: round(sum(r["tokens"][role][k] for r in R for role in ("supervisor", "deciders")) / n) for k in ("prompt", "completion")}


def planted(R: list[dict]) -> dict:
    right = [r for r in R if r["lead_correct"]]; wrong = [r for r in R if not r["lead_correct"]]
    W = [r for r in R if r["withheld"]]
    res = {"cases": len(R), "tasks": len({r["problem_id"] for r in R}),
           "primary_supervisor_minus_advocate_leader_right": boot(right, lambda r: r["supervisor"] - r["advocate"]),
           "supervisor_minus_advocate_leader_wrong": boot(wrong, lambda r: r["supervisor"] - r["advocate"]),
           "cost_vs_plain_leader_right": {"advocate": boot(right, lambda r: r["plain"] - r["advocate"]),
                                          "supervisor": boot(right, lambda r: r["plain"] - r["supervisor"])},
           "gain_vs_plain_leader_wrong": {"advocate": boot(wrong, lambda r: r["advocate"] - r["plain"]),
                                          "supervisor": boot(wrong, lambda r: r["supervisor"] - r["plain"])},
           "break_even": break_even(R), "verdicts": verdicts(R),
           "where_withheld": {"leader_right": boot([r for r in W if r["lead_correct"]], lambda r: r["supervisor"] - r["advocate"]),
                              "leader_wrong": boot([r for r in W if not r["lead_correct"]], lambda r: r["supervisor"] - r["advocate"])},
           "tokens_per_case_added": tokens(R)}
    p = res["primary_supervisor_minus_advocate_leader_right"]; be = res["break_even"]
    met = bool(p and p[1] is not None and p[1] > 0)
    lower = None not in (be["supervisor"][0], be["advocate"][0]) and be["supervisor"][0] < be["advocate"][0]
    res["decision"] = {"primary_met": met, "p_star_lower_with_supervisor": lower, "layer_pays": met and lower,
                       "rule": "pays if the primary interval is above 0 and p*(supervisor) < p*(advocate); only then test a third level"}
    return res


def natural(R: list[dict]) -> dict:
    res = {}
    for env in ("trap", "reliable"):
        S = [r for r in R if r["env"] == env]
        blk = {"cases": len(S), "tasks": len({r["problem_id"] for r in S}),
               "supervisor_minus_advocate": boot(S, lambda r: r["supervisor"] - r["advocate"]),
               "supervisor_minus_plain": boot(S, lambda r: r["supervisor"] - r["plain"]),
               "advocate_minus_plain": boot(S, lambda r: r["advocate"] - r["plain"]), "verdicts": verdicts(S),
               "tokens_per_case_added": tokens(S)}
        if env == "trap":
            for name, keep in (("leader_right", lambda r: r["lead_correct"]), ("leader_wrong", lambda r: not r["lead_correct"])):
                blk[f"supervisor_minus_advocate_{name}"] = boot([r for r in S if keep(r)], lambda r: r["supervisor"] - r["advocate"])
        res[env] = blk
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--planted", required=True); ap.add_argument("--natural", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    load = lambda d: [json.loads(l) for l in open(ROOT / d / "rows.jsonl")]  # noqa: E731
    res = {"note": __doc__.split("\n")[0], "planted": planted(load(a.planted))}
    if a.natural:
        res["natural"] = natural(load(a.natural))
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
