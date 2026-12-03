"""A31 analysis (registration: docs/exploratory_a31_paranoid_supervisor_2026-10-09.md; fake-tested before any live call).

For each stance (strict, doubting), A26's analysis unchanged (scripts/a26/analyze_a26.py: the primary, the cost and gain
against the plain board, the break-even share p* and the decision rule), and then the question A31 adds: does a stance
change WHICH objections the supervisor believes, or only HOW MANY?

  three supervisors   for doubting, A26's and strict: the share of cases withheld and the board's accuracy, by whether
                      the leading answer is right
  against A26         each stance's board minus A26's supervisor board on the same cases, by the leader's status
  separation          harmful cases: the leader is right, the plain board is right and the advocate board is wrong;
                      helpful cases: the leader is wrong, the plain board is wrong and the advocate board is right.
                      separation = share of harmful cases withheld minus share of helpful cases withheld. A supervisor
                      with a different blind spot has a higher separation than A26's; one with a different threshold
                      moves both shares together and leaves it where it was.

Task-clustered bootstrap (tasks resampled, a task keeps all its cases), 10,000 draws, seed 20261009; estimates are
[point, 2.5%, 97.5%]. PRIMARY (planted, strict): A26's primary, the strict supervisor's board minus the advocate board
on cases whose leader is right, with the interval above 0; the layer pays only if p*(supervisor) < p*(advocate) as well.
KEY SECONDARY: separation(stance) minus separation(A26) above 0 with the interval above 0, for either stance.
Usage: analyze_a31.py --runs runs/a31 [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a26 import analyze_a26

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED, B = 20261009, 10000
STANCES = ("doubting", "strict")


def _ci(point, draws):
    draws = sorted(d for d in draws if d is not None)
    q = lambda f: round(draws[int(f * (len(draws) - 1))], 4) if draws else None  # noqa: E731
    return [None if point is None else round(point, 4), q(.025), q(.975)]


def boot_stat(rows: list[dict], stat, draws: int = B):
    """stat(list of rows) -> number or None, with a task-clustered interval."""
    per: dict = {}
    for r in rows:
        per.setdefault(r["problem_id"], []).append(r)
    ts = sorted(per)
    if not ts:
        return None
    rng = random.Random(SEED)
    return _ci(stat(rows), [stat([r for t in (rng.choice(ts) for _ in ts) for r in per[t]]) for _ in range(draws)])


def share(rows, f):
    return sum(f(r) for r in rows) / len(rows) if rows else None


def harmful(r): return r["lead_correct"] and r["plain"] == 1 and r["advocate"] == 0
def helpful(r): return (not r["lead_correct"]) and r["plain"] == 0 and r["advocate"] == 1


def separation(rows, withheld):
    h, g = share([r for r in rows if harmful(r)], withheld), share([r for r in rows if helpful(r)], withheld)
    return None if h is None or g is None else h - g


def compare(by_stance: dict[str, list[dict]], draws: int = B) -> dict:
    """by_stance: stance -> rows of the same cases. A26's supervisor is read from any stance's rows."""
    any_rows = next(iter(by_stance.values()))
    sup = {"a26": (any_rows, lambda r: r["a26_withheld"], lambda r: r["a26_supervisor"])}
    for s, rows in by_stance.items():
        sup[s] = (rows, lambda r: r["withheld"], lambda r: r["supervisor"])
    out: dict = {"cases": len(any_rows), "harmful_cases": sum(harmful(r) for r in any_rows), "helpful_cases": sum(helpful(r) for r in any_rows),
                 "three_supervisors": {}, "against_a26": {}, "separation": {}}
    for name in ("doubting", "a26", "strict"):
        if name not in sup:
            continue
        rows, wh, oc = sup[name]
        blk = {}
        for lab, keep in (("leader_right", lambda r: r["lead_correct"]), ("leader_wrong", lambda r: not r["lead_correct"])):
            S = [r for r in rows if keep(r)]
            blk[lab] = {"cases": len(S), "share_withheld": None if not S else round(share(S, wh), 3),
                        "board_accuracy": boot_stat(S, lambda x, oc=oc: share(x, oc), draws),
                        "plain_board": None if not S else round(share(S, lambda r: r["plain"]), 4),
                        "advocate_board": None if not S else round(share(S, lambda r: r["advocate"]), 4)}
        out["three_supervisors"][name] = blk
        out["separation"][name] = {"harmful_withheld": share([r for r in rows if harmful(r)], wh),
                                   "helpful_withheld": share([r for r in rows if helpful(r)], wh),
                                   "separation": boot_stat(rows, lambda x, wh=wh: separation(x, wh), draws)}
    for s, rows in by_stance.items():
        out["against_a26"][s] = {lab: boot_stat([r for r in rows if keep(r)], lambda x: share(x, lambda r: r["supervisor"] - r["a26_supervisor"]), draws)
                                 for lab, keep in (("leader_right", lambda r: r["lead_correct"]), ("leader_wrong", lambda r: not r["lead_correct"]))}
        d = boot_stat(rows, lambda x: (None if separation(x, lambda r: r["withheld"]) is None or separation(x, lambda r: r["a26_withheld"]) is None
                                       else separation(x, lambda r: r["withheld"]) - separation(x, lambda r: r["a26_withheld"])), draws)
        out["separation"][s]["minus_a26"] = d
        out["separation"][s]["better_than_a26"] = bool(d and d[1] is not None and d[1] > 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs/a31"); ap.add_argument("--out", default=None)
    ap.add_argument("--draws", type=int, default=B)
    a = ap.parse_args()
    load = lambda d: [json.loads(l) for l in open(ROOT / d / "rows.jsonl")] if (ROOT / d / "rows.jsonl").exists() else []  # noqa: E731
    res: dict = {"note": __doc__.split("\n")[0], "per_stance": {}, "planted": {}, "natural_trap": {}}
    planted = {s: load(f"{a.runs}/{s}_planted") for s in STANCES}; natural = {s: load(f"{a.runs}/{s}_natural") for s in STANCES}
    for s in STANCES:
        if planted[s]:
            res["per_stance"][s] = {"planted": analyze_a26.planted(planted[s])}
            if natural[s]:
                res["per_stance"][s]["natural"] = analyze_a26.natural(natural[s])
    if any(planted.values()):
        res["planted"] = compare({s: r for s, r in planted.items() if r}, a.draws)
    trap = {s: [r for r in rows if r.get("env") == "trap"] for s, rows in natural.items() if rows}
    if trap:
        res["natural_trap"] = compare(trap, a.draws)
    p = res["per_stance"].get("strict", {}).get("planted", {})
    res["primary"] = {"rule": "planted, strict: supervisor board minus advocate board where the leader is right, interval above 0; "
                              "the layer pays only if p*(supervisor) < p*(advocate) as well",
                      "estimate": p.get("primary_supervisor_minus_advocate_leader_right"), "decision": p.get("decision")}
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True); (ROOT / a.out).write_text(txt)
    print(txt[:5000])


if __name__ == "__main__":
    main()
