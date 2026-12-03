"""A45 step 1 (descriptive, no calls; 27 October 2026): is there a market for two firms? On the 158 ARC tasks both
Luna 6 and Haiku 5.5 answered at 10 agents, count the tasks both firms solve, only Luna, only Haiku, and neither, for
voting firms and for reasons-and-confidence board firms.

Source (default): each model's task atlas, the per-task rates its registered evolution was simulated from (A10's for Luna,
A30's for Haiku; 13 pools per task): `voting` and `prc_D`. Check (--source curve): the three curve pools per task that A38
used. Two counts:
  majority: a firm solves a task if it is right on at least half its pools;
  expected: under random matching (each contract, one Luna firm meets one Haiku firm, fresh answers), the expected number
            of contracts each way, e.g. only Luna = sum over tasks of p_L (1 - p_H).
Points under the market rule (a contract is worth 1, split among the firms that solve it): Luna p_L (1 - p_H/2) summed.

    python scripts/a45/market_count.py [--out docs/a45_data/market_count.json]"""
from __future__ import annotations
import argparse, collections, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
LISTS = ("arc1", "arc1_mid", "arc2")
SRC = {"luna": ("docs/a10_data/curve_rows/curve_{lst}_rows.jsonl", "pure_sampling_10", "5+5_all_prc"),
       "haiku": ("docs/a30_data/curve10_{lst}/rows.jsonl", "voting", "half_all_prc")}


ATLAS = {"luna": "docs/a10_data/a10_task_atlas.json", "haiku": "docs/a30_data/task_atlas.json"}


def atlas_rates(model: str) -> dict[str, dict]:
    a = json.loads((ROOT / ATLAS[model]).read_text())
    return {t["problem_id"]: {"list": "arc2" if part == "arc2" else "arc1", "voting": t["voting"], "board": t["prc_D"], "pools": t["pools"]}
            for part in ("arc1", "arc2") for t in a[part]["tasks"]}


def rates(model: str) -> dict[str, dict]:
    path, vk, bk = SRC[model]; per: dict = collections.defaultdict(lambda: {"voting": [], "board": []}); lst_of = {}
    for lst in LISTS:
        for line in open(ROOT / path.format(lst=lst)):
            if line.strip():
                r = json.loads(line); per[r["problem_id"]]["voting"].append(bool(r[vk])); per[r["problem_id"]]["board"].append(bool(r[bk]))
                lst_of[r["problem_id"]] = lst
    return {t: {"list": lst_of[t], **{i: sum(x) / len(x) for i, x in v.items()}, "pools": len(v["voting"])} for t, v in per.items()}


def count(L: dict, H: dict, tasks: list[str], inst: str) -> dict:
    maj = collections.Counter(); exp = collections.Counter(); pts = collections.Counter()
    for t in tasks:
        pl, ph = L[t][inst], H[t][inst]
        maj[("both" if ph >= .5 else "only_luna") if pl >= .5 else ("only_haiku" if ph >= .5 else "neither")] += 1
        exp["both"] += pl * ph; exp["only_luna"] += pl * (1 - ph); exp["only_haiku"] += ph * (1 - pl); exp["neither"] += (1 - pl) * (1 - ph)
        pts["luna"] += pl * (1 - ph / 2); pts["haiku"] += ph * (1 - pl / 2)
    n = len(tasks); r = lambda d: {k: round(v, 2) for k, v in d.items()}   # noqa: E731
    return {"tasks": n, "majority": dict(maj), "expected": r(exp), "points": r(pts),
            "luna_share": round(pts["luna"] / (pts["luna"] + pts["haiku"]), 3) if pts["luna"] + pts["haiku"] else None,
            "haiku_only_tasks_majority": sorted(t for t in tasks if L[t][inst] < .5 <= H[t][inst])}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="docs/a45_data/market_count.json")
    ap.add_argument("--source", choices=["atlas", "curve"], default="atlas"); a = ap.parse_args()
    L, H = (atlas_rates("luna"), atlas_rates("haiku")) if a.source == "atlas" else (rates("luna"), rates("haiku"))
    common = sorted(set(L) & set(H)); assert len(common) == 158, len(common)
    sets = {"all": common, "arc1": [t for t in common if L[t]["list"] != "arc2"], "arc2": [t for t in common if L[t]["list"] == "arc2"]}
    res = {"note": __doc__.split("\n")[0], "source": a.source, "pools": {"luna": collections.Counter(L[t]["pools"] for t in common),
                                                     "haiku": collections.Counter(H[t]["pools"] for t in common)}}
    for inst in ("voting", "board"):
        res[inst] = {name: count(L, H, ts, inst) for name, ts in sets.items()}
    # each firm with the better of its two institutions on each task (an upper bound on what its menu can reach)
    best = lambda R: {t: {"best": max(R[t]["voting"], R[t]["board"])} for t in common}   # noqa: E731
    res["best_of_two"] = {name: count(best(L), best(H), ts, "best") for name, ts in sets.items()}
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1, default=dict))
    for inst in ("voting", "board", "best_of_two"):
        for name, b in res[inst].items():
            print(f"{inst:11} {name:4} {b['tasks']:3} tasks  majority {b['majority']}  expected {b['expected']}  points {b['points']}  Luna share {b['luna_share']}")


if __name__ == "__main__":
    main()
