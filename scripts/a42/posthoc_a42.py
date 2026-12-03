"""A42 post hoc check (not registered; added 2026-10-27 after the runs): in test 3, does a judge do better on the other
model's proposals than on its own model's? Raw, and within boards with the same number of correct posted answers
(weighted by the boards at each count present in both), task-clustered bootstrap (4,000 resamples, seed 20261026).

    python scripts/a42/posthoc_a42.py --runs runs/a42/mixed_luna runs/a42/mixed_haiku --out docs/a42_data/posthoc_own_vs_other.json"""
from __future__ import annotations
import argparse, collections, json, pathlib, random


def stat(rows: list[dict], judge: str, other: str, within_k: bool) -> float:
    own = [r for r in rows if r["posted_source"] == judge]; oth = [r for r in rows if r["posted_source"] == other]
    if not within_k:
        return sum(r["board_correct"] for r in oth) / len(oth) - sum(r["board_correct"] for r in own) / len(own)
    ks = collections.defaultdict(lambda: ([], []))
    for r in own:
        ks[r["k_posted"]][0].append(r["board_correct"])
    for r in oth:
        ks[r["k_posted"]][1].append(r["board_correct"])
    num = den = 0.0
    for a, b in ks.values():
        if a and b:
            w = len(a) + len(b); num += w * (sum(b) / len(b) - sum(a) / len(a)); den += w
    return num / den


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=4000)
    a = ap.parse_args()
    rows = [json.loads(l) for d in a.runs for l in open(pathlib.Path(d) / "rows.jsonl") if l.strip()]
    res = {}
    for judge in ("luna", "haiku"):
        other = "haiku" if judge == "luna" else "luna"
        sub = [r for r in rows if r["model_set"] == judge and r["posted_source"] in (judge, other)]
        by_t = collections.defaultdict(list)
        for r in sub:
            by_t[r["problem_id"]].append(r)
        tasks = sorted(by_t); res[judge] = {}
        for within_k in (False, True):
            rng = random.Random(20261026); bs = []
            for _ in range(a.draws):
                pick = [r for _ in tasks for r in by_t[tasks[rng.randrange(len(tasks))]]]
                try:
                    bs.append(stat(pick, judge, other, within_k))
                except ZeroDivisionError:
                    pass
            bs.sort()
            res[judge]["within_equal_correct_posted" if within_k else "raw"] = {
                "other_minus_own": round(stat(sub, judge, other, within_k), 4),
                "ci95": [round(bs[int(0.025 * len(bs))], 4), round(bs[int(0.975 * len(bs)) - 1], 4)]}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
