"""A43 post hoc checks (not registered; added 2026-10-27 after the runs). Task-clustered bootstrap as the registered
analysis (A40's code, 10,000 resamples, seed 20261026).

  readable     the primary (deep board minus the long judge) and distinct answers on the boards where all five deep
               judges gave a readable answer. 264 of Luna's 272 failed calls came from one burst of local network
               errors ("SSL record layer failure", about 02:05 to 02:20 EDT), so this checks that the abstentions did not
               shape the result.
  per_judge    accuracy of the long judge and of judges 2 to 5, over readable answers only.
  breadth      accuracy of the plurality of k deep judges, averaged over every k-subset of the five (order kept, so
               ties go to the earliest judge as everywhere; failed calls abstain), k = 1 to 5; and five minus one.
  any_correct  how often at least one of the five deep judges is right (the ceiling for any way of combining them).

    python scripts/a43/posthoc_a43.py --runs runs/a43/luna runs/a43/haiku --out docs/a43_data/posthoc.json"""
from __future__ import annotations
import argparse, collections, itertools, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evo_blackboard.benchmarks.arc_agi import plurality_vote  # noqa: E402
from scripts.a40.analyze_a40 import clustered  # noqa: E402
from scripts.a42.analyze_a42 import board_distinct  # noqa: E402
from scripts.a43.deep_board import a41_long  # noqa: E402
from scripts.a43.analyze_a43 import _mean  # noqa: E402


def judges(run: pathlib.Path, ms: str) -> dict[tuple, list]:
    """The five deep judges' grids on each board (None for a failed call): judge 1 from A41, judges 2 to 5 from A43."""
    out = collections.defaultdict(lambda: [None] * 5)
    for k, c in a41_long(ms).items():
        out[k][0] = None if c["call_failed"] else c.get("grid")
    for c in map(json.loads, open(run / "calls.jsonl")):
        if not c.get("is_retry_source"):
            out[(c["part"], c["problem_id"], str(c["board"]))][c["slot"]] = None if c["call_failed"] else c.get("grid")
    return out


def one(rows: list[dict], grids: dict, answers: dict, draws: int) -> dict:
    distinct = board_distinct(rows[0]["model_set"])
    key = lambda r: (r["part"], r["problem_id"], str(r["board"]))  # noqa: E731
    for r in rows:
        g, ans = grids[key(r)], answers[r["problem_id"]]
        r["_k"] = {k: sum(plurality_vote(list(s))[0] == ans for s in itertools.combinations(g, k)) / len(list(itertools.combinations(g, k)))
                   for k in range(1, 6)}
        r["_any"] = any(x == ans for x in g); r["_readable"] = all(x is not None for x in g)
    ok = [r for r in rows if r["_readable"]]
    per = {"long_judge": [], "judges_2_to_5": []}
    for r in rows:
        g, ans = grids[key(r)], answers[r["problem_id"]]
        for j, x in enumerate(g):
            if x is not None:
                per["long_judge" if j == 0 else "judges_2_to_5"].append(x == ans)
    return {"readable": {"boards": len(ok), "of": len(rows),
                         "deep_board": _mean(r["deep_board_correct"] for r in ok), "long_judge": _mean(r["long_correct"] for r in ok),
                         "deep_board_minus_long_judge": clustered(ok, lambda r: r["deep_board_correct"] - r["long_correct"], draws),
                         "distinct_answers": {"deep_board": _mean(r["deep_distinct_answers"] for r in ok),
                                              "medium_board_same_boards": _mean(distinct[key(r)] for r in ok if key(r) in distinct)}},
            "per_judge_readable_accuracy": {k: {"answers": len(v), "accuracy": _mean(v)} for k, v in per.items()},
            "breadth": {"plurality_of_k": {k: _mean(r["_k"][k] for r in rows) for k in range(1, 6)},
                        "five_minus_one": clustered(rows, lambda r: r["_k"][5] - r["_k"][1], draws)},
            "any_correct": _mean(r["_any"] for r in rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res: dict = {}
    for d in map(pathlib.Path, a.runs):
        rows = [json.loads(l) for l in open(d / "rows.jsonl") if l.strip()]
        ms = rows[0]["model_set"]; grids = judges(d, ms)
        from scripts.a40.sequential import MODEL_SETS, natural_units, planted_units
        answers = {}
        for part in {r["part"] for r in rows}:
            _, ts = natural_units(ms, MODEL_SETS[ms]["boards_per_task"]) if part == "natural" else planted_units()
            answers.update({k: t.test_output for k, t in ts.items()})
        by_part = collections.defaultdict(list)
        for r in rows:
            by_part[r["part"]].append(r)
        res[ms] = {part: one(v, grids, answers, a.draws) for part, v in sorted(by_part.items())}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
