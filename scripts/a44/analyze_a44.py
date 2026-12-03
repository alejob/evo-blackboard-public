"""A44 registered analysis (task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code).

    python scripts/a44/analyze_a44.py --runs runs/a44/luna runs/a44/haiku --out docs/a44_data/analysis.json

Per model and part, on A43's boards where all five deep judges answered (unanimous boards count, with no change):
  primary 1  the second round minus the five judges' vote            (does a round of review add to counting?)
  primary 2  the second round minus the ten judges' vote             (at equal calls, review against five more judges)
  secondary  the ten judges minus the five; the second round's first judge alone ("chair") minus the five; all of these
             on split boards only; rescues and losses on split boards; share of the gap to "some judge is right"
             recovered; new answers in the second round; tokens; failures."""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import clustered  # noqa: E402
from scripts.a43.analyze_a43 import _mean  # noqa: E402

ARMS = {"five": "first_correct", "second": "second_correct", "ten": "ten_correct", "chair": "chair_correct"}


def diffs(rows: list[dict], draws: int) -> dict:
    d = lambda a, b: clustered(rows, lambda r: r[ARMS[a]] - r[ARMS[b]], draws)  # noqa: E731
    return {"second_minus_five": d("second", "five"), "second_minus_ten": d("second", "ten"),
            "ten_minus_five": d("ten", "five"), "chair_minus_five": d("chair", "five")}


def one(rows: list[dict], draws: int) -> dict:
    sp = [r for r in rows if r["split"]]
    acc = {k: _mean(r[v] for r in rows) for k, v in ARMS.items()}
    acc["some_judge_right"] = _mean(r["first_any_correct"] for r in rows)
    gap = acc["some_judge_right"] - acc["five"]
    swaps = {arm: {"rescues": sum(r[ARMS[arm]] and not r["first_correct"] for r in sp), "losses": sum(r["first_correct"] and not r[ARMS[arm]] for r in sp)}
             for arm in ("second", "ten", "chair")}
    toks = {role: {"prompt": _mean(r["tokens"][role]["prompt"] for r in sp), "completion": _mean(r["tokens"][role]["completion"] for r in sp)}
            for role in ("second_round", "extra_judge")}
    return {"boards": len(rows), "split_boards": len(sp), "tasks": len({r["problem_id"] for r in rows}), "setting": rows[0]["setting"],
            "accuracy": acc, **diffs(rows, draws),
            "gap_recovered": {arm: round((acc[arm] - acc["five"]) / gap, 3) if gap else None for arm in ("second", "ten", "chair")},
            "split_only": {"accuracy": {k: _mean(r[v] for r in sp) for k, v in ARMS.items()}, **diffs(sp, draws)} if sp else None,
            "swaps_on_split_boards": swaps,
            "second_round": {"distinct_answers_first": _mean(r["first_distinct"] for r in sp), "distinct_answers_second": _mean(r["second_distinct"] for r in sp),
                             "new_answers_per_board": _mean(r["second_new_answers"] for r in sp), "vote_is_new_answer": _mean(r["second_vote_new"] for r in sp)},
            "output_tokens_per_split_board": toks,
            "failed_calls": {role: sum(r["failed"][role] for r in rows) for role in ("second_round", "extra_judge")}}


def analyze(rows: list[dict], draws: int) -> dict:
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["model_set"], r["part"])].append(r)
    res: dict = {}
    for (ms, part), v in sorted(g.items()):
        res.setdefault(ms, {})[part] = one(v, draws)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for d in a.runs for l in open(pathlib.Path(d) / "rows.jsonl") if l.strip()]
    text = json.dumps(analyze(rows, a.draws), indent=1)
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
