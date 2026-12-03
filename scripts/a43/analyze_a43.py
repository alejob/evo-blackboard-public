"""A43 registered analysis (task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code).

    python scripts/a43/analyze_a43.py --runs runs/a43/luna runs/a43/haiku --out docs/a43_data/analysis.json

Per model and part:
  primary    the deep board minus A41's long judge alone (one of its five members), on the same boards
  secondary  the deep board minus A40's medium board; how many different answers the deep board's five judges give,
             against A40's medium judges; output tokens per board; by the number of correct posted answers; failures."""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import clustered  # noqa: E402
from scripts.a42.analyze_a42 import board_distinct  # noqa: E402


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs]
    return round(sum(xs) / len(xs), 4) if xs else None


def one(rows: list[dict], draws: int) -> dict:
    distinct = board_distinct(rows[0]["model_set"])
    keys = [(r["part"], r["problem_id"], str(r["board"])) for r in rows]
    by_k = collections.defaultdict(list)
    for r in rows:
        by_k[r["k_posted"]].append(r)
    return {"boards": len(rows), "tasks": len({r["problem_id"] for r in rows}), "setting": rows[0]["setting"],
            "accuracy": {"deep_board": _mean(r["deep_board_correct"] for r in rows), "long_judge": _mean(r["long_correct"] for r in rows),
                         "medium_board": _mean(r["board_correct"] for r in rows), "medium_judge1": _mean(r["judge1_correct"] for r in rows),
                         "deep_judges_mean": _mean(sum(r["deep_judges_correct"]) / 5 for r in rows)},
            "primary_deep_board_minus_long_judge": clustered(rows, lambda r: r["deep_board_correct"] - r["long_correct"], draws),
            "deep_board_minus_medium_board": clustered(rows, lambda r: r["deep_board_correct"] - r["board_correct"], draws),
            "distinct_answers": {"deep_board": _mean(r["deep_distinct_answers"] for r in rows),
                                 "medium_board": _mean(distinct[k] for k in keys if k in distinct)},
            "output_tokens_per_board": {"deep_board": _mean(r["deep_tokens"]["completion"] for r in rows),
                                        "medium_board": _mean(r["board_tokens"]["completion"] for r in rows)},
            "by_correct_posted": {k: {"boards": len(v), "deep_board": _mean(r["deep_board_correct"] for r in v), "long_judge": _mean(r["long_correct"] for r in v),
                                      "medium_board": _mean(r["board_correct"] for r in v)} for k, v in sorted(by_k.items())},
            "failed_calls": sum(r["deep_failed"] for r in rows)}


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
