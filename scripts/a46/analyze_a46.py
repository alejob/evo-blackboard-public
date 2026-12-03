"""A46 registered analysis (task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code).

    python scripts/a46/analyze_a46.py --runs runs/a46/luna runs/a46/haiku --out docs/a46_data/analysis.json

Per model and part:
  primary    A43's deep board minus the one-context judge's final answer, on the same boards
  secondary  the deep board minus the plurality over the judge's turns; the final answer minus turn 1 (what continuing
             buys); the final answer minus A41's long judge; tokens written against the target; turns; distinct answers
             across turns; answer changes, right to wrong and wrong to right; by the number of correct posted answers;
             failures and why conversations stopped."""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import clustered  # noqa: E402


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs]
    return round(sum(xs) / len(xs), 4) if xs else None


def reading(c: dict, a: str, b: str) -> str:
    lo, hi = c["ci95"]
    return f"{a} wins" if lo > 0 else f"{b} wins" if hi < 0 else "not distinguished"


def one(rows: list[dict], draws: int) -> dict:
    by_k = collections.defaultdict(list)
    for r in rows:
        by_k[r["k_posted"]].append(r)
    prim = clustered(rows, lambda r: r["deep_board_correct"] - r["final_correct"], draws)
    return {"boards": len(rows), "tasks": len({r["problem_id"] for r in rows}), "setting": rows[0]["setting"],
            "accuracy": {"deep_board": _mean(r["deep_board_correct"] for r in rows), "one_context_final": _mean(r["final_correct"] for r in rows),
                         "one_context_turn1": _mean(r["turn1_correct"] for r in rows), "one_context_plurality": _mean(r["plurality_correct"] for r in rows),
                         "a41_long_judge": _mean(r["long_correct"] for r in rows), "a40_medium_board": _mean(r["board_correct"] for r in rows)},
            "primary_deep_board_minus_final": {**prim, "reading": reading(prim, "the deep board", "the one-context judge")},
            "deep_board_minus_plurality_of_turns": clustered(rows, lambda r: r["deep_board_correct"] - r["plurality_correct"], draws),
            "final_minus_turn1": clustered(rows, lambda r: r["final_correct"] - r["turn1_correct"], draws),
            "final_minus_a41_long_judge": clustered(rows, lambda r: r["final_correct"] - r["long_correct"], draws),
            "tokens_per_board": {"one_context_completion": _mean(r["completion_tokens"] for r in rows), "target_deep_board": _mean(r["target_completion"] for r in rows),
                                 "one_context_prompt": _mean(r["prompt_tokens"] for r in rows), "deep_board_prompt": _mean(r["deep_tokens"]["prompt"] for r in rows),
                                 "reached_target_share": _mean(r["reached_target"] for r in rows)},
            "turns": {"mean": _mean(r["turns"] for r in rows), "distribution": dict(sorted(collections.Counter(r["turns"] for r in rows).items()))},
            "distinct_answers_across_turns": _mean(r["distinct_answers"] for r in rows),
            "answer_changes": {"per_board": _mean(r["changes"] for r in rows), "right_to_wrong": sum(r["right_to_wrong"] for r in rows),
                               "wrong_to_right": sum(r["wrong_to_right"] for r in rows), "boards_changed": sum(r["changes"] > 0 for r in rows)},
            "by_correct_posted": {k: {"boards": len(v), "deep_board": _mean(r["deep_board_correct"] for r in v), "one_context_final": _mean(r["final_correct"] for r in v),
                                      "one_context_turn1": _mean(r["turn1_correct"] for r in v)} for k, v in sorted(by_k.items())},
            "stopped": dict(collections.Counter(r["stopped"] for r in rows)), "reasoning_carried_share": _mean(r["reasoning_carried"] for r in rows if r["reasoning_carried"] is not None)}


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
