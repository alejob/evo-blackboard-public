"""A40 analysis (registered in docs/exploratory_a40_sequential_reviewers_2026-10-26.md before any full-run call).

Per model and part (natural, planted), on the same boards:
  primary   board minus chain (the chain's last readable verdict), task-clustered bootstrap (10,000 resamples of
            tasks, seed 20261026): the board beats the chain if the 95% interval lies above 0, the chain beats the
            board if it lies below, otherwise they are not distinguished at this size.
  secondary chain minus judge 1 alone; board minus the chain's own plurality; both institutions on boards where
            reviewer 1 (= judge 1) is wrong and where it is right; how often a reviewer keeps the verdict it was shown
            (reviewer 2 after a wrong reviewer 1, and every position); outcomes by the number of correct posted answers;
            by benchmark; tokens per board (the board: its 5 judges; the chain: judge 1 and its 4 reviewers).
  python scripts/a40/analyze_a40.py --runs runs/a40/luna_natural ... --out docs/a40_data/analysis.json"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random

SEED = 20261026


def _mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def clustered(rows: list[dict], f, draws: int) -> dict:
    """Mean of f(row) over boards, and a task-clustered bootstrap interval."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["problem_id"]].append(float(f(r)))
    tasks = sorted(by); rng = random.Random(SEED); est = []
    for _ in range(draws):
        pick = [by[tasks[rng.randrange(len(tasks))]] for _ in tasks]
        n = sum(len(v) for v in pick)
        est.append(sum(sum(v) for v in pick) / n)
    est.sort()
    mean = sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values())
    return {"mean": round(mean, 4), "ci95": [round(est[int(0.025 * draws)], 4), round(est[int(0.975 * draws) - 1], 4)],
            "tasks_positive": sum(sum(v) > 0 for v in by.values()), "tasks_negative": sum(sum(v) < 0 for v in by.values())}


def one(rows: list[dict], draws: int) -> dict:
    j1 = lambda r: bool(r["judges_correct"][0])  # noqa: E731
    out = {"boards": len(rows), "tasks": len({r["problem_id"] for r in rows}),
           "accuracy": {"board": _mean(r["board_correct"] for r in rows), "chain_last": _mean(r["chain_last_correct"] for r in rows),
                        "chain_vote": _mean(r["chain_vote_correct"] for r in rows), "judge1_alone": _mean(j1(r) for r in rows),
                        "vote_of_5_posted": _mean(r["vote5_correct"] for r in rows)},
           "primary_board_minus_chain": clustered(rows, lambda r: r["board_correct"] - r["chain_last_correct"], draws),
           "chain_minus_judge1": clustered(rows, lambda r: r["chain_last_correct"] - j1(r), draws),
           "board_minus_chain_vote": clustered(rows, lambda r: r["board_correct"] - r["chain_vote_correct"], draws)}
    for name, keep in (("when_reviewer1_wrong", False), ("when_reviewer1_right", True)):
        sub = [r for r in rows if j1(r) == keep]
        out[name] = {"boards": len(sub), "board": _mean(r["board_correct"] for r in sub), "chain_last": _mean(r["chain_last_correct"] for r in sub)}
        if sub and len({r["problem_id"] for r in sub}) > 1:
            out[name]["board_minus_chain"] = clustered(sub, lambda r: r["board_correct"] - r["chain_last_correct"], draws)
    shown_wrong = [r for r in rows if r["chain_saw_correct"][1] is False and r["chain_kept_verdict"][1] is not None]
    out["reviewer2_keeps_verdict_when_reviewer1_wrong"] = _mean(r["chain_kept_verdict"][1] for r in shown_wrong)
    out["reviewer2_corrects_when_reviewer1_wrong"] = _mean(r["chain_correct"][1] for r in shown_wrong)
    out["keeps_verdict_by_position"] = {str(j + 1): _mean(r["chain_kept_verdict"][j] for r in rows if r["chain_kept_verdict"][j] is not None) for j in range(1, 5)}
    out["by_correct_posted"] = {str(k): {"boards": len(s), "board": _mean(r["board_correct"] for r in s), "chain_last": _mean(r["chain_last_correct"] for r in s),
                                         "judge1": _mean(j1(r) for r in s), "vote5": _mean(r["vote5_correct"] for r in s)}
                                for k in range(6) if (s := [r for r in rows if r["k_posted"] == k])}
    out["by_benchmark"] = {b: {"boards": len(s), "board": _mean(r["board_correct"] for r in s), "chain_last": _mean(r["chain_last_correct"] for r in s)}
                           for b in sorted({r.get("source") for r in rows} - {None}) if (s := [r for r in rows if r.get("source") == b])}
    tok = lambda r, who: r["tokens"][who]["prompt"] + r["tokens"][who]["completion"]  # noqa: E731
    out["tokens_per_board"] = {"board": _mean(tok(r, "judges") for r in rows),
                               "chain": _mean(tok(r, "judge1") + tok(r, "reviewers") for r in rows if "judge1" in r["tokens"])}
    out["failed_calls"] = {"judges": sum(r["failed"]["judges"] for r in rows), "reviewers": sum(r["failed"]["reviewers"] for r in rows)}
    return out


def analyze(rows: list[dict], draws: int = 10_000) -> dict:
    res: dict = {}
    for ms in sorted({r["model_set"] for r in rows}):
        for part in sorted({r["part"] for r in rows if r["model_set"] == ms}):
            res.setdefault(ms, {})[part] = one([r for r in rows if r["model_set"] == ms and r["part"] == part], draws)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for d in a.runs for l in open(pathlib.Path(d) / "rows.jsonl") if l.strip()]
    res = analyze(rows, a.draws)
    text = json.dumps(res, indent=1)
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True); pathlib.Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
