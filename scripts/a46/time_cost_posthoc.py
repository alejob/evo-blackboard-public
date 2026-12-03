"""A46 post hoc, NOT REGISTERED: how long each arm keeps you waiting, and what each costs, per board.

Computed after A46's results, with the registered bootstrap. Write-up: docs/exploratory_a46_time_cost_posthoc_2026-10-29.md.

    python scripts/a46/time_cost_posthoc.py
    python scripts/a46/time_cost_posthoc.py --a46 runs/a46/luna runs/a46/haiku --a43 runs/a43/luna runs/a43/haiku \
        --out docs/a46_data/time_cost_posthoc.json

Inputs (none of them is in the repository; `runs/` is gitignored, and in the A46 worktree `runs/a43` points to the A43
worktree's run folder):
  A46 rows      <a46 dir>/rows.jsonl, one row per board (the registered rows)
  A46 calls     <a46 dir>/calls.jsonl, one record per attempt of each conversation turn (role seq_judge, key `turn`)
  A43 calls     <a43 dir>/calls.jsonl, one record per attempt of each of A43's four new deep judges (role deep_judge,
                key `slot`); the fifth judge is A41's long judge, whose completion tokens the A46 row carries
                (`a41_long_completion`)
Only successful attempts count (`call_failed` false); a failed attempt carries 0 tokens on both sides.

Per set (Luna natural, Luna planted, Haiku natural), per board b:
  accuracy      deep_board_correct - final_correct (the registered A46 primary, recomputed as a check)
  wait proxy    the group's critical path G(b) = max completion tokens over the deep judges that answered on b (A43's
                successful deep_judge calls and A41's long judge); the conversation's critical path C(b) = sum of
                completion tokens over its successful turns. Reported: mean G, mean C, the ratio of means
                sum_b C(b) / sum_b G(b), and the share of boards with C(b) > G(b).
  tokens        output ratio sum completion_tokens / sum deep_tokens.completion; input ratio sum prompt_tokens /
                sum deep_tokens.prompt (ratios of means)
  price         per board, in cents at list prices ($0.10 per million input, $0.50 per million output), conversation
                minus group
The proxy counts output tokens only: no per-call latency was logged, so no seconds are measured or estimated.

Bootstrap: the registered one (scripts/a40/analyze_a40.clustered: resample whole tasks with replacement from the
sorted task list, random.Random(20261026), 10,000 draws, interval = sorted draws at int(0.025 * draws) and
int(0.975 * draws) - 1). Ratios of means use `clustered_ratio`, which draws exactly the same tasks as `clustered`.
Every statistic restarts the generator, as `clustered` does.

Two variants per set: all boards (as registered), and complete boards (sensitivity: all four of A43's new deep judges
answered, and the conversation answered at least one turn)."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import SEED, clustered  # noqa: E402

PRICE_PER_MILLION = {"input": 0.10, "output": 0.50}   # dollars, list price
NEW_DEEP_JUDGES = 4                                   # A43's judges 2 to 5; judge 1 is A41's long judge


def board_key(rec: dict) -> tuple:
    return (rec["part"], rec["problem_id"], str(rec["board"]))


def critical_paths(rows: list[dict], a43_calls: list[dict], a46_calls: list[dict]) -> list[dict]:
    """Add to each row: `group_path` (max over the judges that answered), `conversation_path` (sum over the turns that
    answered), `deep_judges_answered` (A43's new judges with a successful call) and `turns_answered`."""
    deep: dict[tuple, dict] = collections.defaultdict(dict)
    for c in a43_calls:
        if c.get("role", "deep_judge") == "deep_judge" and not c["call_failed"]:
            k = (*board_key(c), c["slot"])
            if k[3] in deep[k[:3]]:
                raise ValueError(f"two successful A43 calls for {k}")
            deep[k[:3]][k[3]] = int(c["completion_tokens"])
    turns: dict[tuple, dict] = collections.defaultdict(dict)
    for c in a46_calls:
        if not c["call_failed"]:
            k = (*board_key(c), c["turn"])
            if k[3] in turns[k[:3]]:
                raise ValueError(f"two successful A46 calls for {k}")
            turns[k[:3]][k[3]] = int(c["completion_tokens"])
    out = []
    for r in rows:
        k = board_key(r)
        d, t = deep.get(k, {}), turns.get(k, {})
        if sum(t.values()) != r["completion_tokens"]:
            raise ValueError(f"A46 turns do not add up to the row's completion tokens on {k}")
        if sum(d.values()) + r["a41_long_completion"] != r["deep_tokens"]["completion"]:
            raise ValueError(f"A43 judges do not add up to the row's deep-board completion tokens on {k}")
        out.append({**r, "group_path": max([*d.values(), r["a41_long_completion"]]), "conversation_path": sum(t.values()),
                    "deep_judges_answered": len(d), "turns_answered": len(t)})
    return out


def clustered_ratio(rows: list[dict], num, den, draws: int) -> dict:
    """sum num(row) / sum den(row) over boards, with the task resamples of `clustered`, draw for draw."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["problem_id"]].append((float(num(r)), float(den(r))))
    tasks = sorted(by); rng = random.Random(SEED); est = []
    for _ in range(draws):
        pick = [by[tasks[rng.randrange(len(tasks))]] for _ in tasks]
        est.append(sum(n for v in pick for n, _ in v) / sum(d for v in pick for _, d in v))
    est.sort()
    ratio = sum(n for v in by.values() for n, _ in v) / sum(d for v in by.values() for _, d in v)
    return {"mean": round(ratio, 4), "ci95": [round(est[int(0.025 * draws)], 4), round(est[int(0.975 * draws) - 1], 4)]}


def price_cents(prompt: float, completion: float) -> float:
    return (prompt * PRICE_PER_MILLION["input"] + completion * PRICE_PER_MILLION["output"]) / 1e6 * 100


def one(rows: list[dict], draws: int) -> dict:
    n = len(rows)
    return {"boards": n, "tasks": len({r["problem_id"] for r in rows}),
            "accuracy_group_minus_conversation": clustered(rows, lambda r: r["deep_board_correct"] - r["final_correct"], draws),
            "wait_proxy_tokens": {
                "group_mean": round(sum(r["group_path"] for r in rows) / n, 1),
                "conversation_mean": round(sum(r["conversation_path"] for r in rows) / n, 1),
                "ratio_conversation_over_group": clustered_ratio(rows, lambda r: r["conversation_path"], lambda r: r["group_path"], draws),
                "share_conversation_longer": clustered(rows, lambda r: r["conversation_path"] > r["group_path"], draws)},
            "output_tokens_ratio_conversation_over_group": clustered_ratio(rows, lambda r: r["completion_tokens"], lambda r: r["deep_tokens"]["completion"], draws),
            "input_tokens_ratio_conversation_over_group": clustered_ratio(rows, lambda r: r["prompt_tokens"], lambda r: r["deep_tokens"]["prompt"], draws),
            "price_cents_per_board_mean": {
                "group": round(sum(price_cents(r["deep_tokens"]["prompt"], r["deep_tokens"]["completion"]) for r in rows) / n, 4),
                "conversation": round(sum(price_cents(r["prompt_tokens"], r["completion_tokens"]) for r in rows) / n, 4)},
            "price_cents_per_board_conversation_minus_group": clustered(
                rows, lambda r: price_cents(r["prompt_tokens"], r["completion_tokens"]) - price_cents(r["deep_tokens"]["prompt"], r["deep_tokens"]["completion"]), draws)}


def failures(a43_calls: list[dict], a46_calls: list[dict], rows: list[dict]) -> dict:
    def attempts(calls, key):
        by = collections.defaultdict(list)
        for c in calls:
            by[(*board_key(c), c[key])].append(c)
        first_failed = [v for v in by.values() if any(c["attempt"] == 0 and c["call_failed"] for c in v)]
        return {"failed_records": sum(c["call_failed"] for c in calls),
                "failed_record_tokens": sum(int(c["completion_tokens"] or 0) + int(c["prompt_tokens"] or 0) for c in calls if c["call_failed"]),
                "first_attempts_failed": len(first_failed),
                "recovered_on_retry": sum(any(not c["call_failed"] for c in v) for v in first_failed),
                "not_recovered": sum(all(c["call_failed"] for c in v) for v in first_failed)}
    by_part: dict = {}
    for r in rows:
        p = by_part.setdefault(r["part"], {"boards_by_new_deep_judges_answered": collections.Counter(), "boards_without_a_conversation_answer": 0})
        p["boards_by_new_deep_judges_answered"][r["deep_judges_answered"]] += 1
        p["boards_without_a_conversation_answer"] += r["turns_answered"] == 0
    for p in by_part.values():
        p["boards_by_new_deep_judges_answered"] = {str(k): v for k, v in sorted(p["boards_by_new_deep_judges_answered"].items())}
    return {"a43_new_deep_judges": attempts([c for c in a43_calls if c.get("role", "deep_judge") == "deep_judge"], "slot"),
            "a46_conversation_turns": attempts(a46_calls, "turn"), "by_part": by_part}


def read_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def analyze(sets: dict[str, tuple[list, list, list]], draws: int) -> dict:
    """sets: model -> (A46 rows, A43 calls, A46 calls)."""
    res = {"status": "post hoc, NOT registered; computed after A46's results with the registered bootstrap",
           "write_up": "docs/exploratory_a46_time_cost_posthoc_2026-10-29.md", "draws": draws, "seed": SEED,
           "price_per_million_dollars": PRICE_PER_MILLION,
           "wait_proxy": "completion tokens on the critical path: group = max over its judges that answered, conversation = sum over its turns; not seconds",
           "complete_boards": "all four of A43's new deep judges answered (A41's long judge always did) and the conversation answered at least one turn",
           "failures": {}, "sets": {}}
    for ms, (rows, a43_calls, a46_calls) in sorted(sets.items()):
        rows = critical_paths(rows, a43_calls, a46_calls)
        res["failures"][ms] = failures(a43_calls, a46_calls, rows)
        for part in sorted({r["part"] for r in rows}):
            v = [r for r in rows if r["part"] == part]
            complete = [r for r in v if r["deep_judges_answered"] == NEW_DEEP_JUDGES and r["turns_answered"] > 0]
            res["sets"][f"{ms}_{part}"] = {"all_boards": one(v, draws), "complete_boards": one(complete, draws)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a46", nargs="+", default=[str(ROOT / "runs/a46/luna"), str(ROOT / "runs/a46/haiku")],
                    help="A46 run folders (rows.jsonl, calls.jsonl), one per model, named after the model")
    ap.add_argument("--a43", nargs="+", default=[str(ROOT / "runs/a43/luna"), str(ROOT / "runs/a43/haiku")],
                    help="A43 run folders (calls.jsonl), in the same model order as --a46")
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--out", default=str(ROOT / "docs/a46_data/time_cost_posthoc.json"))
    a = ap.parse_args()
    if len(a.a46) != len(a.a43):
        ap.error("--a46 and --a43 need one folder per model, in the same order")
    sets = {}
    for d46, d43 in zip(a.a46, a.a43):
        rows = read_jsonl(pathlib.Path(d46) / "rows.jsonl")
        ms = {r["model_set"] for r in rows}
        if len(ms) != 1:
            raise ValueError(f"{d46}: expected one model per folder, found {sorted(ms)}")
        sets[ms.pop()] = (rows, read_jsonl(pathlib.Path(d43) / "calls.jsonl"), read_jsonl(pathlib.Path(d46) / "calls.jsonl"))
    text = json.dumps(analyze(sets, a.draws), indent=1)
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
