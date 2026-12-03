"""A42 registered analysis (task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code).

    python scripts/a42/analyze_a42.py --runs runs/a42/one_context_luna ... --out docs/a42_data/analysis.json

  one_context  primary: A40's board minus the one-context plurality of five assessments, on the same boards.
               secondary: board minus the one-context final answer; one-context plurality minus judge 1 (A40, medium);
               output tokens; answers per context; failures.
  advocate     primary: the specialist advocate board minus the self-advocate board, on the same consensus boards.
               secondary: by environment (trap, middle) and by whether the leading answer is right; how often each
               keeps the leading answer; tokens; failures.
  mixed        primary, per judge model: the mixed board minus each single-model board, paired on (task, board);
               the mixed board beats both if both intervals lie above 0. secondary: the vote of the posted answers;
               accuracy by the number of correct posted answers."""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import clustered  # noqa: E402


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs]
    return round(sum(xs) / len(xs), 4) if xs else None


def _base(rows: list[dict]) -> dict:
    return {"boards": len(rows), "tasks": len({r["problem_id"] for r in rows})}


def board_distinct(ms: str) -> dict:
    """How many different readable answers A40's five judges gave on each board, from A40's call log."""
    path = ROOT / "runs/a40" / ms / "calls.jsonl"
    grids = collections.defaultdict(dict)
    if path.exists():
        for c in map(json.loads, open(path)):
            if c.get("role") == "judge" and not c.get("is_retry_source") and not c["call_failed"] and c.get("grid") is not None:
                grids[(c["part"], c["problem_id"], str(c["board"]))][c["slot"]] = json.dumps(c["grid"])
    return {k: len(set(v.values())) for k, v in grids.items()}


def one_context(rows: list[dict], draws: int) -> dict:
    ok = [r for r in rows if not r["one_failed"]]
    distinct = board_distinct(rows[0]["model_set"])
    return {**_base(rows),
            "board_distinct_answers": _mean(distinct[k] for k in ((r["part"], r["problem_id"], str(r["board"])) for r in rows) if k in distinct),
            "accuracy": {"board": _mean(r["board_correct"] for r in rows), "one_plurality": _mean(r["one_plurality_correct"] for r in rows),
                         "one_final": _mean(r["one_final_correct"] for r in rows), "judge1_medium": _mean(r["judge1_correct"] for r in rows)},
            "primary_board_minus_one_plurality": clustered(rows, lambda r: r["board_correct"] - r["one_plurality_correct"], draws),
            "board_minus_one_final": clustered(rows, lambda r: r["board_correct"] - r["one_final_correct"], draws),
            "one_plurality_minus_judge1": clustered(rows, lambda r: r["one_plurality_correct"] - r["judge1_correct"], draws),
            "output_tokens_per_board": {"board_five_judges": _mean(r["board_tokens"]["completion"] for r in rows),
                                        "one_context": _mean(r["one_tokens"]["completion"] for r in ok)},
            "one_context_readable_assessments": _mean(r["one_assessments_readable"] for r in ok),
            "one_context_distinct_answers": _mean(r["one_distinct_answers"] for r in ok),
            "board_judges_right": _mean(sum(r["judges_correct"]) for r in rows), "one_assessments_right": _mean(sum(r["one_assessments_correct"]) for r in ok),
            "failed_calls": sum(r["one_failed"] for r in rows)}


def advocate(rows: list[dict], draws: int) -> dict:
    def block(sub):
        return {"boards": len(sub), "specialist": _mean(r["specialist_correct"] for r in sub), "self": _mean(r["self_correct"] for r in sub),
                "specialist_kept_lead": _mean(r["specialist_kept_lead"] for r in sub), "self_kept_lead": _mean(r["self_kept_lead"] for r in sub)}
    out = {**_base(rows), "accuracy": block(rows),
           "primary_specialist_minus_self": clustered(rows, lambda r: r["specialist_correct"] - r["self_correct"], draws),
           "by_env": {e: {**block(v), **({"specialist_minus_self": clustered(v, lambda r: r["specialist_correct"] - r["self_correct"], draws)}
                                         if len({r["problem_id"] for r in v}) > 1 else {})} for e, v in sorted(_group(rows, "env").items())},
           "by_lead": {("lead_right" if k else "lead_wrong"): block(v) for k, v in sorted(_group(rows, "lead_correct").items())},
           "tokens_per_board": {s: _mean(r["tokens"][s]["prompt"] + r["tokens"][s]["completion"] for r in rows) for s in ("specialist", "self")},
           "output_tokens_per_board": {s: _mean(r["tokens"][s]["completion"] for r in rows) for s in ("specialist", "self")},
           "advocate_failed": sum(r["advocate_failed"] for r in rows), "advocate_unreadable": sum(r["advocate_unreadable"] for r in rows),
           "failed_calls": {s: sum(r["failed"][s] for r in rows) for s in ("specialist", "self")}}
    return out


def mixed(rows: list[dict], draws: int) -> dict:
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["problem_id"], r["board"])][r["posted_source"]] = r
    pairs = [{"problem_id": k[0], **{s: v[s] for s in ("luna", "haiku", "mixed")}} for k, v in by.items() if len(v) == 3]
    if len(pairs) != len(by):
        raise SystemExit("mixed: some (task, board) lack one of the three sources")
    acc = lambda s, f: _mean(p[s][f] for p in pairs)  # noqa: E731
    out = {"boards_per_source": len(pairs), "tasks": len({p["problem_id"] for p in pairs}),
           "accuracy": {s: acc(s, "board_correct") for s in ("luna", "haiku", "mixed")},
           "vote_of_posted": {s: acc(s, "vote5_correct") for s in ("luna", "haiku", "mixed")},
           "correct_posted_mean": {s: acc(s, "k_posted") for s in ("luna", "haiku", "mixed")},
           "primary_mixed_minus_luna": clustered(pairs, lambda p: p["mixed"]["board_correct"] - p["luna"]["board_correct"], draws),
           "primary_mixed_minus_haiku": clustered(pairs, lambda p: p["mixed"]["board_correct"] - p["haiku"]["board_correct"], draws),
           "failed_calls": sum(r["failed"] for r in rows)}
    lo = [out["primary_mixed_minus_luna"]["ci95"][0], out["primary_mixed_minus_haiku"]["ci95"][0]]
    hi = [out["primary_mixed_minus_luna"]["ci95"][1], out["primary_mixed_minus_haiku"]["ci95"][1]]
    out["reading"] = ("mixed beats both" if min(lo) > 0 else "a single-model board beats mixed" if min(hi) < 0 else "mixed does not beat both")
    out["by_correct_posted"] = {s: {k: {"boards": len(v), "board": _mean(x["board_correct"] for x in v)} for k, v in sorted(_group([p[s] for p in pairs], "k_posted").items())}
                                for s in ("luna", "haiku", "mixed")}
    return out


def _group(rows: list[dict], key: str) -> dict:
    g = collections.defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return g


def analyze(rows: list[dict], draws: int) -> dict:
    res: dict = {}
    for (test, ms, part), v in sorted(_group_many(rows).items()):
        fn = {"one_context": one_context, "advocate": advocate, "mixed": mixed}[test]
        res.setdefault(test, {}).setdefault(ms, {})[part] = fn(v, draws)
    return res


def _group_many(rows: list[dict]) -> dict:
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["test"], r["model_set"], r["part"])].append(r)
    return g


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
