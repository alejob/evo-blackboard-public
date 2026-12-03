"""A41 registered analysis: the board's five judges against one judge thinking longer, on A40's boards.

    python scripts/a41/analyze_a41.py --runs runs/a41/luna_high runs/a41/luna_xhigh runs/a41/haiku_high runs/a41/haiku_matched \
        --out docs/a41_data/analysis.json

Per model and part (task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code):
  primary    board accuracy minus the long judge's, on the same boards, at the setting whose mean output tokens come
             closest to the five board judges' together (the matched setting); the other setting is reported beside it
  secondary  long judge minus judge 1 at medium effort (A40); the chain (A40) against the long judge; tokens per call;
             by benchmark and by the number of correct posted answers; failed and length-out calls."""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import clustered  # noqa: E402


def _mean(xs) -> float | None:
    xs = [float(x) for x in xs]
    return round(sum(xs) / len(xs), 4) if xs else None


def one(rows_by_setting: dict[str, list[dict]], draws: int) -> dict:
    any_rows = next(iter(rows_by_setting.values()))
    board_out = _mean(r["board_tokens"]["completion"] for r in any_rows)
    tok = {s: _mean(r["long_tokens"]["completion"] for r in rows if not r["long_failed"]) or 0.0 for s, rows in rows_by_setting.items()}
    matched = min(tok, key=lambda s: (abs(tok[s] - board_out), s))
    out = {"boards": len(any_rows), "tasks": len({r["problem_id"] for r in any_rows}), "matched_setting": matched,
           "output_tokens_per_board": {"board_five_judges": board_out, "judge1_medium": _mean(r["judge1_tokens"]["completion"] for r in any_rows),
                                       **{f"long_{s}": tok[s] for s in tok}},
           "accuracy": {"board": _mean(r["board_correct"] for r in any_rows), "judge1_medium": _mean(r["judge1_correct"] for r in any_rows),
                        "chain_last": _mean(r["chain_last_correct"] for r in any_rows), "chain_vote": _mean(r["chain_vote_correct"] for r in any_rows),
                        **{f"long_{s}": _mean(r["long_correct"] for r in rows) for s, rows in rows_by_setting.items()}},
           "settings": {}}
    for s, rows in rows_by_setting.items():
        out["settings"][s] = {
            "board_minus_long": clustered(rows, lambda r: r["board_correct"] - r["long_correct"], draws),
            "long_minus_judge1": clustered(rows, lambda r: r["long_correct"] - r["judge1_correct"], draws),
            "chain_last_minus_long": clustered(rows, lambda r: r["chain_last_correct"] - r["long_correct"], draws),
            "chain_vote_minus_long": clustered(rows, lambda r: r["chain_vote_correct"] - r["long_correct"], draws),
            "failed_calls": sum(r["long_failed"] for r in rows),
            "by_benchmark": {b: {"boards": len(v), "board": _mean(r["board_correct"] for r in v), "long": _mean(r["long_correct"] for r in v)}
                             for b, v in sorted(_group(rows, "source").items())},
            "by_correct_posted": {k: {"boards": len(v), "board": _mean(r["board_correct"] for r in v), "long": _mean(r["long_correct"] for r in v),
                                      "judge1": _mean(r["judge1_correct"] for r in v)} for k, v in sorted(_group(rows, "k_posted").items())}}
    out["primary_board_minus_long_matched"] = out["settings"][matched]["board_minus_long"]
    return out


def _group(rows: list[dict], key: str) -> dict:
    g = collections.defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return g


def analyze(rows: list[dict], draws: int) -> dict:
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[(r["model_set"], r["part"])][r["setting"]].append(r)
    res: dict = {}
    for (ms, part), settings in sorted(by.items()):
        keys = [{(r["problem_id"], str(r["board"])) for r in v} for v in settings.values()]
        if any(k != keys[0] for k in keys):
            raise SystemExit(f"{ms} {part}: the settings ran on different boards")
        res.setdefault(ms, {})[part] = one(dict(sorted(settings.items())), draws)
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
