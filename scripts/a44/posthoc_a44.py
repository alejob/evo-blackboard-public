"""A44 checks added after the runs (2026-10-27; not registered). Task-clustered bootstrap as the registered analysis
(A40's code, 10,000 resamples, seed 20261026).

  chair_minus_second   the second round's first judge alone minus the second round's vote (prediction 5)
  resend_change        the largest change, in points, of any registered difference between the rows rebuilt with the
                       resent calls and the registered run's rows

    python scripts/a44/posthoc_a44.py --runs runs/a44/luna runs/a44/haiku --out docs/a44_data/posthoc.json"""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import clustered  # noqa: E402
from scripts.a44.analyze_a44 import diffs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res: dict = {}
    for d in map(pathlib.Path, a.runs):
        load = lambda p: [json.loads(l) for l in open(p) if l.strip()]  # noqa: E731
        rows, before = load(d / "rows.jsonl"), (load(d / "rows_before_resend.jsonl") if (d / "rows_before_resend.jsonl").exists() else None)
        g, gb = collections.defaultdict(list), collections.defaultdict(list)
        for r in rows:
            g[r["part"]].append(r)
        for r in before or []:
            gb[r["part"]].append(r)
        for part, v in sorted(g.items()):
            out = {"chair_minus_second": clustered(v, lambda r: r["chair_correct"] - r["second_correct"], a.draws)}
            if before:
                now, then = diffs(v, a.draws), diffs(gb[part], a.draws)
                out["resend_change_points"] = round(100 * max(abs(now[k]["mean"] - then[k]["mean"]) for k in now), 2)
            res.setdefault(v[0]["model_set"], {})[part] = out
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
