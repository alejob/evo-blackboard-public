"""A40 post hoc checks (not registered; added 2026-10-26 after the runs).

    python scripts/a40/posthoc_a40.py --runs runs/a40/luna runs/a40/haiku --out docs/a40_data

1. The registered analysis on the boards with no failed call (analysis_posthoc_no_failed_calls.json).
2. What reviewers 2 to 5 with a readable reply do with the verdict they are shown: how often a right one is dropped
   and a wrong one made right, the level a chain with those fixed rates settles at, and the chain's accuracy after
   each reviewer (reviewer_transitions.json)."""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import analyze  # noqa: E402


def transitions(rows: list[dict]) -> dict:
    out = {}
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["model_set"], r["part"])].append(r)
    for (ms, part), sub in sorted(groups.items()):
        n = collections.Counter()
        for r in sub:
            for k in range(1, len(r["chain_correct"])):
                saw, now = r["chain_saw_correct"][k], r["chain_correct"][k]
                if saw is None or r["chain_kept_verdict"][k] is None:   # nothing shown, or the reply was unreadable
                    continue
                n[("right" if saw else "wrong", bool(now))] += 1
        after = []   # the chain's answer (its latest readable verdict) after each reviewer
        for k in range(len(sub[0]["chain_correct"])):
            after.append(round(sum(bool(r["chain_correct"][max(i for i in range(k + 1) if _readable(r, i))]) for r in sub) / len(sub), 4))
        shown_right, shown_wrong = n[("right", True)] + n[("right", False)], n[("wrong", True)] + n[("wrong", False)]
        drop = n[("right", False)] / shown_right if shown_right else None
        fix = n[("wrong", True)] / shown_wrong if shown_wrong else None
        out.setdefault(ms, {})[part] = {
            "shown_right": shown_right, "dropped": n[("right", False)], "drop_rate": None if drop is None else round(drop, 4),
            "shown_wrong": shown_wrong, "made_right": n[("wrong", True)], "fix_rate": None if fix is None else round(fix, 4),
            "settles_at": round(fix / (fix + drop), 4) if drop is not None and fix is not None and fix + drop > 0 else None,
            "chain_last": round(sum(r["chain_last_correct"] for r in sub) / len(sub), 4), "chain_after_each_reviewer": after}
    return out


def _readable(r: dict, j: int) -> bool:
    """Whether reviewer j's reply counts as the chain's verdict. A reviewer shown a verdict has chain_kept_verdict None
    only when its reply was unreadable. Where nothing was shown (every earlier reply unreadable) the answer is False
    either way, so those count as readable."""
    return j == 0 or r["chain_kept_verdict"][j] is not None or r["chain_saw_correct"][j] is None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for d in a.runs for l in open(pathlib.Path(d) / "rows.jsonl") if l.strip()]
    clean = [r for r in rows if r["failed"]["judges"] == 0 and r["failed"]["reviewers"] == 0]
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"no_failed_calls": analyze(clean, a.draws), "reviewer_transitions": transitions(rows)}
    (out / "analysis_posthoc_no_failed_calls.json").write_text(json.dumps(res["no_failed_calls"], indent=1))
    (out / "reviewer_transitions.json").write_text(json.dumps(res["reviewer_transitions"], indent=1))
    print(json.dumps(res["reviewer_transitions"], indent=1))


if __name__ == "__main__":
    main()
