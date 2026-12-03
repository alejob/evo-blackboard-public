"""A25 descriptive breakdowns (written after launch, before the results were read; NOT part of the registered endpoints or
the go rule, which live in analyze_a25.py).

Per environment: the advocate's edge split by whether the board's leading answer is right, and by whether the right
answer is on the board at all (any of the 5 posted proposals exact), with the same task-clustered bootstrap as
analyze_a25.py; a per-task table; and the tokens each institution spends per board.
Usage: describe_a25.py --run DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, statistics as st, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a25.analyze_a25 import ROOT, block


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / a.run / "rows.jsonl")]
    res = {"note": __doc__.split("\n")[0]}
    for env in ("trap", "reliable"):
        R = [r for r in rows if r["env"] == env]
        e = {}
        for name, keep in (("lead_right", lambda r: r["lead_correct"]), ("lead_wrong", lambda r: not r["lead_correct"]),
                           ("lead_wrong_right_answer_posted", lambda r: not r["lead_correct"] and any(r["posted_exact"])),
                           ("lead_wrong_right_answer_absent", lambda r: not r["lead_correct"] and not any(r["posted_exact"]))):
            S = [r for r in R if keep(r)]
            e[name] = block(S) if S else {"boards": 0}
        e["share_right_answer_posted"] = round(sum(1 for r in R if any(r["posted_exact"])) / max(1, len(R)), 3)
        per_task = []
        for t in sorted({r["problem_id"] for r in R}):
            T = [r for r in R if r["problem_id"] == t]
            per_task.append({"task": t, "source": T[0]["source"], "boards": len(T),
                             "share_lead_wrong": round(sum(not r["lead_correct"] for r in T) / len(T), 2),
                             "share_right_answer_posted": round(sum(any(r["posted_exact"]) for r in T) / len(T), 2),
                             "plain": round(st.mean(r["plain"] for r in T), 2), "advocate": round(st.mean(r["advocate"] for r in T), 2),
                             "advocate_minus_plain": round(st.mean(r["advocate"] - r["plain"] for r in T), 2)})
        e["per_task"] = per_task
        e["tokens_per_board"] = {inst: {k: round(st.mean(r["tokens"][inst][k] for r in R)) for k in ("prompt", "completion")}
                                 for inst in ("plain", "advocate")}
        res[env] = e
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
