"""A25 descriptive (not registered): how often each member's own answer is exact, the plain board's 5 deliberators against
the advocate board's 4 deciders, by environment and by the board's leader and whether the right answer is on the board.
Reads the run's calls.jsonl (kept with the run, not in docs/a25_data).
Usage: role_accuracy.py --run DIR [--out FILE]"""
from __future__ import annotations
import argparse, collections, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / a.run / "rows.jsonl")]
    calls = collections.defaultdict(list)
    for l in open(ROOT / a.run / "calls.jsonl"):
        c = json.loads(l)
        if c["role"] in ("deliberator", "decider"):   # the advocate posts an objection, not a grid
            calls[(c["env"], c["problem_id"], c["pool"], c["institution"], c["role"])].append(c["exact"])
    res = {"note": __doc__.split("\n")[0]}
    for env in ("trap", "reliable"):
        e = {}
        for name, keep in (("lead_right", lambda r: r["lead_correct"]),
                           ("lead_wrong_right_answer_posted", lambda r: not r["lead_correct"] and any(r["posted_exact"])),
                           ("lead_wrong_right_answer_absent", lambda r: not r["lead_correct"] and not any(r["posted_exact"]))):
            S = [r for r in rows if r["env"] == env and keep(r)]
            if not S:
                e[name] = {"boards": 0}
                continue
            share = lambda inst, role: round(sum(  # noqa: E731
                sum(x) / len(x) for x in (calls[(r["env"], r["problem_id"], r["pool"], inst, role)] for r in S)) / len(S), 3)
            e[name] = {"boards": len(S), "plain_deliberators_exact": share("plain", "deliberator"),
                       "advocate_board_deciders_exact": share("advocate", "decider")}
        res[env] = e
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
