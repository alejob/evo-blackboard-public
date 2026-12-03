"""A47 post hoc, NOT REGISTERED (computed after the registered analysis): how much of the result comes from failed
attempts, which the registered metric counts (their time is real latency) and the token proxy does not.

    python scripts/a47/posthoc_failures.py --runs runs/a47/luna runs/a47/haiku --out docs/a47_data/posthoc_failures.json

Per model: the failed attempts by arm and kind (output-limit length-outs, provider errors) with their seconds; and R,
R_tok and R / R_tok (the registered statistics and bootstrap, `analyze_a47.clustered_stat`) on the boards where no
attempt of either arm failed."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a47.analyze_a47 import c_tokens, clustered_stat, g_tokens, jsonl, r_over_rtok, ratio  # noqa: E402


def kind(a: dict) -> str:
    e = a.get("error") or ""
    return "length_out" if "'length'" in e else "provider_error"


def one(run: pathlib.Path) -> dict:
    rows = jsonl(run / "rows.jsonl"); att = jsonl(run / "attempts.jsonl")
    failed = [a for a in att if not a["ok"]]
    bad = {(a["problem_id"], str(a["board"])) for a in failed}
    clean = [r for r in rows if (r["problem_id"], str(r["board"])) not in bad]
    by = collections.defaultdict(list)
    for a in failed:
        by[(a["arm"], kind(a))].append(a["duration"])
    out = {"failed_attempts": {f"{arm}_{k}": {"n": len(v), "seconds_total": round(sum(v), 1), "seconds_max": round(max(v), 1)}
                               for (arm, k), v in sorted(by.items())},
           "boards_with_a_failed_attempt": len(bad), "clean_boards": len(clean)}
    if len({r["problem_id"] for r in clean}) > 1:
        out["clean"] = {"R_seconds": clustered_stat(clean, ratio(lambda r: r["T_C"], lambda r: r["T_G"])),
                        "R_tok": clustered_stat(clean, ratio(c_tokens, g_tokens)),
                        "R_over_R_tok": clustered_stat(clean, r_over_rtok)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"NOT_REGISTERED": "post hoc, computed after the registered analysis"}
    for run in a.runs:
        ms = json.loads((ROOT / run / "summary.json").read_text())["model_set"]
        res[ms] = one(ROOT / run)
    (ROOT / a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
