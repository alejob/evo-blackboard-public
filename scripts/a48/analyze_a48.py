"""A48's registered analysis (registration: docs/exploratory_a48_end_to_end_timed_2026-10-29.md).

    python scripts/a48/analyze_a48.py --runs runs/a48/luna runs/a48/haiku --out docs/a48_data/analysis.json

Inputs per model (runs/ is gitignored): rows.jsonl (one row per pool, with T_V, T_B, T_C and T_S in seconds),
attempts.jsonl (one timed record per attempt) and summary.json, all written by scripts/a48/end_to_end.py.

Per model:
  PRIMARY     R_CB = sum T_C / sum T_B (ratio of means) with a task-clustered 95% interval; S_CB = share of pools with
              T_C > T_B, with interval
  SECONDARY   R_BV = sum T_B / sum T_V (the speed cost of the division of roles against flat voting); R_CV; mean and
              median T_V, T_B, T_C, T_S (and the proposer stage T_P); output tokens (work) per arm and work / span; accuracy
              of V, B, C (final) and S (round 1) with B - V, B - C and C - S intervals (descriptive); C's tokens against
              its budget; rounds used
  checks      launch (the solvers' dispatch skew, C's offset, the deliberators' start after the last proposer returned);
              retries and failures; provider, service tier and the price ratio by arm (A47's); duration on tokens by
              arm (A47's least squares)
Bootstrap: A40's (scripts/a40/analyze_a40.clustered: whole tasks resampled with replacement from the sorted task list,
random.Random(20261026), 10,000 draws); ratio statistics use A47's clustered_stat, which draws exactly the same tasks,
draw for draw."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import SEED, clustered  # noqa: E402
from scripts.a47.analyze_a47 import DRAWS, clustered_stat, dist, jsonl, ols, price_ratio, ratio  # noqa: E402

ARMS = ("V", "B", "C", "S")
ATTEMPT_ARMS = ("solver", "deliberator", "conversation")
# The predictions written in the registration before any paid call (direction of the point estimate).
PREDICTION = {"R_CB": {"luna": "near 1, no confident direction (point about 0.8 to 1.25, interval including 1)",
                        "haiku": "below 1 (about 0.65 to 0.85)"},
              "R_BV": {"luna": "above 1 (about 1.4 to 1.6)", "haiku": "above 1 (about 1.4 to 1.6)"},
              "R_CV": {"luna": "above 1 (about 1.4)", "haiku": "close to 1 (about 1.0 to 1.2)"},
              "reading": "mixed or not distinguished"}


def reading_cb(ci: list[float]) -> str:
    return "board faster (R_CB above 1)" if ci[0] > 1 else "conversation faster (R_CB below 1)" if ci[1] < 1 else "not distinguished"


def T(arm: str):
    return lambda r: r["T_" + arm]


def one(run: pathlib.Path, draws: int = DRAWS) -> dict:
    rows = jsonl(run / "rows.jsonl"); att = jsonl(run / "attempts.jsonl"); summ = json.loads((run / "summary.json").read_text())
    ms, price = summ["model_set"], tuple(summ["price_per_million"])
    rows = [r for r in rows if all(r["T_" + a] is not None for a in ("V", "B", "C"))]
    ok = [a for a in att if a["ok"] and a.get("completion_tokens")]
    by_arm = {arm: [a for a in ok if a["arm"] == arm] for arm in ATTEMPT_ARMS}
    R_CB = clustered_stat(rows, ratio(T("C"), T("B")), draws)
    R_BV = clustered_stat(rows, ratio(T("B"), T("V")), draws)
    R_CV = clustered_stat(rows, ratio(T("C"), T("V")), draws)
    work = {a: sum(r["work_" + a] for r in rows) for a in ARMS}
    span = {a: sum((r["T_" + a] or 0) for r in rows) for a in ARMS}
    acc = {a: round(sum(bool(r[a.lower() + "_correct"]) for r in rows) / len(rows), 4) for a in ARMS}
    diff = lambda x, y: clustered(rows, lambda r: int(bool(r[x.lower() + "_correct"])) - int(bool(r[y.lower() + "_correct"])), draws)  # noqa: E731
    out = {"model_set": ms, "pools": len(rows), "tasks": len({r["problem_id"] for r in rows}),
           "pools_per_task": dict(collections.Counter(collections.Counter(r["problem_id"] for r in rows).values())),
           "pools_without_answered_round": sum(not r["c_answered"] for r in rows),
           "run": {k: summ.get(k) for k in ("pools_planned", "pools_run", "pools_skipped", "why_stopped", "pool_concurrency", "calls_final",
                                            "failed_after_retry", "attempts", "attempts_failed", "api_attempts_over_1", "spend_reported_usd",
                                            "spend_estimated_usd_unpriced", "spend_by_arm_usd", "elapsed_minutes", "provider_routing", "salt")},
           "run_window_wall": [min(r["t0_wall"] for r in rows), max(a["end_wall"] for a in att)] if rows else None,
           "primary": {"R_CB": R_CB, "reading": reading_cb(R_CB["ci95"]),
                       "S_CB_share_conversation_longer": clustered(rows, lambda r: r["T_C"] > r["T_B"], draws)},
           "secondary": {
               "R_BV": R_BV, "R_CV": R_CV,
               "seconds": {a: dist([r["T_" + a] for r in rows], 1) for a in ("V", "B", "C", "S", "P")},
               "work_output_tokens": {a: {"total": work[a], "per_pool": round(work[a] / len(rows), 1)} for a in ARMS},
               "work_ratio": {"B_over_V": clustered_stat(rows, ratio(lambda r: r["work_B"], lambda r: r["work_V"]), draws),
                              "C_over_B": clustered_stat(rows, ratio(lambda r: r["work_C"], lambda r: r["work_B"]), draws)},
               "work_per_span_tokens_per_s": {a: round(work[a] / span[a], 1) if span[a] else None for a in ARMS},
               "work_all_attempts_per_pool": {k: round(sum(r["work_all_attempts"][k] for r in rows) / len(rows), 1)
                                              for k in ("solvers", "proposers", "deliberators", "conversation")},
               "accuracy": {**acc, "B_minus_V": diff("B", "V"), "B_minus_C": diff("B", "C"), "C_minus_S": diff("C", "S"),
                            "solo_rate_solvers": round(sum(sum(r["solvers_correct"]) for r in rows) / (10 * len(rows)), 4),
                            "deliberator_rate": round(sum(sum(r["deliberators_correct"]) for r in rows) / (5 * len(rows)), 4)},
               "conversation_budget": {
                   "rounds": dist([r["c_rounds"] for r in rows], 2),
                   "rounds_hist": dict(sorted(collections.Counter(r["c_rounds"] for r in rows).items())),
                   "stopped": dict(collections.Counter(r["c_stopped"] for r in rows)),
                   "reached_target_share": round(sum(r["c_reached_target"] for r in rows) / len(rows), 4),
                   "tokens_over_budget": dist([r["work_C"] / r["c_target"] for r in rows if r["c_target"]], 3),
                   "sum_tokens_over_sum_budget": round(sum(r["work_C"] for r in rows) / max(1, sum(r["c_target"] for r in rows)), 4),
                   "rounds_discarded": sum(r["c_rounds_discarded"] for r in rows),
                   "reasoning_carried_share": round(sum(bool(r["c_reasoning_carried"]) for r in rows if r["c_reasoning_carried"] is not None)
                                                    / max(1, sum(r["c_reasoning_carried"] is not None for r in rows)), 4),
                   "output_by_round": {str(t): dist([r["c_turn_completion"][t - 1] for r in rows if len(r["c_turn_completion"]) >= t], 0)
                                       for t in range(1, 9)}}},
           "launch": {"solver_dispatch_skew_ms": dist([r["solver_dispatch_skew"] * 1000 for r in rows], 2),
                      "c_offset_ms": dist([r["c_offset"] * 1000 for r in rows if r["c_offset"] is not None], 2),
                      "deliberator_first_start_after_proposers_ms": dist([r["d_start_after_proposers"][0] * 1000 for r in rows if r["d_start_after_proposers"]], 2),
                      "deliberator_last_start_after_proposers_ms": dist([r["d_start_after_proposers"][1] * 1000 for r in rows if r["d_start_after_proposers"]], 2),
                      "deliberators_started_before_solvers_5_to_9_ended_share": round(sum(
                          (r["T_P"] + r["d_start_after_proposers"][1]) < max(e for e in r["solver_end"][5:] if e is not None)
                          for r in rows if r["d_start_after_proposers"]) / len(rows), 4)},
           "retries": {arm: {"attempts_retried": sum(a["attempt"] > 0 for a in att if a["arm"] == arm),
                             "failed_after_retry": sum(r["failed_after_retry"][arm] for r in rows)} for arm in ATTEMPT_ARMS},
           "call_seconds": {arm: dist([a["duration"] for a in v], 1) for arm, v in by_arm.items()},
           "duration_regression": {arm: ols([(a["prompt_tokens"], a["completion_tokens"]) for a in v], [a["duration"] for a in v])
                                   for arm, v in by_arm.items()},
           "decode_speed_tokens_per_s": {arm: dist([a["completion_tokens"] / a["duration"] for a in v], 1) for arm, v in by_arm.items()},
           "transport": {"provider": {arm: dict(collections.Counter(str(a.get("provider")) for a in att if a["arm"] == arm)) for arm in ATTEMPT_ARMS},
                         "service_tier": {arm: dict(collections.Counter(str(a.get("service_tier")) for a in att if a["arm"] == arm)) for arm in ATTEMPT_ARMS},
                         "price_ratio": {arm: dist([price_ratio(a, ms, "standard" if ms == "luna" else None, price) for a in v], 3)
                                         for arm, v in by_arm.items()}},
           "cost_per_pool_usd": {k: round(sum(r["cost"][k] for r in rows) / len(rows), 5) for k in rows[0]["cost"]} if rows else None}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = {}
    for run in a.runs:
        r = one(ROOT / run, a.draws); res[r["model_set"]] = r
    cis = [res[m]["primary"]["R_CB"]["ci95"] for m in res]
    if len(res) == 2 and all(c[0] > 1 for c in cis):
        overall = ("R_CB interval above 1 on both models: the evolved board, timed from the raw task, answers faster than one "
                   "agent reasoning serially")
    elif len(res) == 2 and all(c[1] < 1 for c in cis):
        overall = ("R_CB interval below 1 on both models: the board's two stages give the speed advantage back; the speed "
                   "thesis holds for flat parallel groups but not for the role-divided board")
    else:
        overall = "mixed or not distinguished, reported model by model: " + "; ".join(f"{m} {res[m]['primary']['reading']}" for m in res)
    res["reading"] = overall
    res["prediction"] = {"registered": PREDICTION,
                         "R_CB_point": {m: res[m]["primary"]["R_CB"]["mean"] for m in res if m in ("luna", "haiku")},
                         "R_BV_point": {m: res[m]["secondary"]["R_BV"]["mean"] for m in res if m in ("luna", "haiku")}}
    res["bootstrap"] = {"draws": a.draws, "seed": SEED, "unit": "task",
                        "code": "scripts/a40/analyze_a40.clustered and scripts/a47/analyze_a47.clustered_stat"}
    pathlib.Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({m: {"R_CB": res[m]["primary"]["R_CB"], "S_CB": res[m]["primary"]["S_CB_share_conversation_longer"]["mean"],
                          "R_BV": res[m]["secondary"]["R_BV"], "R_CV": res[m]["secondary"]["R_CV"]}
                      for m in res if isinstance(res[m], dict) and "primary" in res[m]}, indent=1))
    print(res["reading"])


if __name__ == "__main__":
    main()
