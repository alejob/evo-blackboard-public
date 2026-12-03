"""A49's registered analysis (registration: docs/exploratory_a49_time_matched_2026-10-29.md).

    python scripts/a49/analyze_a49.py --runs runs/a49/luna runs/a49/haiku --out docs/a49_data/analysis.json

Per model:
  PRIMARY      D = board accuracy - accuracy of C's latest round that ended at or before T_B (no such round: wrong), with
               a task-clustered 95% interval (4,000 draws); the reading
  SENSITIVITY  D on the pools where some round of C had ended by T_B
  DESCRIPTIVE  accuracies (board, C at T_B, C at its final round); C's accuracy after round k against its mean elapsed
               time, with the board's (accuracy, mean T_B) point; the first round at which C's accuracy reaches the
               board's, and the mean time to that round; output tokens by each arm up to T_B; R_CB at the board's finish
               (sum of the end of C's stopping round / sum T_B); Haiku's two benchmarks separately; launch, retries,
               transport and price checks
Bootstrap: A40's `clustered` (whole tasks resampled with replacement from the sorted task list, random.Random(20261026))
for means, and A47's `clustered_stat` (the same draws) for ratios, at 4,000 draws."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import SEED, clustered  # noqa: E402
from scripts.a47.analyze_a47 import clustered_stat, dist, jsonl, ols, price_ratio, ratio  # noqa: E402

DRAWS = 4000
ARMS = ("solver", "deliberator", "conversation")
PREDICTION = {"D": {"luna": "above 0, about +10 to +25 points, interval above 0", "haiku": "above 0, about +10 to +25 points, interval above 0 "
                     "(the less certain of the two: fewer pools, two benchmarks)"},
              "reading": "D's interval above 0 on both models (the refined speed thesis holds)"}


def reading_d(ci: list[float]) -> str:
    return "board ahead at T_B (D above 0)" if ci[0] > 0 else "conversation ahead at T_B (D below 0)" if ci[1] < 0 else "not distinguished"


def d_of(r: dict) -> int:
    return int(bool(r["b_correct"])) - int(bool(r["c_tb_correct"]))


def answer_by_round(r: dict, k: int) -> bool:
    """C's answer as of round k: round min(k, last answered round); no answered round: wrong."""
    xs = r["c_round_correct"]
    return bool(xs) and bool(xs[min(k, len(xs)) - 1])


def curve(rows: list[dict]) -> list[dict]:
    out = []
    for k in range(1, 17):
        reached = [r for r in rows if r["c_rounds"] >= k]
        if not reached:
            break
        out.append({"round": k, "pools_reached": len(reached),
                    "acc_carried_all_pools": round(sum(answer_by_round(r, k) for r in rows) / len(rows), 4),
                    "acc_among_reached": round(sum(r["c_round_correct"][k - 1] for r in reached) / len(reached), 4),
                    "mean_elapsed_s_among_reached": round(sum(r["c_round_end"][k - 1] for r in reached) / len(reached), 1),
                    "median_elapsed_s_among_reached": round(sorted(r["c_round_end"][k - 1] for r in reached)[len(reached) // 2], 1)})
    return out


def block(rows: list[dict], draws: int) -> dict:
    """The primary, the sensitivity and the accuracies on a set of pools."""
    ans = [r for r in rows if r["c_tb_answered"]]
    return {"pools": len(rows), "tasks": len({r["problem_id"] for r in rows}),
            "D": clustered(rows, d_of, draws),
            "D_excluding_no_answer": clustered(ans, d_of, draws) if len({r["problem_id"] for r in ans}) > 1 else None,
            "pools_without_round_by_T_B": len(rows) - len(ans),
            "accuracy": {"board": round(sum(r["b_correct"] for r in rows) / len(rows), 4),
                         "C_at_T_B": round(sum(r["c_tb_correct"] for r in rows) / len(rows), 4),
                         "C_final": round(sum(r["c_final_correct"] for r in rows) / len(rows), 4),
                         "C_at_T_B_answered_only": round(sum(r["c_tb_correct"] for r in ans) / max(1, len(ans)), 4),
                         "board_answered_only": round(sum(r["b_correct"] for r in ans) / max(1, len(ans)), 4)}}


def one(run: pathlib.Path, draws: int = DRAWS) -> dict:
    rows = jsonl(run / "rows.jsonl"); att = jsonl(run / "attempts.jsonl"); summ = json.loads((run / "summary.json").read_text())
    ms, price = summ["model_set"], tuple(summ["price_per_million"])
    rows = [r for r in rows if r["T_B"] is not None]
    ok = [a for a in att if a["ok"] and a.get("completion_tokens")]
    by_arm = {arm: [a for a in ok if a["arm"] == arm] for arm in ARMS}
    main = block(rows, draws)
    cv = curve(rows); b_acc = main["accuracy"]["board"]
    reach = next((c for c in cv if c["acc_carried_all_pools"] >= b_acc), None)
    out = {"model_set": ms, **{k: main[k] for k in ("pools", "tasks")},
           "pools_per_task": dict(collections.Counter(collections.Counter(r["problem_id"] for r in rows).values())),
           "run": {k: summ.get(k) for k in ("pools_planned", "pools_run", "pools_skipped", "why_stopped", "pool_concurrency", "calls_final",
                                            "failed_after_retry", "attempts", "attempts_failed", "api_attempts_over_1", "spend_reported_usd",
                                            "spend_estimated_usd_unpriced", "spend_by_arm_usd", "elapsed_minutes", "provider_routing", "salt")},
           "run_window_wall": [min(r["t0_wall"] for r in rows), max(a["end_wall"] for a in att)] if rows else None,
           "primary": {"D": main["D"], "reading": reading_d(main["D"]["ci95"]), "D_excluding_no_answer": main["D_excluding_no_answer"],
                       "pools_without_round_by_T_B": main["pools_without_round_by_T_B"], "accuracy": main["accuracy"]},
           "by_benchmark": {src: block([r for r in rows if r["source"] == src], draws)
                            for src in sorted({r["source"] for r in rows})} if len({r["source"] for r in rows}) > 1 else None,
           "secondary": {
               "board_point": {"accuracy": b_acc, "mean_T_B_s": round(sum(r["T_B"] for r in rows) / len(rows), 1),
                               "median_T_B_s": dist([r["T_B"] for r in rows], 1)["median"], "mean_T_P_s": round(sum(r["T_P"] for r in rows) / len(rows), 1)},
               "C_curve": cv,
               "C_reaches_board_accuracy": None if reach is None else {"round": reach["round"], "acc": reach["acc_carried_all_pools"],
                                                                        "mean_elapsed_s": reach["mean_elapsed_s_among_reached"]},
               "C_final_accuracy": main["accuracy"]["C_final"],
               "C_rounds": {**dist([r["c_rounds"] for r in rows], 2), "hist": dict(sorted(collections.Counter(r["c_rounds"] for r in rows).items())),
                            "stopped": dict(collections.Counter(r["c_stopped"] for r in rows))},
               "C_matched_round": {**dist([r["c_tb_round"] for r in rows], 2),
                                   "hist": dict(sorted(collections.Counter(r["c_tb_round"] for r in rows).items()))},
               "tokens_by_T_B_per_pool": {"board": round(sum(r["work_B"] for r in rows) / len(rows), 1),
                                          "C_rounds_ended_by_T_B": round(sum(r["work_C_by_TB"] for r in rows) / len(rows), 1),
                                          "C_all_rounds": round(sum(r["work_C_total"] for r in rows) / len(rows), 1)},
               "R_CB_at_board_finish": clustered_stat(rows, ratio(lambda r: r["T_C_stop"], lambda r: r["T_B"]), draws),
               "seconds": {"T_B": dist([r["T_B"] for r in rows], 1), "T_P": dist([r["T_P"] for r in rows], 1),
                           "T_C_stop": dist([r["T_C_stop"] for r in rows], 1),
                           "C_round1_end": dist([r["c_round_end"][0] for r in rows if r["c_round_end"]], 1)},
               "C_output_by_round": {str(k): dist([r["c_round_completion"][k - 1] for r in rows if len(r["c_round_completion"]) >= k], 0)
                                     for k in range(1, 17) if any(len(r["c_round_completion"]) >= k for r in rows)},
               "reasoning_returned_share_C": round(sum(sum(r["c_reasoning_returned"]) for r in rows) / max(1, sum(len(r["c_reasoning_returned"]) for r in rows)), 4)},
           "launch": {"proposer_dispatch_skew_ms": dist([r["proposer_dispatch_skew"] * 1000 for r in rows if r["proposer_dispatch_skew"] is not None], 2),
                      "c_offset_ms": dist([r["c_offset"] * 1000 for r in rows if r["c_offset"] is not None], 2),
                      "deliberator_first_start_after_proposers_ms": dist([r["d_start_after_proposers"][0] * 1000 for r in rows if r["d_start_after_proposers"]], 2),
                      "deliberator_last_start_after_proposers_ms": dist([r["d_start_after_proposers"][1] * 1000 for r in rows if r["d_start_after_proposers"]], 2)},
           "retries": {arm: {"attempts_retried": sum(a["attempt"] > 0 for a in att if a["arm"] == arm),
                             "failed_after_retry": sum(r["failed_after_retry"][arm] for r in rows)} for arm in ARMS},
           "duration_regression": {arm: ols([(a["prompt_tokens"], a["completion_tokens"]) for a in v], [a["duration"] for a in v]) for arm, v in by_arm.items()},
           "decode_speed_tokens_per_s": {arm: dist([a["completion_tokens"] / a["duration"] for a in v], 1) for arm, v in by_arm.items()},
           "transport": {"provider": {arm: dict(collections.Counter(str(a.get("provider")) for a in att if a["arm"] == arm)) for arm in ARMS},
                         "service_tier": {arm: dict(collections.Counter(str(a.get("service_tier")) for a in att if a["arm"] == arm)) for arm in ARMS},
                         "price_ratio": {arm: dist([price_ratio(a, ms, "standard" if ms == "luna" else None, price) for a in v], 3) for arm, v in by_arm.items()}},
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
    cis = {m: res[m]["primary"]["D"]["ci95"] for m in res}
    if len(res) == 2 and all(c[0] > 0 for c in cis.values()):
        overall = "D's interval above 0 on both models: the board has the better answer when it finishes, on new tasks (the refined speed thesis holds)"
    else:
        overall = "model by model: " + "; ".join(f"{m} {res[m]['primary']['reading']}" for m in res)
    res["reading"] = overall
    res["prediction"] = {"registered": PREDICTION, "D_point": {m: res[m]["primary"]["D"]["mean"] for m in cis}}
    res["bootstrap"] = {"draws": a.draws, "seed": SEED, "unit": "task", "code": "scripts/a40/analyze_a40.clustered and scripts/a47/analyze_a47.clustered_stat"}
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({m: {"D": res[m]["primary"]["D"], "D_excl": res[m]["primary"]["D_excluding_no_answer"], "acc": res[m]["primary"]["accuracy"],
                          "R_CB": res[m]["secondary"]["R_CB_at_board_finish"]} for m in cis}, indent=1))
    print(res["reading"])


if __name__ == "__main__":
    main()
