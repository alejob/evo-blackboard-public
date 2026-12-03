"""A50's registered analysis (registration: docs/exploratory_a50_screened_time_matched_2026-10-30.md).

    python scripts/a50/analyze_a50.py --runs runs/a50/luna runs/a50/haiku --out docs/a50_data/analysis.json

As A49 (scripts/a49/analyze_a49.py, whose D, curve and block functions are used unchanged), per model:
  PRIMARY      D = board accuracy - accuracy of C's latest round ended at or before T_B (no such round: wrong), task-clustered
               95% interval, 4,000 draws; the reading; SENSITIVITY: pools without a round by T_B excluded
  COMBINED     D over A49's and A50's pools together (docs/a49_data/<model>_rows.jsonl and this run), a task-clustered
               bootstrap over the union of tasks (registered secondary)
  DESCRIPTIVE  each source (ARC-AGI-1 evaluation, ARC-AGI-2 training) separately; C's accuracy after round k against its
               mean elapsed time with the board's point; C's final-round accuracy; the first round reaching the board;
               tokens up to T_B; R_CB at the board's finish; launch, retries, transport, cost
The bootstrap's unit is the ARC task (the 8-character id): problems from one multi-test task are resampled together.
For single-test tasks this is A49's unit."""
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
from scripts.a49.analyze_a49 import ARMS, block, curve, d_of, reading_d  # noqa: E402

DRAWS = 4000
PREDICTION = {"D": {"luna": "above 0, about +3 to +12 points; interval likely to include 0",
                    "haiku": "above 0, about +8 to +18 points; interval above 0"},
              "reading": "model by model: Haiku board ahead at T_B, Luna not distinguished",
              "combined": {"luna": "above 0, interval may include 0", "haiku": "above 0, interval above 0"}}


def by_task(rows: list[dict]) -> list[dict]:
    """The rows with the bootstrap unit set to the ARC task: problem_id becomes the 8-character task id (the problem
    is kept as `problem`)."""
    return [{**r, "problem": r["problem_id"], "problem_id": r["problem_id"][:8]} for r in rows]


def one(run: pathlib.Path, draws: int = DRAWS, a49_rows: pathlib.Path | None = None) -> dict:
    raw = jsonl(run / "rows.jsonl"); att = jsonl(run / "attempts.jsonl"); summ = json.loads((run / "summary.json").read_text())
    ms, price = summ["model_set"], tuple(summ["price_per_million"])
    rows = by_task([r for r in raw if r["T_B"] is not None])
    ok = [a for a in att if a["ok"] and a.get("completion_tokens")]
    by_arm = {arm: [a for a in ok if a["arm"] == arm] for arm in ARMS}
    main = block(rows, draws)
    cv = curve(rows); b_acc = main["accuracy"]["board"]
    reach = next((c for c in cv if c["acc_carried_all_pools"] >= b_acc), None)
    out = {"model_set": ms, "pools": main["pools"], "tasks": main["tasks"], "problems": len({r["problem"] for r in rows}),
           "pools_per_problem": dict(collections.Counter(collections.Counter(r["problem"] for r in rows).values())),
           "run": {k: summ.get(k) for k in ("pools_planned", "pools_run", "pools_skipped", "why_stopped", "pool_concurrency", "calls_final",
                                            "failed_after_retry", "attempts", "attempts_failed", "api_attempts_over_1", "spend_reported_usd",
                                            "spend_estimated_usd_unpriced", "spend_by_arm_usd", "elapsed_minutes", "provider_routing", "salt")},
           "run_window_wall": [min(r["t0_wall"] for r in rows), max(a["end_wall"] for a in att)] if rows else None,
           "primary": {"D": main["D"], "reading": reading_d(main["D"]["ci95"]), "D_excluding_no_answer": main["D_excluding_no_answer"],
                       "pools_without_round_by_T_B": main["pools_without_round_by_T_B"], "accuracy": main["accuracy"]},
           "by_source": {src: block([r for r in rows if r["source"] == src], draws) for src in sorted({r["source"] for r in rows})},
           "secondary": {
               "board_point": {"accuracy": b_acc, "mean_T_B_s": round(sum(r["T_B"] for r in rows) / len(rows), 1),
                               "median_T_B_s": dist([r["T_B"] for r in rows], 1)["median"], "mean_T_P_s": round(sum(r["T_P"] for r in rows) / len(rows), 1)},
               "C_curve": cv,
               "C_reaches_board_accuracy": None if reach is None else {"round": reach["round"], "acc": reach["acc_carried_all_pools"],
                                                                        "mean_elapsed_s": reach["mean_elapsed_s_among_reached"]},
               "C_final_accuracy": main["accuracy"]["C_final"],
               "C_rounds": {**dist([r["c_rounds"] for r in rows], 2), "hist": dict(sorted(collections.Counter(r["c_rounds"] for r in rows).items())),
                            "stopped": dict(collections.Counter(r["c_stopped"] for r in rows))},
               "C_matched_round": {**dist([r["c_tb_round"] for r in rows], 2), "hist": dict(sorted(collections.Counter(r["c_tb_round"] for r in rows).items()))},
               "tokens_by_T_B_per_pool": {"board": round(sum(r["work_B"] for r in rows) / len(rows), 1),
                                          "C_rounds_ended_by_T_B": round(sum(r["work_C_by_TB"] for r in rows) / len(rows), 1),
                                          "C_all_rounds": round(sum(r["work_C_total"] for r in rows) / len(rows), 1)},
               "R_CB_at_board_finish": clustered_stat(rows, ratio(lambda r: r["T_C_stop"], lambda r: r["T_B"]), draws),
               "R_CB_pools_stopped_past_board": round(sum(r["T_C_stop"] for r in rows if r["c_stopped"] == "past_board")
                                                      / max(1e-9, sum(r["T_B"] for r in rows if r["c_stopped"] == "past_board")), 4),
               "seconds": {"T_B": dist([r["T_B"] for r in rows], 1), "T_P": dist([r["T_P"] for r in rows], 1), "T_C_stop": dist([r["T_C_stop"] for r in rows], 1),
                           "C_round1_end": dist([r["c_round_end"][0] for r in rows if r["c_round_end"]], 1)},
               "reasoning_returned_share_C": round(sum(sum(r["c_reasoning_returned"]) for r in rows) / max(1, sum(len(r["c_reasoning_returned"]) for r in rows)), 4)},
           "launch": {"proposer_dispatch_skew_ms": dist([r["proposer_dispatch_skew"] * 1000 for r in rows if r["proposer_dispatch_skew"] is not None], 2),
                      "c_offset_ms": dist([r["c_offset"] * 1000 for r in rows if r["c_offset"] is not None], 2),
                      "deliberator_first_start_after_proposers_ms": dist([r["d_start_after_proposers"][0] * 1000 for r in rows if r["d_start_after_proposers"]], 2),
                      "deliberator_last_start_after_proposers_ms": dist([r["d_start_after_proposers"][1] * 1000 for r in rows if r["d_start_after_proposers"]], 2)},
           "retries": {arm: {"attempts_retried": sum(a["attempt"] > 0 for a in att if a["arm"] == arm),
                             "failed_after_retry": sum(r["failed_after_retry"][arm] for r in rows)} for arm in ARMS},
           "duration_regression": {arm: ols([(a["prompt_tokens"], a["completion_tokens"]) for a in v], [a["duration"] for a in v]) for arm, v in by_arm.items()},
           "transport": {"provider": {arm: dict(collections.Counter(str(a.get("provider")) for a in att if a["arm"] == arm)) for arm in ARMS},
                         "service_tier": {arm: dict(collections.Counter(str(a.get("service_tier")) for a in att if a["arm"] == arm)) for arm in ARMS},
                         "price_ratio": {arm: dist([price_ratio(a, ms, "standard" if ms == "luna" else None, price) for a in v], 3) for arm, v in by_arm.items()}},
           "cost_per_pool_usd": {k: round(sum(r["cost"][k] for r in rows) / len(rows), 5) for k in rows[0]["cost"]} if rows else None}
    if a49_rows is not None and a49_rows.exists():
        old = by_task(jsonl(a49_rows))
        both = old + rows
        out["combined_A49_A50"] = {"pools": len(both), "tasks": len({r["problem_id"] for r in both}),
                                   "tasks_shared": len({r["problem_id"] for r in old} & {r["problem_id"] for r in rows}),
                                   "D": clustered(both, d_of, draws), "reading": reading_d(clustered(both, d_of, draws)["ci95"]),
                                   "accuracy": {"board": round(sum(r["b_correct"] for r in both) / len(both), 4),
                                                "C_at_T_B": round(sum(r["c_tb_correct"] for r in both) / len(both), 4)},
                                   "A49_alone": clustered(old, d_of, draws)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--screen", default="docs/a50_data/screen_results.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = {}
    for run in a.runs:
        summ = json.loads((ROOT / run / "summary.json").read_text())
        r = one(ROOT / run, a.draws, ROOT / "docs/a49_data" / f"{summ['model_set']}_rows.jsonl"); res[r["model_set"]] = r
    cis = {m: res[m]["primary"]["D"]["ci95"] for m in res}
    if len(res) == 2 and all(c[0] > 0 for c in cis.values()):
        overall = "D's interval above 0 on both models: the board has the better answer when it finishes, on unseen tasks"
    else:
        overall = "model by model: " + "; ".join(f"{m} {res[m]['primary']['reading']}" for m in res)
    res["reading"] = overall
    if (ROOT / a.screen).exists():
        sc = json.loads((ROOT / a.screen).read_text())
        res["screen"] = {m: {"classes": v["summary"]["classes"], "spend_reported_usd": v["summary"]["spend_reported_usd"],
                             "calls": v["summary"]["calls_final"], "failed_after_retry": v["summary"]["failed_after_retry"]} for m, v in sc.items()}
    res["prediction"] = {"registered": PREDICTION, "D_point": {m: res[m]["primary"]["D"]["mean"] for m in cis},
                         "combined_point": {m: res[m].get("combined_A49_A50", {}).get("D", {}).get("mean") for m in cis}}
    res["bootstrap"] = {"draws": a.draws, "seed": SEED, "unit": "ARC task (8-character id)",
                        "code": "scripts/a40/analyze_a40.clustered and scripts/a47/analyze_a47.clustered_stat"}
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({m: {"D": res[m]["primary"]["D"], "D_excl": res[m]["primary"]["D_excluding_no_answer"], "acc": res[m]["primary"]["accuracy"],
                          "combined": res[m].get("combined_A49_A50", {}).get("D"), "R_CB": res[m]["secondary"]["R_CB_at_board_finish"]} for m in cis}, indent=1))
    print(res["reading"])


if __name__ == "__main__":
    main()
