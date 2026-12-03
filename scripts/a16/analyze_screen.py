"""A16 step 2: read the second-model screen (registered in docs/exploratory_a16_second_model_screen_2026-09-30.md
before any screen call). For each model: failures, length-outs, rate-limit events, tokens, seconds and cost per call;
solo rate overall and by cell; in-between tasks (solved in 1 to 3 of 4 attempts); answer diversity; rank agreement
with GPT-6 Luna's solo rate on the same tasks; the registered usability verdict and choice.
Usage: analyze_screen.py --runs NAME=DIR [NAME=DIR ...] [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[2]
POOL = json.loads((ROOT / "scripts/a16/screen_pool.json").read_text())
LUNA_OUT_PER_CALL = 6602          # GPT-6 Luna, A10 calibration, ARC-AGI-1 hard pool, mean completion tokens per call
LUNA_TOKEN_ESTIMATE_10_25 = {     # handoff 2026-09-30 section 4: 10- and 25-agent replication at Luna 6's token use
    "google/gemma-4-31b-it": (0.14, 0.40, 948.0), "qwen/qwen3.8-flash": (0.15, 0.47, 1079.0),
    # amendment 1: Luna 6's measured 10- and 25-agent token use (2,423 M in, 1,523 M out) at Gemini list prices
    "google/gemini-3.8-flash": (0.75, 3.75, 7527.0), "google/gemini-3.1-flash-lite": (0.25, 1.50, 2890.0),
    # A20 (registered 2026-10-03, before any full screen call): the same Luna 6 token use at the pinned providers' list
    # prices, DeepInfra fp8 for Qwen 3.5 397B and Crusoe bf16 for Kimi K2.6. Used only for the choice rule's tie-break;
    # a third-layer replication would run on rented GPUs, not through the API.
    "qwen/qwen3.5-397b-a17b": (0.45, 3.00, 5659.0), "moonshotai/kimi-k2.6": (0.70, 3.50, 7027.0),
    # A29 (registered 2026-10-07, before any full screen call): the same Luna 6 token use at Claude Haiku 5.5's list
    # price for prompts under 100,000 tokens, which equals Luna's ($0.10 / $0.50).
    "anthropic/claude-haiku-5.5": (0.10, 0.50, 1004.0)}
LUNA_TOKENS_M = (8271.0, 3952.0)  # Luna 6 program tokens (input, output), millions; sets the output share of cost


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y); mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry)); den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def one(name, d):
    s = json.loads((d / "summary.json").read_text()); calls = [json.loads(l) for l in open(d / "calls.jsonl")]
    counted = [c for c in calls if not c.get("is_retry_source")]; ok = [c for c in counted if not c["call_failed"]]
    per = {x["problem_id"]: x for x in json.loads((d / "per_task.json").read_text()) if x["source"] == "arc1"}
    assert set(per) == set(POOL["arc1"]), "per_task does not match the screen pool"
    grids: dict[str, list] = {}
    for c in counted:
        grids.setdefault(c["problem_id"], []).append(json.dumps(c["grid"]) if c.get("grid") is not None else None)
    out = {"model": s["model"], "provider": s.get("provider"), "temperature": s.get("temperature", 0.0), "calls": s["calls"],
           "failed_after_retry": s["failed_after_retry"], "length_outs": s["length_outs"], "rate_limit_events": s.get("rate_limit_events"),
           "other_failures": s["other_failures"], "cost_usd_incl_length_outs": s["cost_usd_incl_length_outs"],
           "cost_per_call_usd": round(s["cost_usd_incl_length_outs"] / s["calls"], 5),
           "mean_prompt_tokens": round(st.mean(c["prompt_tokens"] for c in ok)) if ok else None,
           "mean_completion_tokens": round(st.mean(c["completion_tokens"] for c in ok)) if ok else None,
           "median_seconds": round(st.median(c["seconds"] for c in counted if c.get("seconds") is not None), 1)}
    bad = s["failed_after_retry"] + s["length_outs"]
    out["failed_plus_length_out_share"] = round(bad / s["calls"], 3)
    cells = {}
    for cell in ("hill12", "noreward12", "spread16", "all"):
        ids = [p for p in POOL["arc1"] if cell == "all" or POOL["cell"][p] == cell]
        cells[cell] = {"tasks": len(ids), "mean_solo": round(st.mean(per[p]["solo_rate"] for p in ids), 3),
                       "luna6_mean_solo": round(st.mean(POOL["luna6_solo"][p] for p in ids), 3),
                       "never": sum(per[p]["exact"] == 0 for p in ids), "always": sum(per[p]["exact"] == per[p]["attempts"] for p in ids),
                       "in_between": sum(0 < per[p]["exact"] < per[p]["attempts"] for p in ids)}
    out["cells"] = cells
    ids = POOL["arc1"]
    rho = spearman([per[p]["solo_rate"] for p in ids], [POOL["luna6_solo"][p] for p in ids])
    out["spearman_with_luna6_solo"] = round(rho, 3) if rho is not None else None
    distinct = [len({g for g in grids[p] if g is not None}) for p in ids]
    out["answer_diversity"] = {"mean_distinct_answers_of_4": round(st.mean(distinct), 2),
                               "tasks_all_answers_identical": sum(1 for p in ids if len(grids[p]) == 4 and None not in grids[p] and len(set(grids[p])) == 1)}
    out["usable"] = bad <= 0.10 * s["calls"] and cells["all"]["in_between"] >= 8
    if s["model"] in LUNA_TOKEN_ESTIMATE_10_25 and out["mean_completion_tokens"] and s["cost_usd_incl_length_outs"] > 0:   # no API price on a local server
        pin, pout, est = LUNA_TOKEN_ESTIMATE_10_25[s["model"]]
        share_out = LUNA_TOKENS_M[1] * pout / (LUNA_TOKENS_M[0] * pin + LUNA_TOKENS_M[1] * pout)
        r = out["mean_completion_tokens"] / LUNA_OUT_PER_CALL
        out["projected_cost_10_25_usd"] = {"at_luna_token_use": est, "completion_ratio_to_luna": round(r, 2),
                                           "rough_projection": round(est * ((1 - share_out) + share_out * r)),
                                           "note": "output share of cost scaled by this model's completion tokens per call over Luna 6's; input unchanged"}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {n: one(n, ROOT / d) for n, d in (x.split("=", 1) for x in a.runs)}
    usable = [n for n in res if res[n]["usable"]]
    if not usable:
        choice = "none usable: next step is Kevin's"
    else:
        best = max(res[n]["cells"]["all"]["in_between"] for n in usable)
        near = [n for n in usable if res[n]["cells"]["all"]["in_between"] >= best - 2]
        choice = min(near, key=lambda n: res[n].get("projected_cost_10_25_usd", {}).get("rough_projection", 1e9))
    res["_verdict"] = {"usable": usable, "choice": choice,
                       "rule": "usable if failed-after-retry plus length-outs <= 10% of calls and >= 8 of 40 tasks in-between; among usable, "
                               "most in-between tasks, and within 2 of the most, the cheaper rough projection"}
    txt = json.dumps(res, indent=1)
    if a.out: (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
