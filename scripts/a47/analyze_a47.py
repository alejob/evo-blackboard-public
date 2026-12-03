"""A47's registered analysis (registration: docs/exploratory_a47_timed_replay_2026-10-29.md).

    python scripts/a47/analyze_a47.py --runs runs/a47/luna runs/a47/haiku --out docs/a47_data/analysis.json

Inputs per model (runs/ is gitignored): rows.jsonl (one row per board, with T_G and T_C in seconds), attempts.jsonl (one
timed record per attempt of every call) and summary.json, all written by scripts/a47/timed_replay.py.

Per model:
  PRIMARY       R = sum_b T_C(b) / sum_b T_G(b) in seconds (ratio of means), with a task-clustered 95% interval;
                S = share of boards with T_C(b) > T_G(b), with interval; mean and median T_G and T_C
  token proxy   R_tok = sum_b (C's output tokens over its answered turns) / sum_b (max output tokens over G's answered
                judges), on the same calls; R / R_tok with interval (the same resample for both)
  proxy check   per arm, least squares duration = o + a x input + b x output over answered attempts (o, a, b, R^2);
                decode speed (output tokens / duration) by arm and by C's turn number; stragglers: per board, the
                latest G judge's end minus the end of the G judge with the most output tokens (both from t0)
  accuracy      G's vote and C's final answer (descriptive), G minus C with interval
  transport     provider and service tier by arm; the price ratio (reported cost over the cost at the run's tier,
                cached input at the cache price); a same-provider sensitivity when the mix differs between arms
Bootstrap: A40's (resample whole tasks with replacement from the sorted task list, random.Random(20261026), 10,000
draws, interval from the sorted draws at int(0.025 x draws) and int(0.975 x draws) - 1). Ratio statistics use
`clustered_stat`, which draws exactly the same tasks as A40's `clustered`, draw for draw, and computes the statistic on
the pooled boards of each draw."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import SEED, clustered  # noqa: E402

DRAWS = 10_000
# cache-read prices, dollars per million (OpenRouter's endpoint listing, 2026-10-29)
CACHE_READ = {("luna", "standard"): 0.01, ("luna", "flex"): 0.005, ("haiku", None): 0.01}
CACHE_WRITE = {("luna", "standard"): 0.125, ("luna", "flex"): 0.0625, ("haiku", None): 0.125}


def jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def clustered_stat(rows: list[dict], stat, draws: int = DRAWS) -> dict:
    """stat(rows) on all boards, and a task-clustered bootstrap interval: each draw resamples whole tasks exactly as A40's
    `clustered` does (same generator, same order of calls) and computes stat on the pooled boards of the drawn tasks."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["problem_id"]].append(r)
    tasks = sorted(by); rng = random.Random(SEED); est = []
    for _ in range(draws):
        pick = [by[tasks[rng.randrange(len(tasks))]] for _ in tasks]
        est.append(stat([r for v in pick for r in v]))
    est.sort()
    return {"mean": round(stat(rows), 4), "ci95": [round(est[int(0.025 * draws)], 4), round(est[int(0.975 * draws) - 1], 4)]}


def ratio(num, den):
    return lambda rs: sum(num(r) for r in rs) / sum(den(r) for r in rs)


def c_tokens(r: dict) -> float:
    return float(sum(r["c_turn_completion"]))


def g_tokens(r: dict) -> float:
    xs = [x for x in r["g_completion"] if x is not None]
    return float(max(xs)) if xs else 0.0


def r_over_rtok(rs: list[dict]) -> float:
    return ratio(lambda r: r["T_C"], lambda r: r["T_G"])(rs) / ratio(c_tokens, g_tokens)(rs)


def ols(xs: list[tuple[float, float]], ys: list[float]) -> dict:
    """Least squares y = o + a x1 + b x2, by the normal equations (3 x 3, Gaussian elimination)."""
    n = len(ys)
    if n < 4:
        return {"n": n}
    X = [(1.0, x1, x2) for x1, x2 in xs]
    A = [[sum(r[i] * r[j] for r in X) for j in range(3)] for i in range(3)]
    v = [sum(r[i] * y for r, y in zip(X, ys)) for i in range(3)]
    M = [A[i] + [v[i]] for i in range(3)]
    for c in range(3):
        p = max(range(c, 3), key=lambda i: abs(M[i][c]))
        if abs(M[p][c]) < 1e-12:
            return {"n": n, "singular": True}
        M[c], M[p] = M[p], M[c]
        for i in range(3):
            if i != c:
                f = M[i][c] / M[c][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    o, a, b = (M[i][3] / M[i][i] for i in range(3))
    my = sum(ys) / n
    ss_res = sum((y - (o + a * x1 + b * x2)) ** 2 for (x1, x2), y in zip(xs, ys)); ss_tot = sum((y - my) ** 2 for y in ys)
    return {"n": n, "o_seconds": round(o, 3), "a_seconds_per_1k_input": round(a * 1000, 4), "b_seconds_per_1k_output": round(b * 1000, 4),
            "r2": round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else None}


def dist(xs: list[float], nd: int = 2) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), nd), "median": round(statistics.median(xs), nd),
            "min": round(min(xs), nd), "max": round(max(xs), nd)}


def straggler(r: dict) -> float | None:
    """Latest G judge's end minus the end of the answered G judge with the most output tokens (seconds from t0)."""
    ends = [e for e in r["g_judge_end"] if e is not None]
    answered = [j for j in range(len(r["g_completion"])) if r["g_completion"][j] is not None and r["g_judge_end"][j] is not None]
    if not ends or not answered:
        return None
    top = max(answered, key=lambda j: (r["g_completion"][j], -j))
    return max(ends) - r["g_judge_end"][top]


def price_ratio(a: dict, ms: str, tier: str | None, price: tuple[float, float]) -> float | None:
    """Reported cost over the cost at the run's tier (cached input at the cache-read price, cache writes at the write
    price). About 1 when the call was served at the registered tier."""
    if not isinstance(a.get("cost"), (int, float)) or not a.get("completion_tokens"):
        return None
    cached = a.get("cached_tokens") or 0; written = a.get("cache_write_tokens") or 0
    fresh = (a.get("prompt_tokens") or 0) - cached - written
    key = (ms, tier if ms == "luna" else None)
    exp = (fresh * price[0] + cached * CACHE_READ[key] + written * CACHE_WRITE[key] + a["completion_tokens"] * price[1]) / 1e6
    return a["cost"] / exp if exp > 0 else None


def reading_r(ci: list[float]) -> str:
    return "group faster (R above 1)" if ci[0] > 1 else "conversation faster (R below 1)" if ci[1] < 1 else "not distinguished"


def one(run: pathlib.Path, draws: int = DRAWS) -> dict:
    rows = jsonl(run / "rows.jsonl"); att = jsonl(run / "attempts.jsonl"); summ = json.loads((run / "summary.json").read_text())
    ms, tier, price = summ["model_set"], summ.get("tier"), tuple(summ["price_per_million"])
    rows = [r for r in rows if r["T_G"] is not None and r["T_C"] is not None]
    ok = [a for a in att if a["ok"] and a.get("completion_tokens")]
    by_arm = {arm: [a for a in ok if a["arm"] == arm] for arm in ("G", "C")}
    R = clustered_stat(rows, ratio(lambda r: r["T_C"], lambda r: r["T_G"]), draws)
    R_tok = clustered_stat(rows, ratio(c_tokens, g_tokens), draws)
    proxy = clustered_stat(rows, r_over_rtok, draws)
    out = {"model_set": ms, "tier": tier, "boards": len(rows), "tasks": len({r["problem_id"] for r in rows}),
           "boards_without_answered_turn": sum(not r["c_answered"] for r in rows),
           "run": {k: summ.get(k) for k in ("boards_planned", "boards_run", "boards_skipped", "why_stopped", "board_concurrency", "calls_final",
                                            "failed_after_retry", "attempts", "attempts_failed", "api_attempts_over_1", "spend_reported_usd",
                                            "spend_estimated_usd_unpriced", "spend_by_arm_usd", "elapsed_minutes", "provider_routing")},
           "run_window_wall": [min(r["t0_wall"] for r in rows), max(a["end_wall"] for a in att)] if rows else None,
           "primary": {"R_seconds": R, "reading": reading_r(R["ci95"]),
                       "S_share_conversation_longer": clustered(rows, lambda r: r["T_C"] > r["T_G"], draws),
                       "T_G_seconds": dist([r["T_G"] for r in rows], 1), "T_C_seconds": dist([r["T_C"] for r in rows], 1)},
           "token_proxy": {"R_tok": R_tok, "R_over_R_tok": proxy,
                           "proxy_reading": ("adequate (interval includes 1)" if proxy["ci95"][0] <= 1 <= proxy["ci95"][1] else
                                             "seconds ratio above the token ratio: the proxy understates the conversation's relative wait"
                                             if proxy["ci95"][0] > 1 else
                                             "seconds ratio below the token ratio: the proxy overstates the conversation's relative wait"),
                           "G_critical_tokens": dist([g_tokens(r) for r in rows], 0), "C_critical_tokens": dist([c_tokens(r) for r in rows], 0)},
           "duration_regression": {arm: ols([(a["prompt_tokens"], a["completion_tokens"]) for a in v], [a["duration"] for a in v])
                                   for arm, v in by_arm.items()},
           "decode_speed_tokens_per_s": {
               "by_arm": {arm: dist([a["completion_tokens"] / a["duration"] for a in v], 1) for arm, v in by_arm.items()},
               "C_by_turn": {str(t): dist([a["completion_tokens"] / a["duration"] for a in by_arm["C"] if a["turn"] == t], 1)
                             for t in sorted({a["turn"] for a in by_arm["C"]})},
               "G_by_slot": {str(j): dist([a["completion_tokens"] / a["duration"] for a in by_arm["G"] if a["slot"] == j], 1)
                             for j in sorted({a["slot"] for a in by_arm["G"]})}},
           "call_seconds": {"by_arm": {arm: dist([a["duration"] for a in v], 1) for arm, v in by_arm.items()},
                            "C_by_turn": {str(t): dist([a["duration"] for a in by_arm["C"] if a["turn"] == t], 1)
                                          for t in sorted({a["turn"] for a in by_arm["C"]})},
                            "C_turns_per_board": dist([len(r["c_turn_completion"]) for r in rows], 2)},
           "straggler_seconds": {**dist([straggler(r) for r in rows], 2),
                                 "share_most_tokens_not_last": round(sum((straggler(r) or 0) > 1e-9 for r in rows) / max(1, len(rows)), 4)},
           "launch": {"g_dispatch_skew_ms": dist([r["g_dispatch_skew"] * 1000 for r in rows], 2),
                      "c_offset_ms": dist([r["c_offset"] * 1000 for r in rows if r["c_offset"] is not None], 2)},
           "accuracy": {"G_vote": round(sum(r["g_vote_correct"] for r in rows) / len(rows), 4),
                        "C_final": round(sum(r["final_correct"] for r in rows) / len(rows), 4),
                        "C_turn1": round(sum(r["turn1_correct"] for r in rows) / len(rows), 4),
                        "A43_deep_board_same_boards": round(sum(r["deep_board_correct"] for r in rows) / len(rows), 4),
                        "G_minus_C": clustered(rows, lambda r: r["g_vote_correct"] - r["final_correct"], draws)},
           "retries": {"G_attempts_retried": sum(a["attempt"] > 0 for a in att if a["arm"] == "G"),
                       "C_attempts_retried": sum(a["attempt"] > 0 for a in att if a["arm"] == "C"),
                       "boards_with_a_retry": sum((r["g_retried"] + r["c_retried"]) > 0 for r in rows)},
           "transport": {"provider": {arm: dict(collections.Counter(str(a.get("provider")) for a in att if a["arm"] == arm)) for arm in ("G", "C")},
                         "service_tier": {arm: dict(collections.Counter(str(a.get("service_tier")) for a in att if a["arm"] == arm)) for arm in ("G", "C")},
                         "price_ratio": {arm: dist([price_ratio(a, ms, tier, price) for a in v], 3) for arm, v in by_arm.items()},
                         "price_ratio_within_5pct": {arm: round(sum(abs((price_ratio(a, ms, tier, price) or 0) - 1) <= 0.05 for a in v) / max(1, len(v)), 4)
                                                     for arm, v in by_arm.items()}}}
    out["same_provider_sensitivity"] = same_provider(rows, att, out["transport"], ms, tier, price, draws)
    return out


def same_provider(rows, att, transport, ms, tier, price, draws) -> dict:
    """Triggered when the provider mix or the share of calls at the registered tier's price differs between the arms by
    more than 5 percentage points: R recomputed on the boards whose every attempt went to the dominant provider at the
    tier's price."""
    share = {}
    allp = collections.Counter(str(a.get("provider")) for a in att)
    dom = allp.most_common(1)[0][0] if allp else None
    for arm in ("G", "C"):
        n = sum(transport["provider"][arm].values())
        share[arm] = transport["provider"][arm].get(dom, 0) / max(1, n)
    tier_gap = abs(transport["price_ratio_within_5pct"]["G"] - transport["price_ratio_within_5pct"]["C"])
    triggered = abs(share["G"] - share["C"]) > 0.05 or tier_gap > 0.05
    clean = set()
    by = collections.defaultdict(list)
    for a in att:
        by[(a["problem_id"], str(a["board"]))].append(a)
    for k, v in by.items():
        if all(str(a.get("provider")) == dom and (not a["ok"] or price_ratio(a, ms, tier, price) is None
                                                   or abs(price_ratio(a, ms, tier, price) - 1) <= 0.05) for a in v):
            clean.add(k)
    sub = [r for r in rows if (r["problem_id"], str(r["board"])) in clean]
    res = {"dominant_provider": dom, "dominant_share": {k: round(v, 4) for k, v in share.items()}, "tier_share_gap": round(tier_gap, 4),
           "triggered": triggered, "boards": len(sub)}
    if triggered and len({r["problem_id"] for r in sub}) > 1:
        res["R_seconds"] = clustered_stat(sub, ratio(lambda r: r["T_C"], lambda r: r["T_G"]), draws)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = {}
    for run in a.runs:
        r = one(ROOT / run, a.draws); res[r["model_set"]] = r
    cis = [res[m]["primary"]["R_seconds"]["ci95"] for m in res]
    if len(res) == 2 and all(c[0] > 1 for c in cis):
        overall = "R interval above 1 on both models: the group answers faster in seconds than one continuing agent"
    elif len(res) == 2 and all(c[1] < 1 for c in cis):
        overall = "R interval below 1 on both models: the conversation is faster; the token proxy misled"
    else:
        overall = "mixed or not distinguished, reported model by model: " + "; ".join(f"{m} {res[m]['primary']['reading']}" for m in res)
    res["reading"] = overall
    res["prediction_R_above_1_on_both"] = {m: res[m]["primary"]["R_seconds"]["mean"] > 1 for m in res if m in ("luna", "haiku")}
    res["bootstrap"] = {"draws": a.draws, "seed": SEED, "unit": "task", "code": "scripts/a40/analyze_a40.clustered and clustered_stat here"}
    pathlib.Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({m: {"R": res[m]["primary"]["R_seconds"], "S": res[m]["primary"]["S_share_conversation_longer"]["mean"],
                          "R_tok": res[m]["token_proxy"]["R_tok"], "R_over_R_tok": res[m]["token_proxy"]["R_over_R_tok"]}
                      for m in res if isinstance(res[m], dict) and "primary" in res[m]}, indent=1))
    print(res["reading"])


if __name__ == "__main__":
    main()
