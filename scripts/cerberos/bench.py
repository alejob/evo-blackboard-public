"""How many requests at once can one model server (or the proxy in front of several) usefully carry?

Sends real solo-answer requests (the 40-task screen's prompts: thinking on, the full token allowance, the run's own
settings) and steps the number in flight up through --levels without stopping in between. At each level it waits
--warmup-minutes, then measures for --window-minutes:
  - tokens generated per second, from the servers' own counters (/metrics) when they can be read, and from the answers
    that finished in the window otherwise;
  - how many requests the servers were running and how many they were holding in line, and how full the KV cache was;
  - how long the answers that finished took, and what share took longer than the experiment scripts' time limit
    (900 seconds unless EVO_HTTP_TIMEOUT is set for those runs). An answer over the limit is thrown away by the client
    and asked for again, so a level with a large share over the limit wastes GPU time.
The report names the lowest level that reaches 95% of the best throughput (a good --cap for scripts/cerberos/proxy.py)
and the highest level at which nine answers in ten finish inside the limit. Requests still running at the end are
abandoned. About (warm-up + window) x levels minutes: 40 with the defaults.

  export LOCAL_KEY=unused
  python scripts/cerberos/bench.py --model <served model name> --endpoint http://localhost:8001/v1/chat/completions \
      --api-key-env LOCAL_KEY --temperature 1.0 --metrics-url http://localhost:8001/metrics --out runs/cerberos/bench_one_gpu
Add --extra-body-json exactly as in the experiment runs. For the proxy, give its address as --endpoint and one
--metrics-url per server."""
from __future__ import annotations

import argparse, json, os, pathlib, statistics as st, sys, threading, time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.cerberos import vllm_metrics

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_LIMIT = 900.0


def server_totals(urls: list[str]) -> dict | None:
    """The servers' counters and gauges added up; None unless every server answered."""
    rows = [vllm_metrics.scrape(u) for u in urls]
    if not rows or any(r is None for r in rows):
        return None
    out = {k: sum(r.get(k, 0.0) for r in rows) for k in ("running", "waiting", "generated_tokens", "prefix_queries", "prefix_hits")}
    out["kv_usage"] = max(r.get("kv_usage", 0.0) for r in rows)
    return out


def quantile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def run(call, jobs, levels: list[int], warmup: float, window: float, metrics_urls: list[str], limit: float = SCRIPT_LIMIT,
        sample_every: float = 15.0, say=print, sleep=time.sleep) -> dict:
    """call(job) -> (ok, completion_tokens); jobs() -> the next job. Times are in seconds."""
    lock = threading.Lock(); finished: list[dict] = []; stop = threading.Event(); state = {"inflight": 0}

    def worker() -> None:
        while not stop.is_set():
            job = jobs(); t0 = time.time()
            with lock:
                state["inflight"] += 1
            try:
                ok, tokens = call(job)
            except Exception:  # noqa: BLE001 - a failed call is a result here
                ok, tokens = False, 0
            with lock:
                state["inflight"] -= 1
                finished.append({"start": t0, "end": time.time(), "ok": bool(ok), "tokens": int(tokens or 0)})

    results = []; workers = 0
    for level in sorted(levels):
        for _ in range(level - workers):
            threading.Thread(target=worker, daemon=True).start()
        workers = level
        say(f"[{time.strftime('%H:%M:%S')}] level {level}: warming up for {warmup / 60:.1f} min")
        sleep(warmup)
        t0 = time.time(); m0 = server_totals(metrics_urls) if metrics_urls else None; samples = []
        while time.time() - t0 < window:
            sleep(min(sample_every, max(0.0, window - (time.time() - t0))))
            if metrics_urls:
                m = server_totals(metrics_urls)
                if m:
                    samples.append(m)
        t1 = time.time(); m1 = server_totals(metrics_urls) if metrics_urls else None
        with lock:
            done = [f for f in finished if t0 <= f["end"] <= t1]
        good = [f for f in done if f["ok"]]; lat = [f["end"] - f["start"] for f in good]
        rec = {"in_flight": level, "window_seconds": round(t1 - t0, 1), "answers_finished": len(good), "calls_failed": len(done) - len(good),
               "tokens_per_second_from_answers": round(sum(f["tokens"] for f in good) / (t1 - t0), 1),
               "mean_tokens_per_answer": round(st.mean(f["tokens"] for f in good)) if good else None,
               "seconds_per_answer_median": round(quantile(lat, 0.5), 1) if lat else None,
               "seconds_per_answer_p90": round(quantile(lat, 0.9), 1) if lat else None,
               "share_over_limit": round(sum(x > limit for x in lat) / len(lat), 3) if lat else None}
        if m0 and m1:
            rec["tokens_per_second_from_servers"] = round((m1["generated_tokens"] - m0["generated_tokens"]) / (t1 - t0), 1)
            q = m1["prefix_queries"] - m0["prefix_queries"]
            rec["prefix_cache_hit_share"] = round((m1["prefix_hits"] - m0["prefix_hits"]) / q, 3) if q > 0 else None
        if samples:
            rec["servers_running_mean"] = round(st.mean(s["running"] for s in samples), 1)
            rec["servers_waiting_mean"] = round(st.mean(s["waiting"] for s in samples), 1)
            rec["kv_cache_usage_max"] = round(max(s["kv_usage"] for s in samples), 3)
        rec["tokens_per_second"] = rec.get("tokens_per_second_from_servers", rec["tokens_per_second_from_answers"])
        say(f"[{time.strftime('%H:%M:%S')}] level {level}: {json.dumps(rec)}")
        results.append(rec)
    stop.set()
    return {"levels": results, "advice": advice(results, limit)}


def advice(results: list[dict], limit: float) -> dict:
    best = max((r["tokens_per_second"] for r in results), default=0.0)
    knee = next((r["in_flight"] for r in results if best > 0 and r["tokens_per_second"] >= 0.95 * best), None)
    inside = [r["in_flight"] for r in results if r["seconds_per_answer_p90"] is not None and r["seconds_per_answer_p90"] <= limit]
    held = [r["in_flight"] for r in results if r.get("servers_waiting_mean", 0) > 0.5]
    tok = next((r["mean_tokens_per_answer"] for r in reversed(results) if r["mean_tokens_per_answer"]), None)
    return {"best_tokens_per_second": best, "lowest_level_at_95_percent_of_best": knee,
            "highest_level_with_nine_in_ten_answers_inside_the_limit": max(inside) if inside else None, "limit_seconds": limit,
            "levels_where_servers_held_requests_in_line": held,
            "answers_per_day_at_best": round(best * 86400 / tok) if tok and best else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True); ap.add_argument("--endpoint", required=True)
    ap.add_argument("--api-key-env", default="LOCAL_KEY"); ap.add_argument("--extra-body-json", default=None)
    ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--pool", default="scripts/a16/screen_pool.json")
    ap.add_argument("--levels", nargs="+", type=int, default=[8, 16, 32, 64])
    ap.add_argument("--warmup-minutes", type=float, default=2.0); ap.add_argument("--window-minutes", type=float, default=8.0)
    ap.add_argument("--metrics-url", action="append", default=[], help="a server's address or /metrics page; repeat for several servers")
    ap.add_argument("--call-timeout", type=float, default=7200.0, help="this benchmark's own patience per call, so slow answers are measured, not lost")
    ap.add_argument("--seed", type=int, default=136001); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["EVO_HTTP_TIMEOUT"] = str(a.call_timeout)
    from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
    from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
    from scripts.group_structure_evolution import LiveModel, check_local_sampling, stable_seed
    check_local_sampling(a.endpoint, a.temperature, False)
    pool = json.loads((ROOT / a.pool).read_text())
    ids = pool.get("arc1") or pool.get("evolution_pool") or [x for v in pool.values() if isinstance(v, list) for x in v]
    by_id = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    tasks = [by_id[i] for i in ids if i in by_id]
    if not tasks:
        raise SystemExit(f"no ARC-AGI-1 task of {a.pool} was found")
    model = LiveModel(a.model, a.max_tokens, None, a.temperature, 1.0, endpoint=a.endpoint, api_key_env=a.api_key_env,
                      extra_body=json.loads(a.extra_body_json) if a.extra_body_json else None)
    counter = {"n": 0}; lock = threading.Lock()

    def jobs():
        with lock:
            counter["n"] += 1; n = counter["n"]
        return tasks[n % len(tasks)], stable_seed("cerberos-bench", a.seed, n)

    def call(job):
        task, seed = job
        _, _, completion = model.complete(task, render_proposer_prompt(task), seed, proposer_schema(task), a.effort)
        return True, completion

    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    print(f"benchmark: {len(tasks)} tasks, levels {sorted(a.levels)}, {a.warmup_minutes} + {a.window_minutes} min a level, "
          f"{len(a.metrics_url)} metrics page(s)", flush=True)
    res = run(call, jobs, a.levels, a.warmup_minutes * 60, a.window_minutes * 60, a.metrics_url, say=lambda m: print(m, flush=True))
    res["settings"] = {k: v for k, v in vars(a).items()}
    (out / "bench.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["advice"], indent=1), flush=True)
    os._exit(0)   # abandon the requests still in flight; the servers drop them when the connections close


if __name__ == "__main__":
    main()
