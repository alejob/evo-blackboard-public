"""A10 step 1: where is GPT-6 Luna hard? Solo attempts in the curve's proposer format (grid + reasons + confidence)
on a hard candidate pool, to pick tasks for Luna 6's reward curve.
  - ARC-AGI-1: Luna 5.6's hard band (A5 p_blind < .30) plus the 46 tasks Luna 5.6 boards never solved
  - ARC-AGI-2: all 167 evaluation items (never pooled with ARC-AGI-1; reported separately)
Solo rate = exact / attempts; an attempt with no answer (length-out or failure after retry) counts as a miss.
Call records are checkpointed every minute; cost is reported including length-outs at the token cap.
Opt-in (A16 second-model screen): --skip-arc2 runs only the pool's ARC-AGI-1 ids; --temperature/--top-p set the
sampling of open models; --rate-limit-retries N retries a call the provider refused with 429 (no model output) up to
N more times with 15, 30, 60 ... s waits, and counts every event. Defaults change nothing."""
from __future__ import annotations
import argparse, json, pathlib, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import LOCK, FakeModel, LiveModel, check_local_sampling, one_call, stable_seed
from evo_blackboard.experiments.local_settings import add_local_settings_arguments, local_model_options


class RateLimitRetry:
    """A16: a 429 is the provider declining to serve (no model output), not a model miss. Wait and retry it; any
    other failure passes straight through to one_call unchanged."""
    def __init__(self, inner, tries: int) -> None:
        self.inner, self.tries, self.events = inner, tries, []
    def complete(self, task, prompt, seed, schema, effort):
        for i in range(self.tries + 1):
            try:
                return self.inner.complete(task, prompt, seed, schema, effort)
            except Exception as exc:  # noqa: BLE001
                if "Too Many Requests" not in str(exc) or i == self.tries:
                    raise
                with LOCK: self.events.append({"problem_id": task.problem_id, "try": i, "time": time.strftime("%H:%M:%S")})
                time.sleep(15 * 2 ** i)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--provider-json", default=None)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--pool", default="scripts/a10/calibration_pool.json")
    ap.add_argument("--concurrency", type=int, default=32); ap.add_argument("--seed", type=int, default=100001)
    ap.add_argument("--price-in", type=float, default=0.10); ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-arc2", action="store_true", help="A16: only the pool's ARC-AGI-1 ids (default: ARC-AGI-2 too)")
    ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--rate-limit-retries", type=int, default=0, help="A16: extra tries on 429 with long waits (default 0)")
    ap.add_argument("--endpoint", default=None, help="A16: an OpenAI-compatible chat-completions URL, e.g. a local vLLM server (default OpenRouter)")
    ap.add_argument("--api-key-env", default=None, help="A16: environment variable holding the key (default OPENROUTER_API_KEY)")
    ap.add_argument("--extra-body-json", default=None, help="A16: extra request fields as JSON; null removes a field")
    add_local_settings_arguments(ap)
    a = ap.parse_args()
    local, local_serving = local_model_options(a)
    root = pathlib.Path(__file__).resolve().parents[2]; load_env(root)
    out = root / a.out; out.mkdir(parents=True, exist_ok=True)
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=root / "data/arc_agi_2")}
    pool = json.loads((root / a.pool).read_text())
    pick = [("arc1", i) for i in pool["arc1"]] + ([] if a.skip_arc2 else [("arc2", i) for i in sorted(a2)])
    prov = json.loads(a.provider_json) if a.provider_json else None
    model = FakeModel() if a.mode == "fake" else LiveModel(a.model, a.max_tokens, prov, a.temperature, a.top_p, **local)
    if a.rate_limit_retries:
        model = RateLimitRetry(model, a.rate_limit_retries)
    calls: list[dict] = []
    t_start = time.time(); stop = threading.Event()
    def checkpoint():
        with LOCK: snap = list(calls)
        (out / "calls_partial.jsonl").write_text("".join(json.dumps(c) + "\n" for c in snap))
        print(f"[{time.strftime('%H:%M:%S')}] {len(snap)} call records, {sum(c['call_failed'] for c in snap)} failed, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)
    def ticker():
        while not stop.wait(60): checkpoint()
    threading.Thread(target=ticker, daemon=True).start()
    def go(j):
        src, pid, k = j; t = (a1 if src == "arc1" else a2)[pid]; t0 = time.time()
        r = one_call(model, t, render_proposer_prompt(t), proposer_schema(t), a.effort, stable_seed("a10solo", a.seed, src, pid, k),
                     {"source": src, "attempt_slot": k}, calls)
        r["seconds"] = round(time.time() - t0, 1); return j, r
    jobs = [(s, p, k) for s, p in pick for k in range(a.attempts)]
    with ThreadPoolExecutor(a.concurrency) as ex: res = dict(ex.map(go, jobs))
    stop.set(); checkpoint()
    per = []
    for s, p in pick:
        rs = [res[(s, p, k)] for k in range(a.attempts)]
        ok = [r for r in rs if not r["call_failed"]]
        per.append({"source": s, "problem_id": p, "attempts": len(rs), "failed": len(rs) - len(ok), "exact": sum(r["exact"] for r in ok),
                    "solo_rate": round(sum(r["exact"] for r in ok) / len(rs), 3),
                    "luna56_p_blind": pool.get("luna56_p_blind", {}).get(p),
                    "mean_completion": round(sum(r["completion_tokens"] for r in ok) / len(ok)) if ok else None})
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    counted = [c for c in calls if not c.get("is_retry_source")]
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model": a.model, "provider": prov, "effort": a.effort, "max_tokens": a.max_tokens, "calls": len(counted),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "length_outs": length_outs,
            "other_failures": sorted({(c.get("error") or "")[:120] for c in calls if c["call_failed"] and "'length'" not in (c.get("error") or "")}),
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            **({"temperature": a.temperature, "top_p": a.top_p} if (a.temperature, a.top_p) != (0.0, 1.0) else {}),
            **({"local_serving": local_serving} if local_serving else {}),
            **({"allow_temperature_zero": True} if a.allow_temperature_zero else {}),
            **({"rate_limit_events": len(model.events)} if a.rate_limit_retries else {}),
            **({k: v for k, v in (("endpoint", a.endpoint), ("extra_body_json", a.extra_body_json)) if v})}
    for s in ("arc1", "arc2"):
        ps = [x for x in per if x["source"] == s]
        summ[s] = {"tasks": len(ps), "mean_solo": round(sum(x["solo_rate"] for x in ps) / len(ps), 3) if ps else None,
                   "never": sum(1 for x in ps if x["exact"] == 0), "always": sum(1 for x in ps if x["exact"] == x["attempts"]),
                   "in_between": sum(1 for x in ps if 0 < x["exact"] < x["attempts"])}
    (out / "per_task.json").write_text(json.dumps(per, indent=1)); (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
