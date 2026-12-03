"""A41: one judge thinking longer, against the board's five judges (registration:
docs/exploratory_a41_one_long_judge_2026-10-26.md).

On A40's own boards (the same five posted answers, redrawn by A40's code and checked against A40's boards.json), one
judge reads judge 1's exact prompt and view and is allowed to think much longer: --setting picks how.
  luna   high   reasoning effort "high"
         xhigh  reasoning effort "xhigh" (the highest the smoke test showed Luna accepts)
  haiku  high     reasoning effort "high"
         matched  an explicit thinking budget equal to the mean thinking of A40's five Haiku judges (38,500 tokens)
Every setting allows 65,536 output tokens (A40: 32,768). The board, judge 1 at medium effort and the chain are read
from A40's rows; this run makes only the long judge's calls, one a board.

Transport as A40: Luna on OpenAI's flex tier through OpenRouter, synchronous; Haiku through the Batch API (one wave,
then every board read from the answer cache).

  --mode fake runs everything offline with FakeModel. Logs: calls_partial.jsonl and rows_partial.jsonl (record by
  record); at the end calls.jsonl, rows.jsonl and summary.json."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.experiments.group_structure import deliberator_schema, render_deliberator_prompt
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a23.common import STRUCTURE, GatedModel
from scripts.a40.sequential import MODEL_SETS, natural_units, planted_units, seed_parts, views
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, run_phase, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAX_TOKENS = 65_536
MATCHED_HAIKU = 38_500   # mean completion tokens of A40's five Haiku judges on a board (38,547)
SETTINGS = {
    "luna": {"high": {"effort": "high"}, "xhigh": {"effort": "xhigh"}},
    "haiku": {"high": {"effort": "high"}, "matched": {"effort": "high", "reasoning": {"max_tokens": MATCHED_HAIKU}}},
}
FLEX = '{"order":["openai/flex"],"allow_fallbacks":false}'


def long_prompt(task, posted: list[dict], parts: tuple) -> str:
    """Judge 1's prompt in A40 (and in every plain board): the same view of the posted answers, byte for byte."""
    return render_deliberator_prompt(task, views(posted, parts)[0], STRUCTURE)


def long_judge(model, task, posted: list[dict], parts: tuple, setting: str, effort: str, meta: dict, calls: list) -> dict:
    return one_call(model, task, long_prompt(task, posted, parts), deliberator_schema(task, STRUCTURE), effort,
                    stable_seed("a41long", *parts, setting), {**meta, "role": "long_judge", "setting": setting}, calls)


def a40_rows(model_set: str) -> dict[tuple, dict]:
    path = ROOT / "runs/a40" / model_set / "rows.jsonl"
    return {(r["part"], r["problem_id"], str(r["board"])): r for r in map(json.loads, path.read_text().splitlines()) if r}


def check_boards(model_set: str, units: list[dict]) -> None:
    """Fail closed unless every board redrawn here is A40's: same task, board, posted answers' correctness and sources."""
    a40 = {(b["part"], b["problem_id"], str(b["board"])): b for b in json.loads((ROOT / "runs/a40" / model_set / "boards.json").read_text())}
    for u in units:
        b = a40.get((u["part"], u["problem_id"], str(u["board"])))
        if b is None or b["posted_exact"] != [q["exact"] for q in u["posted"]] or b.get("posted_from") != u.get("posted_from"):
            raise SystemExit(f"board {u['part']} {u['problem_id']} {u['board']} differs from A40's; refusing to run")


def haiku_extra_body(setting: str) -> dict:
    """A40's Haiku request fields (no top_p or seed), plus the explicit thinking budget where the setting has one,
    which replaces the effort field the client writes."""
    extra = {"top_p": None, "seed": None}
    if "reasoning" in SETTINGS["haiku"][setting]:
        extra["reasoning"] = SETTINGS["haiku"][setting]["reasoning"]
    return extra


def build_model(a, ms: str, cfg: dict):
    if a.mode == "fake":
        return FakeModel()
    load_env(ROOT)
    if ms == "luna":
        return GatedModel(LiveModel(cfg["model"], MAX_TOKENS, json.loads(a.provider_json)), a.call_cap)
    return LiveModel(cfg["model"], MAX_TOKENS, None, 1.0, 1.0, extra_body=haiku_extra_body(a.setting), batch=json.loads(a.batch_json))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(SETTINGS), required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--parts", nargs="+", choices=["natural", "planted"], default=None, help="default: luna both, haiku natural")
    ap.add_argument("--limit", type=int, default=None, help="first N boards of each part (fake test and smoke test)")
    ap.add_argument("--batch-json", default=None, help='haiku live: {"provider":"anthropic","cache":...,"ledger":...,"sync_below":0}')
    ap.add_argument("--provider-json", default=FLEX, help="luna: OpenRouter provider routing (default OpenAI's flex tier)")
    ap.add_argument("--concurrency", type=int, default=96); ap.add_argument("--call-cap", type=int, default=96)
    ap.add_argument("--price-in", type=float, default=0.05); ap.add_argument("--price-out", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ms = a.model_set; cfg = MODEL_SETS[ms]
    if a.setting not in SETTINGS[ms]:
        raise SystemExit(f"{ms} settings: {sorted(SETTINGS[ms])}")
    parts = a.parts or (["natural", "planted"] if ms == "luna" else ["natural"])
    if ms == "haiku" and a.mode == "live" and not a.batch_json:
        raise SystemExit("haiku live needs --batch-json (Batch API with an answer cache)")
    effort = SETTINGS[ms][a.setting]["effort"]
    out = prepare_out(ROOT, a.out)
    units, tasks = [], {}
    for part in parts:
        us, ts = natural_units(ms, cfg["boards_per_task"]) if part == "natural" else planted_units()
        units += us[: a.limit] if a.limit else us; tasks.update(ts)
    check_boards(ms, units)
    prior = a40_rows(ms)
    model = build_model(a, ms, cfg)
    calls = DurableLog(out / "calls_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()

    def loop() -> None:
        while not stop.wait(60):
            with LOCK:
                n, failed, done = len(calls), sum(c["call_failed"] for c in calls), len(rows_log)
            print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(units)} boards, "
                  f"{round((time.time() - t_start) / 60)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A41 {ms} {a.setting}: {len(units)} boards ({', '.join(parts)}), {len(tasks)} tasks, mode {a.mode}", flush=True)

    def job(i: int):
        u = units[i]; task = tasks[u["problem_id"]]
        rec = long_judge(model, task, u["posted"], seed_parts(u), a.setting, effort, {"part": u["part"], "board": u["board"]}, calls)
        p = prior[(u["part"], u["problem_id"], str(u["board"]))]
        row = {"model_set": ms, "setting": a.setting, "part": u["part"], "problem_id": u["problem_id"], "source": u["source"],
               "board": u["board"], "k_posted": p["k_posted"], "long_correct": rec["grid"] == task.test_output,
               "long_failed": rec["call_failed"], "long_tokens": {"prompt": rec.get("prompt_tokens") or 0, "completion": rec.get("completion_tokens") or 0},
               "board_correct": p["board_correct"], "judge1_correct": p["judges_correct"][0], "chain_last_correct": p["chain_last_correct"],
               "chain_vote_correct": p["chain_vote_correct"], "board_failed": p["failed"]["judges"], "board_tokens": p["tokens"]["judges"],
               "judge1_tokens": p["tokens"]["judge1"]}
        with LOCK:
            rows_log.append(row)
        return i, row

    # Haiku: run_phase first queues every board's call as one wave (each raises Deferred) and waits, then reads them.
    rows_by = run_phase(model, job, list(range(len(units))), a.concurrency if a.mode == "live" else 4, calls,
                        defer_waves=ms == "haiku" and a.mode == "live")
    rows = [rows_by[i] for i in range(len(units))]
    stop.set()
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    comp = [c["completion_tokens"] for c in counted if not c["call_failed"]]
    summ = {"model_set": ms, "setting": a.setting, "effort": effort, "reasoning": SETTINGS[ms][a.setting].get("reasoning"),
            "max_tokens": MAX_TOKENS, "model": cfg["model"] if a.mode == "live" else "fake", "mode": a.mode, "parts": parts,
            "boards": len(rows), "tasks": len(tasks), "calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted),
            "retried": len(calls) - len(counted), "length_outs": length_outs,
            "mean": {"long_correct": round(sum(r["long_correct"] for r in rows) / max(1, len(rows)), 4),
                     "board_correct": round(sum(r["board_correct"] for r in rows) / max(1, len(rows)), 4),
                     "judge1_correct": round(sum(r["judge1_correct"] for r in rows) / max(1, len(rows)), 4)},
            "completion_tokens": {"long_mean": round(sum(comp) / max(1, len(comp))), "long_max": max(comp, default=0),
                                  "board_five_judges_mean": round(sum(r["board_tokens"]["completion"] for r in rows) / max(1, len(rows))),
                                  "judge1_medium_mean": round(sum(r["judge1_tokens"]["completion"] for r in rows) / max(1, len(rows)))},
            "cost_usd_incl_length_outs": round(base + length_outs * MAX_TOKENS / 1e6 * a.price_out, 4),
            "price_per_million": [a.price_in, a.price_out],
            **({"batch_json": a.batch_json} if a.batch_json else {}), **({"provider_json": a.provider_json} if ms == "luna" else {}),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
