"""A43: a board of deep judges against one deep judge (registration: docs/exploratory_a43_deep_board_2026-10-27.md).

A41 found that one judge thinking longer (Luna at effort "xhigh", Haiku at "high") beats A40's board of five medium
judges. A43 asks whether more judges still add anything once each one thinks that deeply.

The deep board, on A40's own boards (redrawn by A40's code and checked against A40's boards.json):
  judge 1     A41's long judge at the matched setting (its answer read from A41's call log; no new call)
  judges 2-5  new calls at the same setting and token limit (65,536), with plain_board's prompts and views 2 to 5
              (A40's judges 2 to 5 see the same views) and seeds of their own (a43deep)
The deep board's answer is the plurality of the five (ties to the earliest judge, as everywhere). Compared with A41's
long judge alone on the same boards, and with A40's medium board.

Transport as A40 and A41: Luna on OpenAI's flex tier, synchronous; Haiku through the Batch API (one wave).
--mode fake runs everything offline. Logs: calls_partial.jsonl, rows_partial.jsonl; at the end calls.jsonl, rows.jsonl
and summary.json."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments.group_structure import deliberator_schema, render_deliberator_prompt
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a23.common import STRUCTURE
from scripts.a40.sequential import MODEL_SETS, natural_units, planted_units, seed_parts, views
from scripts.a41.long_judge import FLEX, MAX_TOKENS, SETTINGS, a40_rows, build_model, check_boards
from scripts.group_structure_evolution import one_call, run_phase, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
N = 5
SETTING = {"luna": "xhigh", "haiku": "high"}   # A41's matched settings


def deep_judge(model, task, posted: list[dict], parts: tuple, j: int, effort: str, meta: dict, calls: list) -> dict:
    """Judge j (1 to 4) of the deep board: plain_board's prompt and view for that position, at the deep setting."""
    return one_call(model, task, render_deliberator_prompt(task, views(posted, parts)[j], STRUCTURE), deliberator_schema(task, STRUCTURE),
                    effort, stable_seed("a43deep", *parts, j), {**meta, "role": "deep_judge", "slot": j}, calls)


class FlexRetry:
    """Luna transport: when OpenAI's flex tier answers "temporarily unavailable" (seen through the night of 26 Oct),
    wait and send the same request again, up to `tries` times, before the failure reaches one_call. The request, and so
    the price, is unchanged."""
    def __init__(self, model, tries: int = 6, wait: float = 30.0, sleep=time.sleep) -> None:
        self.model, self.tries, self.wait, self.sleep = model, tries, wait, sleep

    def complete(self, *args, **kwargs):
        for k in range(self.tries):
            try:
                return self.model.complete(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if "temporarily unavailable" not in str(exc) or k == self.tries - 1:
                    raise
                self.sleep(self.wait * (k + 1))


def a41_long(ms: str) -> dict[tuple, dict]:
    """A41's long judge at the matched setting, by board: its grid, correctness, failure and tokens."""
    path = ROOT / "runs/a41" / f"{ms}_{SETTING[ms]}" / "calls.jsonl"
    out = {}
    for c in map(json.loads, path.read_text().splitlines()):
        if not c.get("is_retry_source"):
            out[(c["part"], c["problem_id"], str(c["board"]))] = c
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(SETTING), required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-json", default=None); ap.add_argument("--provider-json", default=FLEX)
    ap.add_argument("--concurrency", type=int, default=96); ap.add_argument("--call-cap", type=int, default=96)
    ap.add_argument("--price-in", type=float, default=0.05); ap.add_argument("--price-out", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ms = a.model_set; cfg = MODEL_SETS[ms]; setting = SETTING[ms]; effort = SETTINGS[ms][setting]["effort"]
    a.setting = setting   # build_model reads it (Haiku's request fields)
    if ms == "haiku" and a.mode == "live" and not a.batch_json:
        raise SystemExit("haiku live needs --batch-json")
    out = prepare_out(ROOT, a.out)
    units, tasks = [], {}
    for part in (["natural", "planted"] if ms == "luna" else ["natural"]):
        us, ts = natural_units(ms, cfg["boards_per_task"]) if part == "natural" else planted_units()
        units += us[: a.limit] if a.limit else us; tasks.update(ts)
    check_boards(ms, units)
    prior, long = a40_rows(ms), a41_long(ms)
    if a.mode == "fake":
        from scripts.group_structure_evolution import FakeModel
        model = FakeModel()
    else:
        model = build_model(a, ms, cfg)
        if ms == "luna":
            model = FlexRetry(model)
    calls = DurableLog(out / "calls_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()
    jobs = [(i, j) for i in range(len(units)) for j in range(1, N)]

    def loop() -> None:
        while not stop.wait(60):
            with LOCK:
                n, failed = len(calls), sum(c["call_failed"] for c in calls)
            print(f"[{time.strftime('%H:%M:%S')}] {n} of {len(jobs)} calls, {failed} failed, {round((time.time() - t_start) / 60)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A43 {ms} {setting}: {len(units)} boards, {len(jobs)} new calls, mode {a.mode}", flush=True)

    def job(ij):
        i, j = ij; u = units[i]
        return ij, deep_judge(model, tasks[u["problem_id"]], u["posted"], seed_parts(u), j, effort, {"part": u["part"], "board": u["board"]}, calls)

    recs = run_phase(model, job, jobs, a.concurrency if a.mode == "live" else 4, calls, defer_waves=ms == "haiku" and a.mode == "live")
    stop.set()
    rows = []
    for i, u in enumerate(units):
        key = (u["part"], u["problem_id"], str(u["board"])); p = prior[key]; lj = long[key]; task = tasks[u["problem_id"]]
        deep = [lj] + [recs[(i, j)] for j in range(1, N)]
        grids = [r.get("grid") for r in deep]
        rows.append({"model_set": ms, "setting": setting, "part": u["part"], "problem_id": u["problem_id"], "source": u["source"], "board": u["board"],
                     "k_posted": p["k_posted"], "deep_board_correct": plurality_vote(grids)[0] == task.test_output,
                     "deep_judges_correct": [g == task.test_output for g in grids], "long_correct": lj.get("grid") == task.test_output,
                     "deep_distinct_answers": len({json.dumps(g) for g in grids if g is not None}),
                     "deep_failed": sum(bool(r["call_failed"]) for r in deep),
                     "deep_tokens": {"prompt": sum(r.get("prompt_tokens") or 0 for r in deep), "completion": sum(r.get("completion_tokens") or 0 for r in deep)},
                     "board_correct": p["board_correct"], "judge1_correct": p["judges_correct"][0], "board_tokens": p["tokens"]["judges"],
                     "chain_vote_correct": p["chain_vote_correct"]})
    for r in rows:
        rows_log.append(r)
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    comp = [c["completion_tokens"] for c in counted if not c["call_failed"]]
    summ = {"model_set": ms, "setting": setting, "effort": effort, "max_tokens": MAX_TOKENS, "mode": a.mode, "boards": len(rows), "tasks": len(tasks),
            "new_calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted), "length_outs": length_outs,
            "mean": {k: round(sum(r[k] for r in rows) / max(1, len(rows)), 4) for k in ("deep_board_correct", "long_correct", "board_correct", "judge1_correct")},
            "new_judge_output_tokens_mean": round(sum(comp) / max(1, len(comp))),
            "cost_usd_incl_length_outs": round(base + length_outs * MAX_TOKENS / 1e6 * a.price_out, 4), "price_per_million": [a.price_in, a.price_out],
            **({"batch_json": a.batch_json} if a.batch_json else {}), **({"provider_json": a.provider_json} if ms == "luna" else {}),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
