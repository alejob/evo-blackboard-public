"""A44: does a group of deep judges do more than vote? (registration: docs/exploratory_a44_second_round_2026-10-27.md).

A43's deep board (five judges at Luna "xhigh" / Haiku "high", plurality) is right on 75% of boards, while at least one of
its five judges is right on about 90%. A44 asks whether a second round of review recovers part of that gap, and whether
it does better than simply asking five more judges, at the same number of calls.

On A43's boards where all five deep judges answered, and where they disagree ("split" boards):
  second round   five new deep judges, each shown the five first-round judges' answers, rationales and confidences as the
                 board's posted answers (plain_board's prompt and views, new view orders and seeds, a44second); the
                 answer is the plurality of the five second-round judges (as the plain board's answer is its judges' vote)
  ten judges     five more first-round deep judges (A43's prompts and views for positions 1 to 5, seeds a44extra); the
                 answer is the plurality of all ten first-round judges (A43's five first)
On unanimous boards no call is made: every institution keeps the five judges' common answer.
Both institutions spend five calls on each split board, so they are compared at equal calls.

Transport as A43: Luna on OpenAI's flex tier, synchronous, resending on flex outages and dropped connections; Haiku
through the Batch API, one wave. --mode fake runs everything offline."""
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
from scripts.a41.long_judge import MAX_TOKENS, SETTINGS, build_model, check_boards
from scripts.a43.deep_board import SETTING, FlexRetry, a41_long
from scripts.group_structure_evolution import one_call, run_phase, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
N = 5


class TransientRetry(FlexRetry):
    """FlexRetry, also resending when the connection drops (A43 lost 264 calls to "endpoint unavailable ... SSL record
    layer failure" in one burst). Same request, same price."""
    MARKERS = ("temporarily unavailable", "endpoint unavailable")

    def complete(self, *args, **kwargs):
        for k in range(self.tries):
            try:
                return self.model.complete(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if not any(m in str(exc) for m in self.MARKERS) or k == self.tries - 1:
                    raise
                self.sleep(self.wait * (k + 1))


def first_round(ms: str) -> dict[tuple, list[dict]]:
    """A43's five deep judges on each board, in judge order: judge 1 from A41's log, judges 2 to 5 from A43's."""
    out: dict[tuple, list] = {}
    for k, c in a41_long(ms).items():
        out.setdefault(k, [None] * N)[0] = c
    for c in map(json.loads, open(ROOT / "runs/a43" / ms / "calls.jsonl")):
        if not c.get("is_retry_source"):
            out.setdefault((c["part"], c["problem_id"], str(c["board"])), [None] * N)[c["slot"]] = c
    return out


def reports(recs: list[dict]) -> list[dict] | None:
    """The five first-round answers as the second round's posted answers, or None unless all five are readable."""
    if any(r is None or r["call_failed"] or r.get("grid") is None for r in recs):
        return None
    return [{"grid": r["grid"], "rationale": r.get("rationale"), "confidence": r.get("confidence")} for r in recs]


def split(posted2: list[dict]) -> bool:
    return len({json.dumps(p["grid"]) for p in posted2}) > 1


def second_judge(model, task, posted2: list[dict], parts: tuple, j: int, effort: str, meta: dict, calls: list, seed_offset: int = 0) -> dict:
    """Second-round judge j (0 to 4): plain_board's prompt, with the first round's answers as the posted answers.
    seed_offset is 0 in the run; resend_sleep.py uses its own for the calls lost to the Mac's sleep."""
    return one_call(model, task, render_deliberator_prompt(task, views(posted2, (*parts, "a44second"))[j], STRUCTURE), deliberator_schema(task, STRUCTURE),
                    effort, stable_seed("a44second", *parts, j) + seed_offset, {**meta, "role": "second_round", "slot": j}, calls)


def extra_judge(model, task, posted: list[dict], parts: tuple, j: int, effort: str, meta: dict, calls: list, seed_offset: int = 0) -> dict:
    """Extra first-round judge j (0 to 4): A43's deep judge prompt and view for position j, with a seed of its own."""
    return one_call(model, task, render_deliberator_prompt(task, views(posted, parts)[j], STRUCTURE), deliberator_schema(task, STRUCTURE),
                    effort, stable_seed("a44extra", *parts, j) + seed_offset, {**meta, "role": "extra_judge", "slot": j}, calls)


def key(u: dict) -> tuple:
    return (u["part"], u["problem_id"], str(u["board"]))


def setup(ms: str, limit: int | None = None) -> tuple[list[dict], dict, dict]:
    """The readable boards (units), their tasks and the second round's posted answers, failing closed unless the first
    round's vote reproduces A43's deep board on every board."""
    cfg = MODEL_SETS[ms]; first = first_round(ms)
    units, tasks = [], {}
    for part in (["natural", "planted"] if ms == "luna" else ["natural"]):
        us, ts = natural_units(ms, cfg["boards_per_task"]) if part == "natural" else planted_units()
        check_boards(ms, us); tasks.update(ts)
        ok = [u for u in us if reports(first[key(u)]) is not None]
        if limit:
            ok = [u for u in ok if split(reports(first[key(u)]))][:limit]
        units += ok
    posted2 = {key(u): reports(first[key(u)]) for u in units}
    a43 = {(r["part"], r["problem_id"], str(r["board"])): r for r in map(json.loads, open(ROOT / "runs/a43" / ms / "rows.jsonl"))}
    for u in units:   # fail closed unless the first round's vote reproduces A43's deep board on every board
        if (plurality_vote([p["grid"] for p in posted2[key(u)]])[0] == tasks[u["problem_id"]].test_output) != a43[key(u)]["deep_board_correct"]:
            raise SystemExit(f"board {key(u)}: the first round's vote differs from A43's; refusing to run")
    return units, tasks, posted2


def board_rows(ms: str, setting: str, units: list[dict], tasks: dict, posted2: dict, recs: dict) -> list[dict]:
    """One row per readable board; recs maps (unit index, role, slot) to the call's final record."""
    rows = []
    for i, u in enumerate(units):
        ans = tasks[u["problem_id"]].test_output; g1 = [p["grid"] for p in posted2[key(u)]]; sp = split(posted2[key(u)])
        first_vote = plurality_vote(g1)[0]
        if sp:
            g2 = [recs[(i, "second_round", j)].get("grid") for j in range(N)]; gx = [recs[(i, "extra_judge", j)].get("grid") for j in range(N)]
            second_vote, ten_vote = plurality_vote(g2)[0], plurality_vote(g1 + gx)[0]
        else:
            g2 = gx = []; second_vote = ten_vote = first_vote
        cands = {json.dumps(g) for g in g1}
        rows.append({"model_set": ms, "setting": setting, "part": u["part"], "problem_id": u["problem_id"], "source": u["source"], "board": u["board"],
                     "split": sp, "first_distinct": len(cands), "first_any_correct": any(g == ans for g in g1),
                     "first_correct": first_vote == ans, "second_correct": second_vote == ans, "ten_correct": ten_vote == ans,
                     "chair_correct": (g2[0] == ans) if sp else first_vote == ans,
                     "second_judges_correct": [g == ans for g in g2], "extra_judges_correct": [g == ans for g in gx],
                     "second_new_answers": sum(1 for g in g2 if g is not None and json.dumps(g) not in cands),
                     "second_distinct": len({json.dumps(g) for g in g2 if g is not None}),
                     "second_vote_new": sp and second_vote is not None and json.dumps(second_vote) not in cands,
                     "failed": {"second_round": sum(bool(recs[(i, "second_round", j)]["call_failed"]) for j in range(N)) if sp else 0,
                                "extra_judge": sum(bool(recs[(i, "extra_judge", j)]["call_failed"]) for j in range(N)) if sp else 0},
                     "tokens": {r: {"prompt": sum(recs[(i, r, j)].get("prompt_tokens") or 0 for j in range(N)) if sp else 0,
                                    "completion": sum(recs[(i, r, j)].get("completion_tokens") or 0 for j in range(N)) if sp else 0}
                                for r in ("second_round", "extra_judge")}})
    return rows


def summarize(ms: str, setting: str, effort: str, mode: str, rows: list[dict], calls: list[dict], price_in: float, price_out: float) -> dict:
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * price_out
    comp = {r: [c["completion_tokens"] for c in counted if c["role"] == r and not c["call_failed"]] for r in ("second_round", "extra_judge")}
    return {"model_set": ms, "setting": setting, "effort": effort, "max_tokens": MAX_TOKENS, "mode": mode, "boards": len(rows),
            "split_boards": sum(r["split"] for r in rows), "tasks": len({r["problem_id"] for r in rows}),
            "new_calls": len(counted), "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted), "length_outs": length_outs,
            "mean": {k: round(sum(r[k] for r in rows) / max(1, len(rows)), 4) for k in ("first_correct", "second_correct", "ten_correct", "chair_correct", "first_any_correct")},
            "output_tokens_mean": {r: round(sum(v) / max(1, len(v))) for r, v in comp.items()},
            "cost_usd_incl_length_outs": round(base + length_outs * MAX_TOKENS / 1e6 * price_out, 4), "price_per_million": [price_in, price_out]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(SETTING), required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N split boards of each part (smoke test)")
    ap.add_argument("--batch-json", default=None); ap.add_argument("--provider-json", default='{"order":["openai/flex"],"allow_fallbacks":false}')
    ap.add_argument("--concurrency", type=int, default=96); ap.add_argument("--call-cap", type=int, default=96)
    ap.add_argument("--price-in", type=float, default=0.05); ap.add_argument("--price-out", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ms = a.model_set; cfg = MODEL_SETS[ms]; setting = SETTING[ms]; effort = SETTINGS[ms][setting]["effort"]
    a.setting = setting   # build_model reads it (Haiku's request fields)
    if ms == "haiku" and a.mode == "live" and not a.batch_json:
        raise SystemExit("haiku live needs --batch-json")
    out = prepare_out(ROOT, a.out)
    units, tasks, posted2 = setup(ms, a.limit)
    if a.mode == "fake":
        from scripts.group_structure_evolution import FakeModel
        model = FakeModel()
    else:
        model = build_model(a, ms, cfg)
        if ms == "luna":
            model = TransientRetry(model)
    calls = DurableLog(out / "calls_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()
    jobs = [(i, role, j) for i, u in enumerate(units) if split(posted2[key(u)]) for role in ("second_round", "extra_judge") for j in range(N)]

    def loop() -> None:
        while not stop.wait(60):
            with LOCK:
                n, failed = len(calls), sum(c["call_failed"] for c in calls)
            print(f"[{time.strftime('%H:%M:%S')}] {n} of {len(jobs)} calls, {failed} failed, {round((time.time() - t_start) / 60)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A44 {ms} {setting}: {len(units)} readable boards, {sum(split(posted2[key(u)]) for u in units)} split, {len(jobs)} new calls, mode {a.mode}", flush=True)

    def job(x):
        i, role, j = x; u = units[i]; meta = {"part": u["part"], "board": u["board"]}; task = tasks[u["problem_id"]]
        if role == "second_round":
            return x, second_judge(model, task, posted2[key(u)], seed_parts(u), j, effort, meta, calls)
        return x, extra_judge(model, task, u["posted"], seed_parts(u), j, effort, meta, calls)

    recs = run_phase(model, job, jobs, a.concurrency if a.mode == "live" else 4, calls, defer_waves=ms == "haiku" and a.mode == "live")
    stop.set()
    rows = board_rows(ms, setting, units, tasks, posted2, recs)
    for r in rows:
        rows_log.append(r)
    summ = {**summarize(ms, setting, effort, a.mode, rows, list(calls), a.price_in, a.price_out),
            **({"batch_json": a.batch_json} if a.batch_json else {}), **({"provider_json": a.provider_json} if ms == "luna" else {}),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
