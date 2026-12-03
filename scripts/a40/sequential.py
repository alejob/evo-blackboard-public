"""A40: reviewers in sequence against the board's independent judges (registration:
docs/exploratory_a40_sequential_reviewers_2026-10-26.md).

Two institutions on the same five posted answers, each spending five calls after the proposals:
  board  the plain board: 5 judges, each reading the 5 posted answers (with reasons and confidence) on its own; the
         board's answer is their plurality (scripts/a23/common.plain_board: the same prompts, views and seeds).
  chain  5 reviewers in sequence. Reviewer 1 is the board's judge 1 (the same prompt and seed, so one call serves both).
         Reviewer k (k = 2..5) reads the board's judge-k view of the posted answers plus the verdict (answer, reasons,
         confidence) of the latest reviewer before it whose reply was readable. The chain's answer is its last
         readable verdict (registered); the plurality of the chain's five verdicts is also recorded.
A board pair costs 9 calls: 5 judges and 4 more reviewers.

Boards (no proposer calls; answers come from each model's bank):
  natural   for each task on the model's own confirmation lists (A10's for Luna, A30's for Haiku, A39's for Gemma),
            --boards-per-task random draws of 5 of the model's banked answers (without replacement, seeded per task
            and board).
  planted   Luna only: A17's version A boards with exactly one correct answer among the five (A17's code and seed,
            checked against A17's committed rows).

Transport:
  luna   OpenRouter, synchronous, as every Luna run.
  haiku  OpenRouter's Batch API pinned to Anthropic (A30's client): one wave per position in the chain (wave 1: the
         five judges; waves 2 to 5: reviewers 2 to 5), then every board is read from the answer cache.
  gemma  an OpenAI-compatible endpoint (Cerberos), synchronous, as A39's confirmation pools.

  --mode fake runs everything offline with FakeModel. Logs: calls_partial.jsonl and rows_partial.jsonl (record by
  record); at the end calls.jsonl, rows.jsonl, summary.json and boards.json (the boards drawn)."""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import _render_grid, plurality_vote
from evo_blackboard.experiments.board_rules import ADOPT_POLICY_TEXT, RATIONALE_DISPLAY_CAP, _reply_instruction
from evo_blackboard.experiments.group_structure import deliberator_schema, render_deliberator_prompt, select_visible
from scripts.a19.common import LOCK, DurableLog, prepare_out
from scripts.a23.common import RULES, STRUCTURE, GatedModel
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, check_local_sampling, one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 140001
N = 5
LISTS = (("confirm_arc1", "arc1"), ("confirm_arc1_mid", "arc1"), ("confirm_arc2", "arc2"))
MODEL_SETS = {
    "luna": {"model": "openai/gpt-6-luna", "lists": "scripts/a10", "boards_per_task": 10},
    "haiku": {"model": "anthropic/claude-haiku-5.5", "lists": "scripts/a30", "boards_per_task": 12},
    "gemma": {"model": None, "lists": "scripts/a39", "boards_per_task": 16, "bank": "runs/a16/cerberos/kevin_handoff_20261020"},
}
VERDICT_INTRO = ("A reviewer before you read the same proposals and gave the verdict below. The reviewer may be wrong: "
                 "weigh the verdict on its merits.")


def readable(rec: dict | None) -> bool:
    return rec is not None and not rec["call_failed"] and rec.get("grid") is not None


def render_reviewer_prompt(task, visible: list[dict], prev: dict | None) -> str:
    """The board's deliberator prompt for this view, with the previous verdict inserted after the proposals and before
    the closing instruction. With no previous verdict it is the deliberator prompt, byte for byte."""
    base = render_deliberator_prompt(task, visible, STRUCTURE)
    if prev is None:
        return base
    tail = ADOPT_POLICY_TEXT[RULES.adopt_policy] + "\n\n" + _reply_instruction(RULES)
    if not base.endswith("\n\n" + tail):   # fail closed if the board prompt's wording changes
        raise ValueError("board prompt tail not found; render_board_prompt wording changed")
    g = prev["grid"]
    block = [VERDICT_INTRO, "", f"## The previous reviewer's verdict ({len(g)}x{len(g[0])})", _render_grid(g)]
    if prev.get("rationale"):
        block.append(f"Rationale: {str(prev['rationale'])[:RATIONALE_DISPLAY_CAP]}")
    if prev.get("confidence"):
        block.append(f"Stated confidence: {prev['confidence']}")
    return base[: -len(tail)] + "\n".join(block) + "\n\n" + tail


def views(posted: list[dict], parts: tuple) -> list[list[dict]]:
    """Each position's view of the posted answers: plain_board's own (the same seed rule), so judge k and reviewer k
    see the posted answers in the same order."""
    shown = [{"slot": n, "grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"]} for n, q in enumerate(posted)]
    return [select_visible(shown, STRUCTURE, random.Random(stable_seed("a23vis", *parts, j))) for j in range(N)]


def _judge(model, task, view, parts, j, meta, effort, calls):
    return one_call(model, task, render_deliberator_prompt(task, view, STRUCTURE), deliberator_schema(task, STRUCTURE), effort,
                    stable_seed("a23del", *parts, j), {**meta, "role": "judge", "slot": j}, calls)


def _reviewer(model, task, view, prev, parts, j, meta, effort, calls):
    return one_call(model, task, render_reviewer_prompt(task, view, prev), deliberator_schema(task, STRUCTURE), effort,
                    stable_seed("a40rev", *parts, j), {**meta, "role": "reviewer", "slot": j, "saw_verdict": prev is not None}, calls)


def _verdict(rec: dict) -> dict:
    return {"grid": rec["grid"], "rationale": rec.get("rationale"), "confidence": rec.get("confidence")}


def pair_board(model, task, posted: list[dict], parts: tuple, meta: dict, effort: str, calls: list, parallel: bool = False) -> dict:
    """Run both institutions on one board and return their outcomes."""
    vs = views(posted, parts)
    if parallel:
        with ThreadPoolExecutor(N) as ex:
            judges = list(ex.map(lambda j: _judge(model, task, vs[j], parts, j, meta, effort, calls), range(N)))
    else:
        judges = [_judge(model, task, vs[j], parts, j, meta, effort, calls) for j in range(N)]
    chain = [judges[0]]; saw = [None]; prev = _verdict(judges[0]) if readable(judges[0]) else None
    for j in range(1, N):
        rec = _reviewer(model, task, vs[j], prev, parts, j, meta, effort, calls)
        chain.append(rec); saw.append(None if prev is None else prev["grid"])
        if readable(rec):
            prev = _verdict(rec)
    answer = task.test_output
    jg = [r["grid"] for r in judges]; cg = [r["grid"] for r in chain]
    last = next((r["grid"] for r in reversed(chain) if readable(r)), None)
    return {"judges_correct": [g == answer for g in jg], "board_correct": plurality_vote(jg)[0] == answer,
            "chain_correct": [g == answer for g in cg], "chain_last_correct": last == answer,
            "chain_vote_correct": plurality_vote(cg)[0] == answer,
            "chain_kept_verdict": [None] + [None if s is None or not readable(r) else r["grid"] == s for r, s in zip(chain[1:], saw[1:])],
            "chain_saw_correct": [None] + [None if s is None else s == answer for s in saw[1:]],
            "failed": {"judges": sum(r["call_failed"] for r in judges), "reviewers": sum(r["call_failed"] for r in chain[1:])},
            "tokens": {"judge1": {"prompt": judges[0].get("prompt_tokens") or 0, "completion": judges[0].get("completion_tokens") or 0},
                       "judges": {"prompt": sum(r.get("prompt_tokens") or 0 for r in judges),
                                  "completion": sum(r.get("completion_tokens") or 0 for r in judges)},
                       "reviewers": {"prompt": sum(r.get("prompt_tokens") or 0 for r in chain[1:]),
                                     "completion": sum(r.get("completion_tokens") or 0 for r in chain[1:])}}}


def queue_pair(model, task, posted: list[dict], parts: tuple, effort: str) -> int:
    """Batch transport: queue the calls this board needs next and return how many were queued. The requests are
    pair_board's own (prompts and seeds), so pair_board afterwards finds every answer in the cache. Judges are queued
    together; a reviewer is queued only once the verdict it must see is in the cache."""
    from evo_blackboard.agents.batch_client import Deferred
    vs = views(posted, parts); scratch: list = []; queued = 0; judges: list = [None] * N
    for j in range(N):
        try:
            judges[j] = _judge(model, task, vs[j], parts, j, {}, effort, scratch)
        except Deferred:
            queued += 1
    if judges[0] is None:
        return queued
    prev = _verdict(judges[0]) if readable(judges[0]) else None
    for j in range(1, N):
        try:
            rec = _reviewer(model, task, vs[j], prev, parts, j, {}, effort, scratch)
        except Deferred:
            return queued + 1
        if readable(rec):
            prev = _verdict(rec)
    return queued


def queue_waves(model, units: list[dict], tasks: dict, effort: str, max_waves: int = 8) -> None:
    client = model.client
    for w in range(1, max_waves + 1):
        client.defer = True; queued = 0
        try:
            for u in units:
                queued += queue_pair(model, tasks[u["problem_id"]], u["posted"], seed_parts(u), effort)
        finally:
            client.defer = False
        print(f"[{time.strftime('%H:%M:%S')}] wave {w}: {queued} calls queued for {len(units)} boards", flush=True)
        if queued == 0:
            return
        print(f"[{time.strftime('%H:%M:%S')}] wave {w} back: {client.wait_deferred()}", flush=True)


def seed_parts(u: dict) -> tuple:
    return (SEED, u["model_set"], u["part"], u["problem_id"], u["board"])


def arc_tasks() -> dict:
    from scripts.a32.common import arc_tasks as _arc
    return _arc()


def list_tasks(model_set: str) -> dict[str, str]:
    """task -> benchmark, from the model's own confirmation lists."""
    d = MODEL_SETS[model_set]["lists"]
    return {t: src for f, src in LISTS for t in json.loads((ROOT / d / f"{f}.json").read_text())["evolution_pool"]}


def bank_for(model_set: str, ids: set[str]) -> dict[str, list[dict]]:
    if model_set == "luna":
        from scripts.a17.planted_board import load_proposals
        return load_proposals(ids)
    if model_set == "haiku":
        from scripts.a32.common import haiku_bank
        return haiku_bank()
    from scripts.cerberos import bank as bank_mod
    return bank_mod.read(ROOT / MODEL_SETS["gemma"]["bank"])[0]


def natural_units(model_set: str, per_task: int) -> tuple[list[dict], dict]:
    src = list_tasks(model_set); arc = arc_tasks(); bank = bank_for(model_set, set(src)); units = []; tasks = {}
    for p in sorted(src):
        answers = bank.get(p) or []
        if len(answers) < 2 * N:
            raise SystemExit(f"{model_set} {p}: {len(answers)} banked answers; refusing to draw boards")
        tasks[p] = arc[src[p]][p]
        for b in range(per_task):
            pick = random.Random(stable_seed("a40board", SEED, model_set, p, b)).sample(answers, N)
            units.append({"model_set": model_set, "part": "natural", "problem_id": p, "source": src[p], "board": b,
                          "posted": [{"grid": q["grid"], "rationale": q.get("rationale"), "confidence": q.get("confidence"),
                                      "exact": bool(q["exact"])} for q in pick],
                          "posted_from": [[q.get("source"), q.get("seed")] for q in pick]})
    return units, tasks


def planted_units() -> tuple[list[dict], dict]:
    from scripts.a19.common import planted_boards
    boards, tasks = planted_boards(117001, ["A"], 3, None, "docs/a17_data/rows.jsonl")
    units = [{"model_set": "luna", "part": "planted", "problem_id": b["problem_id"], "source": b["source"], "board": f"A-k1-{b['board']}",
              "posted": b["posted"]} for b in boards if b["k"] == 1]
    return units, {u["problem_id"]: tasks[u["problem_id"]] for u in units}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--model-set", choices=sorted(MODEL_SETS), required=True)
    ap.add_argument("--parts", nargs="+", choices=["natural", "planted"], default=["natural"])
    ap.add_argument("--boards-per-task", type=int, default=None, help="natural boards per task (default: the model set's)")
    ap.add_argument("--limit", type=int, default=None, help="first N boards of each part (fake test and smoke test)")
    ap.add_argument("--model", default=None, help="the served model name (gemma); default the model set's")
    ap.add_argument("--effort", default="medium"); ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=None, help="default: 0.0 for luna (as every Luna run), 1.0 otherwise")
    ap.add_argument("--extra-body-json", default=None, help="haiku default {\"top_p\":null,\"seed\":null}; gemma: as in its curves")
    ap.add_argument("--batch-json", default=None, help='haiku live (and luna, amendment 1): {"provider":"anthropic","cache":...,"ledger":...,"sync_below":200}')
    ap.add_argument("--provider-json", default=None, help='luna, amendment 1: OpenRouter provider routing, e.g. {"order":["openai/flex"],"allow_fallbacks":false}')
    ap.add_argument("--endpoint", default=None); ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--allow-temperature-zero", action="store_true")
    ap.add_argument("--concurrency", type=int, default=48); ap.add_argument("--call-cap", type=int, default=192)
    ap.add_argument("--price-in", type=float, default=0.10); ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ms = a.model_set; cfg = MODEL_SETS[ms]
    if "planted" in a.parts and ms != "luna":
        raise SystemExit("the planted part is Luna's only (A17's boards)")
    out = prepare_out(ROOT, a.out)
    units, tasks = [], {}
    for part in a.parts:
        us, ts = natural_units(ms, a.boards_per_task or cfg["boards_per_task"]) if part == "natural" else planted_units()
        units += us[: a.limit] if a.limit else us; tasks.update(ts)
    (out / "boards.json").write_text(json.dumps([{k: u[k] for k in ("model_set", "part", "problem_id", "source", "board")}
                                                 | {"posted_exact": [q["exact"] for q in u["posted"]], "posted_from": u.get("posted_from")}
                                                 for u in units], indent=0))
    temperature = a.temperature if a.temperature is not None else (0.0 if ms == "luna" else 1.0)
    model_name = a.model or cfg["model"]
    if a.mode == "live":
        load_env(ROOT)
        if ms == "luna" and a.batch_json:   # amendment 1: Luna through the Batch API too (the same requests, half price)
            model = LiveModel(model_name, a.max_tokens, None, temperature, 1.0, batch=json.loads(a.batch_json))
            queue_waves(model, units, tasks, a.effort)
        elif ms == "luna":   # --provider-json, amendment 1: e.g. OpenAI's flex tier (the same requests, half price)
            model = GatedModel(LiveModel(model_name, a.max_tokens, json.loads(a.provider_json) if a.provider_json else None), a.call_cap)
        elif ms == "haiku":
            if not a.batch_json:
                raise SystemExit("haiku live needs --batch-json (Batch API with an answer cache)")
            model = LiveModel(model_name, a.max_tokens, None, temperature, 1.0,
                              extra_body=json.loads(a.extra_body_json or '{"top_p":null,"seed":null}'), batch=json.loads(a.batch_json))
            queue_waves(model, units, tasks, a.effort)
        else:
            if not (model_name and a.endpoint):
                raise SystemExit("gemma live needs --model and --endpoint")
            check_local_sampling(a.endpoint, temperature, a.allow_temperature_zero)
            model = GatedModel(LiveModel(model_name, a.max_tokens, None, temperature, 1.0, endpoint=a.endpoint, api_key_env=a.api_key_env,
                                         extra_body=json.loads(a.extra_body_json) if a.extra_body_json else None), a.call_cap)
    else:
        model = FakeModel()
    calls = DurableLog(out / "calls_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()

    def loop() -> None:
        while not stop.wait(60):
            with LOCK:
                n, failed, done = len(calls), sum(c["call_failed"] for c in calls), len(rows_log)
            print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(units)} boards, "
                  f"{round((time.time() - t_start) / 60)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A40 {ms}: {len(units)} boards ({', '.join(a.parts)}), {len(tasks)} tasks, mode {a.mode}", flush=True)

    def job(u: dict) -> dict:
        task = tasks[u["problem_id"]]
        res = pair_board(model, task, u["posted"], seed_parts(u), {"part": u["part"], "board": u["board"]}, a.effort, calls,
                         parallel=a.mode == "live")
        row = {"model_set": ms, "part": u["part"], "problem_id": u["problem_id"], "source": u["source"], "board": u["board"],
               "posted_exact": [q["exact"] for q in u["posted"]], "k_posted": sum(q["exact"] for q in u["posted"]),
               "vote5_correct": plurality_vote([q["grid"] for q in u["posted"]])[0] == task.test_output, **res}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency if a.mode == "live" else 4) as ex:
        rows = list(ex.map(job, units))
    stop.set()
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    summ = {"model_set": ms, "model": model_name if a.mode == "live" else "fake", "mode": a.mode, "seed": SEED, "parts": a.parts,
            "boards": len(rows), "tasks": len(tasks), "calls": len(counted),
            "calls_by_role": {r: sum(c.get("role") == r for c in counted) for r in ("judge", "reviewer")},
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted), "length_outs": length_outs,
            "mean": {k: round(sum(r[k] for r in rows) / max(1, len(rows)), 4) for k in ("board_correct", "chain_last_correct", "chain_vote_correct", "vote5_correct")},
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 4),
            "price_per_million": [a.price_in, a.price_out], "temperature": temperature,
            **({"batch_json": a.batch_json} if a.batch_json else {}), **({"endpoint": a.endpoint} if a.endpoint else {}),
            **({"provider_json": a.provider_json} if a.provider_json else {}),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
