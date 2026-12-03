"""A26: a supervisor over the devil's advocate (registration: docs/exploratory_a26_supervisor_2026-10-05.md).

The question (Alejandro, 2026-10-04): does another layer over the advocate pay? The supervisor checks the advocate's case
against the worked examples before the deciders see it, and withholds the case if it does not hold up
(evo_blackboard/experiments/supervisor.py). It only removes objections; otherwise the deciders see exactly A22's prompt.

Design: every advocate case already run on these boards is reused as it was logged, with the same shown order, so the
supervisor checks exactly the case the deciders saw, and where the case passes, the supervisor board's outcome IS the
banked advocate board's outcome (identical prompt; common random numbers). New decider calls are made only where the
supervisor withholds the case: 4 deciders with the withheld-case prompt, plurality as everywhere.
  --part planted   A17's 1,060 ARC-AGI-1 consensus boards (A22, A23, A24), three advocate draws each: draw 0 is A22's
                   planted run, draws 1 and 2 are A23's bank. Banked outcomes: A17/A22 rows and A23's bank rows.
  --part natural   A25's 661 natural consensus boards (13 trap tasks, 42 reliable tasks), one advocate draw each, the
                   pools rebuilt from docs/a25_data/tasks.json.
  --mode fake      fake supervisor replies (every parse path) and FakeModel deciders;  --mode live  OpenRouter.

Logs, append-only and flushed record by record: calls_partial.jsonl, rows_partial.jsonl; at the end calls.jsonl,
rows.jsonl (unit order) and summary.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
from evo_blackboard.experiments.devils_advocate import leading_answer
from evo_blackboard.experiments.group_structure import deliberator_schema
from evo_blackboard.experiments.supervisor import (parse_supervisor, render_supervisor_prompt, render_withheld_decider_prompt,
                                                   supervisor_schema)
from scripts.a17.planted_board import load_proposals
from scripts.a19.common import LOCK, ROOT, DurableLog, prepare_out, visible
from scripts.a23.common import RULES, STRUCTURE, GatedModel, board_key, consensus_boards
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, stable_seed

SEED = 126001
N_DECIDERS = 4
A22_SEED, A23_BANK_SEED, A25_SEED = 122001, 123001, 125001


def _advocates(path: str, key) -> dict:
    out = {}
    for line in open(ROOT / path):
        c = json.loads(line)
        if c.get("role") == "advocate" and not c.get("is_retry_source"):
            out[key(c)] = c
    return out


def planted_units() -> tuple[list[dict], dict]:
    """1,060 consensus boards x 3 advocate draws, with the logged case, the shown order and the banked outcomes."""
    right, wrong, tasks = consensus_boards()
    boards = sorted(right + wrong, key=board_key)
    wrong_keys = {board_key(b) for b in wrong}
    k4 = lambda r: (r["version"], r["problem_id"], r["k"], r["board"])  # noqa: E731
    a17 = {k4(r): r for r in map(json.loads, open(ROOT / "docs/a17_data/rows.jsonl"))}
    a22 = {k4(r): r for r in map(json.loads, open(ROOT / "docs/a22_data/planted_rows.jsonl"))}
    bank = {(r["draw"], r["institution"]) + k4(r): r for r in map(json.loads, open(ROOT / "docs/a23_data/bank_rows.jsonl"))}
    adv0 = _advocates("runs/a22/planted/calls.jsonl", k4)
    adv12 = _advocates("runs/a23/bank/calls.jsonl", lambda c: (c["draw"],) + k4(c))
    units = []
    for b in boards:
        k = board_key(b)
        for d in (0, 1, 2):
            if d == 0:
                order_parts, adv = (A22_SEED, "planted", *k), adv0[k]
                plain, advocate = int(a17[k]["board_correct"]), int(a22[k]["DA"]["board_correct"])
            else:
                order_parts, adv = (A23_BANK_SEED, "bank", d, "advocate", *k), adv12[(d,) + k]
                plain, advocate = int(bank[(d, "plain") + k]["board_correct"]), int(bank[(d, "advocate") + k]["board_correct"])
            if (k in wrong_keys) == bool(a22[k]["lead_correct"]):
                raise SystemExit(f"leader status disagrees with A22 for {k}")
            units.append({"part": "planted", "key": list(k), "draw": d, "problem_id": b["problem_id"], "source": "arc1",
                          "posted": b["posted"], "order_parts": order_parts, "brief": adv.get("brief"),
                          "lead_correct": k not in wrong_keys, "plain": plain, "advocate": advocate,
                          "parts": (SEED, "planted", d, *k)})
    return units, tasks


def natural_units() -> tuple[list[dict], dict]:
    """A25's 661 natural consensus boards, rebuilt from the stored pool ids, with A25's logged case and outcomes."""
    meta = json.loads((ROOT / "docs/a25_data/tasks.json").read_text())
    rows = {(r["env"], r["problem_id"], r["pool"]): r for r in map(json.loads, open(ROOT / "docs/a25_data/rows.jsonl"))}
    atlas = json.loads((ROOT / "docs/a10_data/a10_task_atlas.json").read_text())
    src = {t["problem_id"]: b for b, v in atlas.items() for t in v["tasks"]}
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    ids = set(meta["trap"]) | set(meta["reliable"])
    tasks = {p: (a1 if src[p] == "arc1" else a2)[p] for p in ids}
    props = load_proposals(ids)
    adv = _advocates("runs/a25/run/calls.jsonl", lambda c: (c["env"], c["problem_id"], c["pool"]))
    units = []
    for env, p, i, pool_ids in meta["pools"]:
        index = {(q["source"], q["seed"]): q for q in props[p]}
        posted = [index[(s, sd)] for s, sd in pool_ids]
        r = rows[(env, p, i)]
        lead, _ = leading_answer(posted)
        if (lead == tasks[p].test_output) != r["lead_correct"]:
            raise SystemExit(f"rebuilt pool disagrees with A25's row for {(env, p, i)}")
        units.append({"part": "natural", "key": [env, p, i], "draw": 0, "env": env, "problem_id": p, "source": src[p],
                      "posted": posted, "order_parts": (A25_SEED, env, p, i, "advocate"), "brief": adv[(env, p, i)].get("brief"),
                      "lead_correct": r["lead_correct"], "plain": r["plain"], "advocate": r["advocate"],
                      "parts": (SEED, "natural", env, p, i)})
    return units, tasks


def fake_supervisor_reply(seed: int) -> str:
    rng = random.Random(seed)
    if rng.random() < 0.005:
        raise RuntimeError("fake transport failure")   # exercises the retry path
    r = rng.random()
    if r < 0.01:
        return "not json at all"
    if r < 0.02:
        return json.dumps({"verdict": "maybe", "reason": "x"})
    return json.dumps({"verdict": rng.choice(["holds", "fails", "fails", "unsure"]), "reason": f"fake reason {seed % 89}"})


def supervisor_call(model, task, prompt: str, effort: str, seed: int, meta: dict, calls: list, retries: int = 1,
                    attempt: int = 0) -> dict:
    """The supervisor's call, with one_call's retry rule. Records the parsed verdict (or the raw text if unreadable)."""
    rec = {**meta, "problem_id": task.problem_id, "seed": seed, "attempt": attempt}
    try:
        if isinstance(model, FakeModel):
            text, p, c = fake_supervisor_reply(seed), 1200, 500
        else:
            text, p, c = model.complete(task, prompt, seed, supervisor_schema(), effort)
    except Exception as exc:  # noqa: BLE001 - one bad call must not end the run
        rec.update(call_failed=True, error=f"{type(exc).__name__}: {exc}"[:200], verdict=None, parse_errors=["call failed"],
                   prompt_tokens=0, completion_tokens=0)
        if attempt < retries:
            rec["is_retry_source"] = True
            with LOCK:
                calls.append(rec)
            return supervisor_call(model, task, prompt, effort, seed + 50_021 * (attempt + 1), meta, calls, retries, attempt + 1)
    else:
        parsed, errors = parse_supervisor(text)
        rec.update(call_failed=False, verdict=parsed, parse_errors=errors, prompt_tokens=p, completion_tokens=c,
                   completion_chars=len(text))
        if parsed is None:
            rec["raw_text"] = text[:5000]
    with LOCK:
        calls.append(rec)
    return rec


def _tokens(recs: list[dict]) -> dict:
    return {"prompt": sum(r.get("prompt_tokens") or 0 for r in recs),
            "completion": sum(r.get("completion_tokens") or 0 for r in recs), "calls": len(recs)}


def run_unit(model, task, u: dict, effort: str, calls: list) -> dict:
    """One advocate case: the supervisor checks it; if the case fails, 4 new deciders answer without it."""
    posted = u["posted"]
    lead, lead_slots = leading_answer(posted)
    order = list(range(len(posted)))
    random.Random(stable_seed("a22vis", *u["order_parts"])).shuffle(order)   # the shown order the advocate and deciders saw
    shown = [visible(posted[i]) for i in order]
    lead_numbers = sorted(order.index(slot) + 1 for slot in lead_slots)
    meta = {"part": u["part"], "key": u["key"], "draw": u["draw"]}
    row = {"part": u["part"], "key": u["key"], "draw": u["draw"], "problem_id": u["problem_id"], "source": u["source"],
           "env": u.get("env"), "lead_count": len(lead_slots), "lead_correct": u["lead_correct"], "plain": u["plain"],
           "advocate": u["advocate"], "posted_exact": [bool(q.get("exact")) for q in posted]}
    brief = u["brief"]
    if brief is None:   # nothing to check: the deciders saw "(the advocate's reply could not be read)"
        row.update(verdict="no case", withheld=False, supervisor=u["advocate"], tokens={"supervisor": _tokens([]), "deciders": _tokens([])})
        return row
    row["case_sha"] = hashlib.sha256(brief["case"].encode()).hexdigest()[:16]
    row["case_alternative"] = brief["alternative"]
    sup = supervisor_call(model, task, render_supervisor_prompt(task, shown, lead_numbers, brief), effort,
                          stable_seed("a26sup", *u["parts"]), {**meta, "role": "supervisor", "slot": 0}, calls)
    v = sup.get("verdict")
    verdict = "call failed" if sup["call_failed"] else ("unreadable" if v is None else v["verdict"])
    row.update(verdict=verdict, reason=(v or {}).get("reason"))
    if verdict != "fails":   # the case passes: the deciders see exactly A22's prompt, so the banked outcome stands
        row.update(withheld=False, supervisor=u["advocate"], tokens={"supervisor": _tokens([sup]), "deciders": _tokens([])})
        return row
    prompt = render_withheld_decider_prompt(task, shown, lead_numbers, RULES)
    decide = lambda j: one_call(model, task, prompt, deliberator_schema(task, STRUCTURE), effort,  # noqa: E731
                                stable_seed("a26dec", *u["parts"], j), {**meta, "role": "decider", "slot": j}, calls)
    with ThreadPoolExecutor(N_DECIDERS) as ex:
        deciders = list(ex.map(decide, range(N_DECIDERS)))
    grids = [d["grid"] for d in deciders]
    row.update(withheld=True, supervisor=int(plurality_vote(grids)[0] == task.test_output),
               deciders_correct=[g == task.test_output for g in grids], deciders_failed=sum(d["call_failed"] for d in deciders),
               tokens={"supervisor": _tokens([sup]), "deciders": _tokens(deciders)})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--part", choices=["planted", "natural"], required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=96, help="units in flight")
    ap.add_argument("--call-cap", type=int, default=160, help="live: model calls in flight")
    ap.add_argument("--limit", type=int, default=None, help="first N units only (fake testing and the smoke test)")
    ap.add_argument("--price-in", type=float, default=0.10)
    ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    units, tasks = planted_units() if a.part == "planted" else natural_units()
    if a.limit:
        units = units[:a.limit]
    if a.mode == "live":
        load_env(ROOT)
    model = FakeModel() if a.mode == "fake" else GatedModel(LiveModel(a.model, a.max_tokens, None), a.call_cap)
    calls = DurableLog(out / "calls_partial.jsonl")
    rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()

    def tick():
        with LOCK:
            n, failed, done = len(calls), sum(c["call_failed"] for c in calls), len(rows_log)
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(units)} cases, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop():
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()
    print(f"A26 {a.part}: {len(units)} advocate cases, mode {a.mode}", flush=True)

    def job(u):
        row = run_unit(model, tasks[u["problem_id"]], u, a.effort, calls)
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(job, units))
    stop.set(); tick()
    counted = [c for c in calls if not c.get("is_retry_source")]
    by_role = {r: [c for c in counted if c.get("role") == r] for r in ("supervisor", "decider")}
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    verdicts: dict = {}
    for r in rows:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    summ = {"model": a.model, "part": a.part, "mode": a.mode, "seed": SEED, "cases": len(rows),
            "tasks": len({r["problem_id"] for r in rows}), "verdicts": verdicts, "withheld": sum(r["withheld"] for r in rows),
            "calls": len(counted), "calls_by_role": {r: len(v) for r, v in by_role.items()},
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted),
            "length_outs": length_outs,
            "mean_tokens": {r: {"prompt": round(sum(c["prompt_tokens"] for c in v) / max(1, len(v))),
                                "completion": round(sum(c["completion_tokens"] for c in v) / max(1, len(v)))}
                            for r, v in by_role.items()},
            "cost_usd_incl_length_outs": round(base + length_outs * a.max_tokens / 1e6 * a.price_out, 2),
            "elapsed_minutes": round((time.time() - t_start) / 60, 1)}
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))
    for log in (calls, rows_log):
        log.close()


if __name__ == "__main__":
    main()
