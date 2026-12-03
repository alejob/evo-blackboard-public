"""A31: a "paranoid" supervisor over the devil's advocate (registration: docs/exploratory_a31_paranoid_supervisor_2026-10-09.md).

Alejandro's question (2026-10-07): A26's supervisor is the same model as the deciders and shares their blind spot. What
if the supervisor is prompted to demand more? Would the same model then have different blind spots?

Design: A26's test with one thing changed, the supervisor's stance (evo_blackboard/experiments/supervisor.py):
  strict     hard to convince by the advocate's case: a claim counts only if reproduced step by step; unsure = fails
  doubting   hard to satisfy about the group's answer: the case fails only if every claim is found false; unsure = holds
Every advocate case is A26's (the logged case, in the shown order the deciders saw), so the three supervisors (A26's and
these two) judge exactly the same objections. Outcomes use common random numbers throughout:
  the case passes                      the banked advocate board's outcome (identical decider prompt), as in A26
  the case is withheld, as in A26      A26's banked deciders (identical withheld-case prompt)
  withheld here but passed in A26      4 new deciders with A26's withheld-case prompt, plurality as everywhere
So new decider calls are made only where this supervisor withholds a case that A26's supervisor let through.
  --part planted | natural   as A26        --stance strict | doubting        --mode fake | live
Logs: calls_partial.jsonl and rows_partial.jsonl (flushed record by record); at the end calls.jsonl, rows.jsonl (the
same fields as A26's rows, so scripts/a26/analyze_a26.py reads them, plus A26's verdict and outcome) and summary.json."""
from __future__ import annotations

import argparse, hashlib, json, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments.devils_advocate import leading_answer
from evo_blackboard.experiments.group_structure import deliberator_schema
from evo_blackboard.experiments.supervisor import SUPERVISOR_STANCES, render_supervisor_prompt, render_withheld_decider_prompt
from scripts.a19.common import LOCK, ROOT, DurableLog, prepare_out, visible
from scripts.a23.common import RULES, STRUCTURE, GatedModel
from scripts.a26.supervisor_test import N_DECIDERS, _tokens, natural_units, planted_units, supervisor_call
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, stable_seed

SEED = 131101


def a26_rows(part: str) -> dict:
    """A26's committed rows by (key, draw): its verdict, whether it withheld the case and its board's outcome."""
    return {(tuple(r["key"]), r["draw"]): r for r in map(json.loads, open(ROOT / f"docs/a26_data/{part}/rows.jsonl"))}


def run_unit(model, task, u: dict, stance: str, old: dict, effort: str, calls: list) -> dict:
    """One advocate case under this stance. `old` is A26's row for the same case."""
    posted = u["posted"]
    _, lead_slots = leading_answer(posted)
    order = list(range(len(posted)))
    random.Random(stable_seed("a22vis", *u["order_parts"])).shuffle(order)   # the shown order the advocate and deciders saw
    shown = [visible(posted[i]) for i in order]
    lead_numbers = sorted(order.index(slot) + 1 for slot in lead_slots)
    meta = {"part": u["part"], "key": u["key"], "draw": u["draw"], "stance": stance}
    row = {"part": u["part"], "key": u["key"], "draw": u["draw"], "stance": stance, "problem_id": u["problem_id"],
           "source": u["source"], "env": u.get("env"), "lead_count": len(lead_slots), "lead_correct": u["lead_correct"],
           "plain": u["plain"], "advocate": u["advocate"], "posted_exact": [bool(q.get("exact")) for q in posted],
           "a26_verdict": old["verdict"], "a26_withheld": bool(old["withheld"]), "a26_supervisor": int(old["supervisor"])}
    if (old["lead_correct"], old["plain"], old["advocate"]) != (u["lead_correct"], u["plain"], u["advocate"]):
        raise SystemExit(f"A26's row disagrees with the rebuilt case for {u['key']}, draw {u['draw']}")
    brief = u["brief"]
    none = {"supervisor": _tokens([]), "deciders": _tokens([])}
    if brief is None:   # nothing to check, as in A26
        row.update(verdict="no case", withheld=False, supervisor=u["advocate"], deciders_from="advocate bank", tokens=none)
        return row
    row["case_sha"] = hashlib.sha256(brief["case"].encode()).hexdigest()[:16]
    row["case_alternative"] = brief["alternative"]
    sup = supervisor_call(model, task, render_supervisor_prompt(task, shown, lead_numbers, brief, stance), effort,
                          stable_seed("a31sup", SEED, stance, *u["parts"]), {**meta, "role": "supervisor", "slot": 0}, calls)
    v = sup.get("verdict")
    verdict = "call failed" if sup["call_failed"] else ("unreadable" if v is None else v["verdict"])
    row.update(verdict=verdict, reason=(v or {}).get("reason"))
    if verdict != "fails":   # the case passes: the deciders see exactly A22's prompt, so the banked outcome stands
        row.update(withheld=False, supervisor=u["advocate"], deciders_from="advocate bank", tokens={"supervisor": _tokens([sup]), "deciders": _tokens([])})
        return row
    if old["withheld"]:      # A26 withheld the same case: its deciders answered the identical withheld-case prompt
        row.update(withheld=True, supervisor=int(old["supervisor"]), deciders_from="a26 bank",
                   tokens={"supervisor": _tokens([sup]), "deciders": _tokens([])})
        return row
    prompt = render_withheld_decider_prompt(task, shown, lead_numbers, RULES)
    decide = lambda j: one_call(model, task, prompt, deliberator_schema(task, STRUCTURE), effort,  # noqa: E731
                                stable_seed("a31dec", SEED, *u["parts"], j), {**meta, "role": "decider", "slot": j}, calls)
    with ThreadPoolExecutor(N_DECIDERS) as ex:
        deciders = list(ex.map(decide, range(N_DECIDERS)))
    grids = [d["grid"] for d in deciders]
    row.update(withheld=True, supervisor=int(plurality_vote(grids)[0] == task.test_output), deciders_from="new",
               deciders_correct=[g == task.test_output for g in grids], deciders_failed=sum(d["call_failed"] for d in deciders),
               tokens={"supervisor": _tokens([sup]), "deciders": _tokens(deciders)})
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--part", choices=["planted", "natural"], required=True)
    ap.add_argument("--stance", choices=sorted(SUPERVISOR_STANCES), required=True)
    ap.add_argument("--model", default="openai/gpt-6-luna"); ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=96, help="cases in flight")
    ap.add_argument("--call-cap", type=int, default=160, help="live: model calls in flight")
    ap.add_argument("--limit", type=int, default=None, help="first N cases only (fake testing and the smoke test)")
    ap.add_argument("--price-in", type=float, default=0.10); ap.add_argument("--price-out", type=float, default=0.50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = prepare_out(ROOT, a.out)
    units, tasks = planted_units() if a.part == "planted" else natural_units()
    old = a26_rows(a.part)
    if a.limit:
        units = units[:a.limit]
    if a.mode == "live":
        load_env(ROOT)
    model = FakeModel() if a.mode == "fake" else GatedModel(LiveModel(a.model, a.max_tokens, None), a.call_cap)
    calls = DurableLog(out / "calls_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()

    def tick() -> None:
        with LOCK:
            n, failed, done = len(calls), sum(c["call_failed"] for c in calls), len(rows_log)
        print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(units)} cases, "
              f"{round((time.time() - t_start) / 60)} min", flush=True)

    def loop() -> None:
        while not stop.wait(60):
            tick()
    threading.Thread(target=loop, daemon=True).start()
    print(f"A31 {a.part}, stance {a.stance}: {len(units)} advocate cases, mode {a.mode}", flush=True)

    def job(u):
        row = run_unit(model, tasks[u["problem_id"]], u, a.stance, old[(tuple(u["key"]), u["draw"])], a.effort, calls)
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
    verdicts: dict = {}; sources: dict = {}
    for r in rows:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
        sources[r["deciders_from"]] = sources.get(r["deciders_from"], 0) + 1
    summ = {"model": a.model, "part": a.part, "stance": a.stance, "mode": a.mode, "seed": SEED, "cases": len(rows),
            "tasks": len({r["problem_id"] for r in rows}), "verdicts": verdicts, "withheld": sum(r["withheld"] for r in rows),
            "withheld_in_a26": sum(r["a26_withheld"] for r in rows), "deciders_from": sources,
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
