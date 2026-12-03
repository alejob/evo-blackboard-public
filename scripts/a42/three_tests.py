"""A42: three tests of the sequence-of-calls hypothesis (registration:
docs/exploratory_a42_three_tests_2026-10-26.md; the note: docs/note_sequence_of_calls_hypothesis_2026-10-26.md).

  --test one_context  (H3, walls)  On A40's boards, one call does the board's work in one context: five separate
                      assessments, each ending in a grid, then a final answer. It reads judge 1's prompt with that
                      instruction added. Compared with A40's board (five separate calls) on the same boards.
  --test advocate     (H3 and specialization)  On consensus boards (3 or more of 5 posted answers agree) drawn from the
                      model's bank for its trap and middle-difficulty tasks: A22's board (1 devil's advocate, read by 4
                      deciders) against 5 judges who each make the case against the leading answer themselves, then
                      decide. Both 5 calls; both see the proposals in one shared order.
  --test mixed        (H4, best member)  On the tasks on both Luna's and Haiku's confirmation lists: boards whose 5
                      posted answers come from Luna's bank, from Haiku's, or from both (3 + 2, alternating), each judged
                      by the plain board (5 judges, plain_board's code) of the --model-set model.

Transport as A40 and A41: Luna synchronous on OpenAI's flex tier; Haiku through the Batch API (waves, then every board
read from the answer cache). --mode fake runs everything offline. Logs: calls_partial.jsonl, rows_partial.jsonl; at the
end calls.jsonl, rows.jsonl, boards.json and summary.json."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import parse_arc_response, plurality_vote, render_arc_prompt
from evo_blackboard.experiments.board_rules import ADOPT_POLICY_TEXT, _reply_instruction
from evo_blackboard.experiments.devils_advocate import (ADVOCATE_INSTRUCTION, lead_sentence, leading_answer,
                                                         render_advocate_decider_prompt, render_advocate_prompt)
from evo_blackboard.experiments.division_of_labor import _proposal_lines
from evo_blackboard.experiments.group_structure import deliberator_schema, render_deliberator_prompt, select_visible
from scripts.a19.common import LOCK, DurableLog, prepare_out, visible
from scripts.a22.advocate import N_DECIDERS, advocate_call
from scripts.a23.common import RULES, STRUCTURE, GatedModel
from scripts.a40.sequential import MODEL_SETS, list_tasks, natural_units, planted_units, seed_parts as a40_parts, views
from scripts.charter_evolution_arc import load_env
from scripts.group_structure_evolution import FakeModel, LiveModel, one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 142001
N = 5
MAX_TOKENS = 65_536
FLEX = '{"order":["openai/flex"],"allow_fallbacks":false}'
TRAP_LISTS = {"luna": ("docs/a25_data/tasks.json", "trap"), "haiku": ("docs/a32_data/haiku_task_classes.json", "trap")}
ADV_BOARDS_PER_TASK = 8      # consensus boards per task (test advocate)
ADV_DRAWS_PER_TASK = 80      # draws tried per task to find them
MIXED_BOARDS_PER_TASK = 12   # boards per task and source (test mixed)
SOURCES = ("luna", "haiku", "mixed")


class Queued(Exception):
    """Raised by the queue pass of a batch run in place of a board's result: some of its calls were queued."""


def _deferred():
    from evo_blackboard.agents.batch_client import Deferred
    return Deferred


def _try(fn, counter: list):
    """Run one call in the queue pass: count it if it was queued, else return its record."""
    try:
        return fn()
    except _deferred():
        counter[0] += 1
        return None


# ---------------------------------------------------------------- test one_context

ONE_CONTEXT_INSTRUCTION = (
    "Work through this as five separate, independent assessments, the way five different judges would. In each "
    "assessment, examine the worked examples and the proposals afresh and reach your own answer; do not simply carry an "
    "earlier assessment's conclusion forward. Then give your final answer.")
ONE_CONTEXT_REPLY = (
    'Reply with JSON only: {"assessments": [{"rationale": "<at most 60 tokens>", "output": [[...], [...]]}, '
    '<four more, five in all>], "output": [[...], [...]], "rationale": "<at most 60 tokens>", "confidence": "low" | '
    '"medium" | "high"}. The "output" after the assessments is your final answer. No prose, no code fences, no explanation.')


def one_context_prompt(task, posted: list[dict], parts: tuple) -> str:
    """Judge 1's prompt (A40's view 0), with the instruction inserted before the closing lines and the reply format
    replaced. Fails closed if the board prompt's closing wording changes."""
    base = render_deliberator_prompt(task, views(posted, parts)[0], STRUCTURE)
    tail = ADOPT_POLICY_TEXT[RULES.adopt_policy] + "\n\n" + _reply_instruction(RULES)
    if not base.endswith("\n\n" + tail):
        raise ValueError("board prompt tail not found; render_board_prompt wording changed")
    return base[: -len(tail)] + ONE_CONTEXT_INSTRUCTION + "\n\n" + ADOPT_POLICY_TEXT[RULES.adopt_policy] + "\n\n" + ONE_CONTEXT_REPLY


def one_context_schema(task) -> dict:
    s = deliberator_schema(task, STRUCTURE)
    grid = s["properties"]["output"]
    item = {"type": "object", "properties": {"rationale": {"type": "string"}, "output": grid},
            "required": ["rationale", "output"], "additionalProperties": False}
    props = {"assessments": {"type": "array", "items": item, "minItems": N, "maxItems": N}, **s["properties"]}
    return {**s, "properties": props, "required": list(props)}


def _assessments(text: str) -> list:
    """The five assessment grids of a one-context reply (None where unreadable), in order."""
    try:
        items = json.loads(text.strip()).get("assessments")
    except (ValueError, AttributeError):
        return [None] * N
    grids = []
    for it in (items if isinstance(items, list) else [])[:N]:
        g, _, errs = parse_arc_response(json.dumps({"output": it.get("output") if isinstance(it, dict) else None}))
        grids.append(None if errs else g)
    return grids + [None] * (N - len(grids))


class OneContextModel:
    """Wraps a model so that a one-context reply also yields its assessment grids (kept on the record by one_call's
    caller), and so that FakeModel answers in the one-context format."""
    def __init__(self, model):
        self.model, self.last = model, threading.local()

    def complete(self, task, prompt, seed, schema, effort):
        if isinstance(self.model, FakeModel):
            outs = [json.loads(self.model.complete(task, prompt, seed + k, schema, effort)[0])["output"] for k in range(N + 1)]
            text = json.dumps({"assessments": [{"rationale": f"a{k}", "output": outs[k]} for k in range(N)], "output": outs[N],
                               "rationale": "fake", "confidence": "medium"})
            return text, 900, 2500
        return self.model.complete(task, prompt, seed, schema, effort)


def one_context_call(model, task, posted, parts, meta, effort, calls) -> dict:
    """one_call, with the assessment grids parsed from the reply and kept on the record."""
    holder = {}

    class Grab:
        def complete(self, *a, **k):
            text, p, c = model.complete(*a, **k)
            holder["text"] = text
            return text, p, c
    rec = one_call(Grab(), task, one_context_prompt(task, posted, parts), one_context_schema(task), effort,
                   stable_seed("a42one", *parts), {**meta, "role": "one_context"}, calls)
    rec["assessment_grids"] = _assessments(holder["text"]) if not rec["call_failed"] and "text" in holder else [None] * N
    return rec


def run_one_context(model, u, task, prior, meta, effort, calls, queue=False) -> dict:
    parts = a40_parts(u)
    if queue:
        n = [0]; _try(lambda: one_context_call(model, task, u["posted"], parts, meta, effort, []), n)
        if n[0]:
            raise Queued
        return {}
    rec = one_context_call(model, task, u["posted"], parts, meta, effort, calls)
    grids = rec["assessment_grids"]; truth = task.test_output
    p = prior[(u["part"], u["problem_id"], str(u["board"]))]
    return {"one_plurality_correct": plurality_vote(grids)[0] == truth, "one_final_correct": rec["grid"] == truth,
            "one_assessments_correct": [g == truth for g in grids], "one_assessments_readable": sum(g is not None for g in grids),
            "one_distinct_answers": len({json.dumps(g) for g in grids if g is not None}),
            "one_failed": rec["call_failed"], "one_tokens": {"prompt": rec.get("prompt_tokens") or 0, "completion": rec.get("completion_tokens") or 0},
            "board_correct": p["board_correct"], "judge1_correct": p["judges_correct"][0], "judges_correct": p["judges_correct"],
            "board_tokens": p["tokens"]["judges"], "board_failed": p["failed"]["judges"],
            "k_posted": p["k_posted"]}


# ---------------------------------------------------------------- test advocate

SELF_ADVOCATE_TEXT = (
    " Before you answer, act as your own devil's advocate: make the strongest honest case that this answer is wrong. "
    "Work out the rule behind it from its rationale, apply that rule to the input of every worked example, and say "
    "exactly where it fails to reproduce an example's output, or what in the rule the examples do not support. If another "
    "posted proposal is the better answer, say which. Every objection must point to a specific worked example or a "
    "specific step of the stated rule: do not invent problems. Then weigh your case on its merits. The answer under "
    "scrutiny should be kept only if it survives the objections.")
SELF_ADVOCATE_REPLY = (
    'Reply with JSON only: {"case_against": "<at most 200 words>", "output": [[...], [...]], "rationale": "<at most 60 '
    'tokens>", "confidence": "low" | "medium" | "high"}. No prose, no code fences, no explanation.')


def render_self_advocate_prompt(task, shown: list[dict], lead_numbers: list[int]) -> str:
    """The advocate board's decider prompt with the advocate's case replaced by the judge's own: the same task block,
    proposals, leading-answer sentence and weighing rule (ADVOCATE_INSTRUCTION's content, addressed to the judge)."""
    n = len(shown)
    blocks = [render_arc_prompt(task, mode="test_only").rstrip(), "", "---", "",
              f"{n} other workers independently attempted this task. Their proposals are listed below in no particular "
              "order. They are proposals, not answers: any, all, or none of them may be wrong.", ""]
    for i, prop in enumerate(shown, start=1):
        blocks += _proposal_lines(i, prop, True, True) + [""]
    blocks += [lead_sentence(lead_numbers) + SELF_ADVOCATE_TEXT, "", ADOPT_POLICY_TEXT[RULES.adopt_policy], "", SELF_ADVOCATE_REPLY]
    return "\n".join(blocks)


def self_advocate_schema(task) -> dict:
    s = deliberator_schema(task, STRUCTURE)
    props = {"case_against": {"type": "string"}, **s["properties"]}
    return {**s, "properties": props, "required": list(props)}


def _shared_order(posted: list[dict], parts: tuple):
    lead, lead_slots = leading_answer(posted)
    order = list(range(len(posted)))
    random.Random(stable_seed("a22vis", *parts)).shuffle(order)   # A22's one shared order per board
    shown = [visible(posted[i]) for i in order]
    return lead, lead_slots, order, shown, sorted(order.index(s) + 1 for s in lead_slots)


def run_advocate(model, u, task, prior, meta, effort, calls, queue=False) -> dict:
    """Both institutions on one consensus board. The specialist board is A22's run_board, call for call (same prompts,
    seeds and shared order); written out here so a batch run can queue its two waves."""
    parts = (SEED, u["model_set"], "advocate", u["problem_id"], u["board"])
    lead, lead_slots, order, shown, lead_numbers = _shared_order(u["posted"], parts)
    adv_prompt = render_advocate_prompt(task, shown, lead_numbers)
    self_prompt = render_self_advocate_prompt(task, shown, lead_numbers)
    adv = lambda log: advocate_call(model, task, adv_prompt, len(u["posted"]), lead_numbers, effort,  # noqa: E731
                                    stable_seed("a22adv", *parts), {**meta, "role": "advocate", "slot": 0}, log)
    dec = lambda brief, j, log: one_call(model, task, render_advocate_decider_prompt(task, shown, lead_numbers, brief, RULES),  # noqa: E731
                                         deliberator_schema(task, STRUCTURE), effort, stable_seed("a22dec", *parts, j),
                                         {**meta, "role": "decider", "slot": j}, log)
    slf = lambda j, log: one_call(model, task, self_prompt, self_advocate_schema(task), effort, stable_seed("a42self", *parts, j),  # noqa: E731
                                  {**meta, "role": "self_advocate", "slot": j}, log)
    if queue:
        n = [0]; scratch: list = []
        a = _try(lambda: adv(scratch), n)
        if a is not None:
            for j in range(N_DECIDERS):
                _try(lambda: dec(a.get("brief"), j, scratch), n)
        for j in range(N):
            _try(lambda: slf(j, scratch), n)
        if n[0]:
            raise Queued
        return {}
    a = adv(calls); brief = a.get("brief")
    with ThreadPoolExecutor(N_DECIDERS + N) as ex:
        dfut = [ex.submit(dec, brief, j, calls) for j in range(N_DECIDERS)]
        sfut = [ex.submit(slf, j, calls) for j in range(N)]
        deciders = [f.result() for f in dfut]; selfs = [f.result() for f in sfut]
    truth = task.test_output
    tok = lambda recs: {"prompt": sum(r.get("prompt_tokens") or 0 for r in recs), "completion": sum(r.get("completion_tokens") or 0 for r in recs)}  # noqa: E731
    return {"lead_count": len(lead_slots), "lead_correct": lead is not None and lead == truth,
            "specialist_correct": plurality_vote([d["grid"] for d in deciders])[0] == truth,
            "self_correct": plurality_vote([s["grid"] for s in selfs])[0] == truth,
            "deciders_correct": [d["grid"] == truth for d in deciders], "selfs_correct": [s["grid"] == truth for s in selfs],
            "specialist_kept_lead": plurality_vote([d["grid"] for d in deciders])[0] == lead,
            "self_kept_lead": plurality_vote([s["grid"] for s in selfs])[0] == lead,
            "advocate_failed": a["call_failed"], "advocate_unreadable": not a["call_failed"] and brief is None,
            "failed": {"specialist": int(a["call_failed"]) + sum(d["call_failed"] for d in deciders), "self": sum(s["call_failed"] for s in selfs)},
            "tokens": {"specialist": tok([a] + deciders), "self": tok(selfs)}}


def advocate_units(ms: str) -> tuple[list[dict], dict]:
    """Consensus boards from the model's bank on its trap and middle-difficulty tasks: per task, draws of 5 answers
    (seeded) until ADV_BOARDS_PER_TASK boards with 3 or more agreeing are found (at most ADV_DRAWS_PER_TASK draws)."""
    from scripts.a40.sequential import arc_tasks, bank_for
    path, key = TRAP_LISTS[ms]
    trap = set(json.loads((ROOT / path).read_text())[key]); listed = list_tasks(ms); middle = set(listed)
    arc = arc_tasks(); both = set(arc["arc1"]) & set(arc["arc2"])
    src = {**{p: s for s in ("arc1", "arc2") for p in arc[s] if p not in both}, **listed}   # an id in both sets only if listed
    ids = sorted(trap | middle); bank = bank_for(ms, set(ids)); units = []; tasks = {}
    for p in ids:
        answers = bank.get(p) or []
        if p not in src or len(answers) < 2 * N:
            continue
        tasks[p] = arc[src[p]][p]; found = 0
        for d in range(ADV_DRAWS_PER_TASK):
            pick = random.Random(stable_seed("a42advboard", SEED, ms, p, d)).sample(answers, N)
            posted = [{"grid": q["grid"], "rationale": q.get("rationale"), "confidence": q.get("confidence"), "exact": bool(q["exact"])} for q in pick]
            if len(leading_answer(posted)[1]) >= 3:
                units.append({"model_set": ms, "part": "advocate", "env": "trap" if p in trap else "middle", "problem_id": p,
                              "source": src[p], "board": d, "posted": posted, "posted_from": [[q.get("source"), q.get("seed")] for q in pick]})
                found += 1
                if found == ADV_BOARDS_PER_TASK:
                    break
    return units, tasks


# ---------------------------------------------------------------- test mixed

def mixed_units() -> tuple[list[dict], dict]:
    """On the tasks on both models' confirmation lists: per task and board, 5 posted answers from Luna's bank, from
    Haiku's, or mixed (3 Luna + 2 Haiku on even boards, 2 + 3 on odd), drawn without replacement and shuffled."""
    from scripts.a40.sequential import arc_tasks, bank_for
    L, H = list_tasks("luna"), list_tasks("haiku"); ids = sorted(set(L) & set(H))
    banks = {"luna": bank_for("luna", set(ids)), "haiku": bank_for("haiku", set(ids))}
    arc = arc_tasks(); units = []; tasks = {}
    for p in ids:
        tasks[p] = arc[L[p]][p]
        for b in range(MIXED_BOARDS_PER_TASK):
            for s in SOURCES:
                rng = random.Random(stable_seed("a42mixboard", SEED, s, p, b))
                if s == "mixed":
                    nl = 3 if b % 2 == 0 else 2
                    pick = [("luna", q) for q in rng.sample(banks["luna"][p], nl)] + [("haiku", q) for q in rng.sample(banks["haiku"][p], N - nl)]
                    rng.shuffle(pick)
                else:
                    pick = [(s, q) for q in rng.sample(banks[s][p], N)]
                posted = [{"grid": q["grid"], "rationale": q.get("rationale"), "confidence": q.get("confidence"), "exact": bool(q["exact"])} for _, q in pick]
                units.append({"model_set": None, "part": "mixed", "posted_source": s, "problem_id": p, "source": L[p], "board": b,
                              "posted": posted, "posted_models": [m for m, _ in pick], "posted_from": [[q.get("source"), q.get("seed")] for _, q in pick]})
    return units, tasks


def run_mixed(model, u, task, prior, meta, effort, calls, queue=False) -> dict:
    """plain_board's five judges (its prompts, views and seed rule) on this board."""
    parts = (SEED, u["model_set"], "mixed", u["posted_source"], u["problem_id"], u["board"])
    shown = [{"slot": n, "grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"]} for n, q in enumerate(u["posted"])]
    judge = lambda j, log: one_call(model, task, render_deliberator_prompt(task, select_visible(shown, STRUCTURE, random.Random(stable_seed("a23vis", *parts, j))), STRUCTURE),  # noqa: E731
                                    deliberator_schema(task, STRUCTURE), effort, stable_seed("a23del", *parts, j), {**meta, "role": "deliberator", "slot": j}, log)
    if queue:
        n = [0]; scratch: list = []
        for j in range(N):
            _try(lambda: judge(j, scratch), n)
        if n[0]:
            raise Queued
        return {}
    with ThreadPoolExecutor(N) as ex:
        recs = list(ex.map(lambda j: judge(j, calls), range(N)))
    truth = task.test_output
    return {"board_correct": plurality_vote([r["grid"] for r in recs])[0] == truth, "judges_correct": [r["grid"] == truth for r in recs],
            "vote5_correct": plurality_vote([q["grid"] for q in u["posted"]])[0] == truth, "k_posted": sum(q["exact"] for q in u["posted"]),
            "k_posted_luna": sum(q["exact"] for q, m in zip(u["posted"], u["posted_models"]) if m == "luna"),
            "failed": sum(r["call_failed"] for r in recs),
            "tokens": {"prompt": sum(r.get("prompt_tokens") or 0 for r in recs), "completion": sum(r.get("completion_tokens") or 0 for r in recs)}}


# ---------------------------------------------------------------- the run

TESTS = {"one_context": run_one_context, "advocate": run_advocate, "mixed": run_mixed}


def build_units(test: str, ms: str, limit: int | None) -> tuple[list[dict], dict]:
    if test == "one_context":
        units, tasks = [], {}
        for part in (["natural", "planted"] if ms == "luna" else ["natural"]):
            us, ts = natural_units(ms, MODEL_SETS[ms]["boards_per_task"]) if part == "natural" else planted_units()
            units += us; tasks.update(ts)
        a40 = {(b["part"], b["problem_id"], str(b["board"])): b for b in json.loads((ROOT / "runs/a40" / ms / "boards.json").read_text())}
        for u in units:
            b = a40.get((u["part"], u["problem_id"], str(u["board"])))
            if b is None or b["posted_exact"] != [q["exact"] for q in u["posted"]] or b.get("posted_from") != u.get("posted_from"):
                raise SystemExit(f"board {u['part']} {u['problem_id']} {u['board']} differs from A40's; refusing to run")
    elif test == "advocate":
        units, tasks = advocate_units(ms)
    else:
        units, tasks = mixed_units()
        for u in units:
            u["model_set"] = ms
    if limit:   # the first boards in order; for mixed, whole (task, board) triples
        units = units[: limit * (3 if test == "mixed" else 1)]
    return units, tasks


def a40_rows(ms: str) -> dict:
    path = ROOT / "runs/a40" / ms / "rows.jsonl"
    return {(r["part"], r["problem_id"], str(r["board"])): r for r in map(json.loads, path.read_text().splitlines()) if r}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fake", "live"], required=True)
    ap.add_argument("--test", choices=sorted(TESTS), required=True)
    ap.add_argument("--model-set", choices=["luna", "haiku"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-json", default=None); ap.add_argument("--provider-json", default=FLEX)
    ap.add_argument("--concurrency", type=int, default=64); ap.add_argument("--call-cap", type=int, default=96)
    ap.add_argument("--price-in", type=float, default=0.05); ap.add_argument("--price-out", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ms, test = a.model_set, a.test
    if ms == "haiku" and a.mode == "live" and not a.batch_json:
        raise SystemExit("haiku live needs --batch-json")
    out = prepare_out(ROOT, a.out)
    units, tasks = build_units(test, ms, a.limit)
    prior = a40_rows(ms) if test == "one_context" else {}
    (out / "boards.json").write_text(json.dumps([{k: u.get(k) for k in ("model_set", "part", "env", "posted_source", "problem_id", "source", "board", "posted_models", "posted_from")}
                                                 | {"posted_exact": [q["exact"] for q in u["posted"]]} for u in units], indent=0))
    if a.mode == "live":
        load_env(ROOT)
        if ms == "luna":
            model = GatedModel(LiveModel(MODEL_SETS[ms]["model"], MAX_TOKENS, json.loads(a.provider_json)), a.call_cap)
        else:
            model = LiveModel(MODEL_SETS[ms]["model"], MAX_TOKENS, None, 1.0, 1.0, extra_body={"top_p": None, "seed": None}, batch=json.loads(a.batch_json))
    else:
        model = FakeModel()
    if test == "one_context":
        model_used = OneContextModel(model)
    else:
        model_used = model
    run = TESTS[test]; effort = "medium"
    calls = DurableLog(out / "calls_partial.jsonl"); rows_log = DurableLog(out / "rows_partial.jsonl")
    t_start = time.time(); stop = threading.Event()

    def loop() -> None:
        while not stop.wait(60):
            with LOCK:
                n, failed, done = len(calls), sum(c["call_failed"] for c in calls), len(rows_log)
            print(f"[{time.strftime('%H:%M:%S')}] {n} call records, {failed} failed, {done} of {len(units)} boards, "
                  f"{round((time.time() - t_start) / 60)} min", flush=True)
    threading.Thread(target=loop, daemon=True).start()
    print(f"A42 {test} {ms}: {len(units)} boards, {len(tasks)} tasks, mode {a.mode}", flush=True)

    client = getattr(model, "client", None)
    if a.mode == "live" and ms == "haiku":   # waves: queue what each board needs next, wait, until nothing is left
        for w in range(1, 6):
            client.defer = True; queued = 0
            try:
                for i, u in enumerate(units):
                    try:
                        run(model_used, u, tasks[u["problem_id"]], prior, {}, effort, [], queue=True)
                    except Queued:
                        queued += 1
            finally:
                client.defer = False
            print(f"[{time.strftime('%H:%M:%S')}] wave {w}: {queued} boards with calls queued", flush=True)
            if queued == 0:
                break
            print(f"[{time.strftime('%H:%M:%S')}] wave {w} back: {client.wait_deferred()}", flush=True)

    def job(i: int) -> dict:
        u = units[i]; task = tasks[u["problem_id"]]
        res = run(model_used, u, task, prior, {"part": u["part"], "board": u["board"], "unit": i}, effort, calls)
        row = {"test": test, "model_set": ms, "part": u["part"], "env": u.get("env"), "posted_source": u.get("posted_source"),
               "problem_id": u["problem_id"], "source": u["source"], "board": u["board"], **res}
        with LOCK:
            rows_log.append(row)
        return row

    with ThreadPoolExecutor(a.concurrency if a.mode == "live" else 4) as ex:
        rows = list(ex.map(job, range(len(units))))
    stop.set()
    counted = [c for c in calls if not c.get("is_retry_source")]
    length_outs = sum(1 for c in calls if c["call_failed"] and "'length'" in (c.get("error") or ""))
    base = sum(c["prompt_tokens"] for c in calls) / 1e6 * a.price_in + sum(c["completion_tokens"] for c in calls) / 1e6 * a.price_out
    by_role = collections.Counter(c.get("role") for c in counted)
    summ = {"test": test, "model_set": ms, "model": MODEL_SETS[ms]["model"] if a.mode == "live" else "fake", "mode": a.mode, "seed": SEED,
            "boards": len(rows), "tasks": len(tasks), "calls": len(counted), "calls_by_role": dict(by_role),
            "failed_after_retry": sum(c["call_failed"] for c in counted), "retried": len(calls) - len(counted), "length_outs": length_outs,
            "mean_completion_by_role": {r: round(sum(c["completion_tokens"] for c in counted if c.get("role") == r and not c["call_failed"])
                                                 / max(1, sum(1 for c in counted if c.get("role") == r and not c["call_failed"]))) for r in by_role},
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
