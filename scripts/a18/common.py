"""A18 shared pieces: one refuter call (with the same retry rule as one_call) and a decider stage, both recording call
logs in the format of the other runners."""
from __future__ import annotations
import json, random, sys, pathlib
from typing import Any
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from evo_blackboard.experiments.division_of_labor import parse_verdicts, refuter_schema, render_decider_prompt, render_refuter_prompt
from evo_blackboard.experiments.group_structure import _board_rules, deliberator_schema
from scripts.group_structure_evolution import LOCK, FakeModel, one_call, stable_seed


def refute_call(model, task, prompt: str, schema: dict, effort: str, seed: int, n_posted: int, meta: dict[str, Any],
                calls_log: list[dict], retries: int = 1, attempt: int = 0) -> dict:
    rec = {**meta, "role": "refuter", "problem_id": task.problem_id, "seed": seed, "attempt": attempt}
    try:
        if isinstance(model, FakeModel):   # offline stand-in: random verdicts, so the plumbing can be tested
            rng = random.Random(seed)
            text = json.dumps({"verdicts": [{"proposal": i, "fits_all_examples": rng.random() < 0.4,
                                             "first_failing_example": rng.randrange(0, len(task.train_pairs) + 1),
                                             "note": "fake note"} for i in range(1, n_posted + 1)]})
            p, c = 800, 120
        else:
            text, p, c = model.complete(task, prompt, seed, schema, effort)
    except Exception as exc:  # noqa: BLE001 - one bad call must not end the run
        rec.update(call_failed=True, error=f"{type(exc).__name__}: {exc}"[:200], verdicts=None, parse_errors=["call failed"],
                   prompt_tokens=0, completion_tokens=0)
        if attempt < retries:
            rec["is_retry_source"] = True
            with LOCK:
                calls_log.append(rec)
            return refute_call(model, task, prompt, schema, effort, seed + 50_021 * (attempt + 1), n_posted, meta, calls_log,
                               retries, attempt + 1)
    else:
        verdicts, errors = parse_verdicts(text, n_posted)
        rec.update(call_failed=False, verdicts={str(k): v for k, v in verdicts.items()} if verdicts else None,
                   parse_errors=errors, prompt_tokens=p, completion_tokens=c)
    with LOCK:
        calls_log.append(rec)
    return rec


def refuter_job(model, task, posted: list[dict], r: int, seed_parts: tuple, effort: str, meta: dict, calls: list[dict]) -> list:
    """Refuter r sees the posted proposals in its own seeded order; returns its verdict for each board slot (or None)."""
    order = list(range(len(posted)))
    random.Random(stable_seed("a18refvis", *seed_parts, r)).shuffle(order)
    shown = [posted[i] for i in order]
    rec = refute_call(model, task, render_refuter_prompt(task, shown), refuter_schema(task, len(shown)), effort,
                      stable_seed("a18ref", *seed_parts, r), len(shown), {**meta, "slot": r}, calls)
    by_slot: list = [None] * len(posted)
    for shown_i, slot in enumerate(order, start=1):
        if rec.get("verdicts") and str(shown_i) in rec["verdicts"]:
            by_slot[slot] = rec["verdicts"][str(shown_i)]
    return by_slot


def decider_job(model, task, posted: list[dict], checks_by_slot: list[list], s, j: int, seed_parts: tuple, effort: str,
                meta: dict, calls: list[dict]) -> dict:
    """Decider j sees the proposals in its own seeded order, each with every refuter's verdict attached."""
    order = list(range(len(posted)))
    random.Random(stable_seed("a18decvis", *seed_parts, j)).shuffle(order)
    shown = [posted[i] for i in order]; checks = [checks_by_slot[i] for i in order]
    return one_call(model, task, render_decider_prompt(task, shown, checks, _board_rules(s)), deliberator_schema(task, s), effort,
                    stable_seed("a18dec", *seed_parts, j), {**meta, "role": "decider", "slot": j}, calls)
