"""A23 shared pieces (registration: docs/exploratory_a23_advocate_evolution_2026-10-03.md).

  consensus_boards()  A17's planted ARC-AGI-1 boards (versions A and C, A19's builder, checked against A17's committed
                      rows) on which 3 or more of the 5 posted answers agree, split by whether the leading answer is right.
  plain_board()       the plain board: 5 deliberators, A17's structure and prompt, each with its own seeded view; the
                      board's answer is their plurality (as A17).
  advocate_board()    A22's board: 1 devil's advocate + 4 deciders (scripts/a22/advocate.run_board).
  evolve()            one population pair (selection and random-parent control in lockstep) under A11's rules with one
                      gene, the advocate (0 = plain board, 1 = advocate board); used by the live run and by the replay, so
                      both apply exactly the same selection, breeding and ranking."""
from __future__ import annotations

import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments.devils_advocate import leading_answer
from evo_blackboard.experiments.group_structure import _board_rules, deliberator_schema, render_deliberator_prompt, select_visible
from scripts.a12.curve_n import Sized
from scripts.a19.common import ROOT, planted_boards
from scripts.a22.advocate import run_board as a22_run_board
from scripts.group_structure_evolution import one_call, stable_seed

STRUCTURE = Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free")   # A17's versions A and C
RULES = _board_rules(STRUCTURE)
N_DELIB = 5
ARMS = ("selection", "random_parents")


def board_key(b: dict) -> tuple:
    return (b["version"], b["problem_id"], b["k"], b["board"])


def consensus_boards() -> tuple[list[dict], list[dict], dict]:
    """(right, wrong, tasks): ARC-AGI-1 planted boards where 3 or more posted answers agree."""
    boards, tasks = planted_boards(117001, ["A", "C"], 3, None, "docs/a17_data/rows.jsonl")
    right, wrong = [], []
    for b in boards:
        if b["source"] != "arc1":
            continue
        lead, slots = leading_answer(b["posted"])
        if len(slots) >= 3:
            (right if lead == tasks[b["problem_id"]].test_output else wrong).append(b)
    return right, wrong, tasks


def _tokens(recs: list[dict]) -> dict:
    return {"prompt": sum(r.get("prompt_tokens") or 0 for r in recs),
            "completion": sum(r.get("completion_tokens") or 0 for r in recs), "calls": len(recs)}


class GatedModel:
    """Live runs: at most `cap` model calls in flight across every board of the process."""
    def __init__(self, model, cap: int) -> None:
        self.model, self.gate = model, threading.BoundedSemaphore(cap)

    def complete(self, *args, **kwargs):
        with self.gate:
            return self.model.complete(*args, **kwargs)


def plain_board(model, task, posted: list[dict], seed_parts: tuple, meta: dict, effort: str, calls: list,
                parallel: bool = False) -> dict:
    """parallel: the 5 deliberator calls run at once; each call is the same as with parallel off."""
    shown = [{"slot": n, "grid": q["grid"], "rationale": q["rationale"], "confidence": q["confidence"]} for n, q in enumerate(posted)]

    def deliberate(j):
        visible = select_visible(shown, STRUCTURE, random.Random(stable_seed("a23vis", *seed_parts, j)))
        return one_call(model, task, render_deliberator_prompt(task, visible, STRUCTURE), deliberator_schema(task, STRUCTURE),
                        effort, stable_seed("a23del", *seed_parts, j), {**meta, "role": "deliberator", "slot": j}, calls)
    if parallel:
        with ThreadPoolExecutor(N_DELIB) as ex:
            recs = list(ex.map(deliberate, range(N_DELIB)))
    else:
        recs = [deliberate(j) for j in range(N_DELIB)]
    grids = [r["grid"] for r in recs]
    return {"board_correct": plurality_vote(grids)[0] == task.test_output, "failed": sum(r["call_failed"] for r in recs),
            "tokens": _tokens(recs)}


def advocate_board(model, task, posted: list[dict], seed_parts: tuple, meta: dict, effort: str, calls: list,
                   parallel: bool = False) -> dict:
    res = a22_run_board(model, task, posted, seed_parts, meta, effort, STRUCTURE, RULES, calls, parallel=parallel)
    da = res["DA"]
    return {"board_correct": da["board_correct"], "failed": sum(da["deciders_failed"]) + int(da["advocate_failed"]),
            "tokens": da["tokens"], "lead_count": res["lead_count"]}


def next_population(P: list[int], acc: dict, evals: dict, arm: str, rng: random.Random, survivors: int, flip: float) -> list[int]:
    """A11's constructor with one gene: the top `survivors` are kept (selection: by this generation's accuracy of
    their genotype, ties to the genotype with more evaluations, then index; control: elites and parents drawn at
    random); the rest are uniform crossovers of two parents (one gene: one parent's allele), flipped with
    probability `flip` (0.6 x 1/6: one gene of a six-gene genome)."""
    pop = len(P)
    if arm == "selection":
        order = sorted(range(pop), key=lambda i: (-acc[P[i]], -evals[P[i]], i))
        parents = [P[i] for i in order[:survivors]]
        elites = list(parents)
    else:
        parents = [rng.choice(P) for _ in range(survivors)]
        elites = [rng.choice(P) for _ in range(survivors)]
    kids = []
    while len(kids) < pop - survivors:
        c = rng.choice((rng.choice(parents), rng.choice(parents)))
        if rng.random() < flip:
            c = 1 - c
        kids.append(c)
    return elites + kids


def evolve(evaluate: Callable[[int, list, list[int]], dict], sample: Callable[[int], list], breed_rng: Callable[[int, str], random.Random],
           *, generations: int = 8, population: int = 12, survivors: int = 4, flip: float = 0.1, initial: float = 0.0,
           start_rng: Callable[[str], random.Random] | None = None) -> list[dict]:
    """evaluate(gen, boards, genotypes) -> {genotype: [0/1 per board]} (each genotype once per board, shared by its copies
    and both arms); sample(gen) -> the generation's boards; breed_rng(gen, arm) -> that step's RNG. Generation 0 has
    round(initial x population) advocates in both arms (A23: none; A24: half). start_rng(arm), if given (A27), shuffles
    generation 0's order in that arm, so that exact accuracy ties at generation 0 (broken by evaluations, then by index)
    do not all go to the advocates, who are otherwise listed first; None keeps A23's and A24's order. Returns one record
    per generation."""
    k = round(initial * population)
    arms = {a: [1] * k + [0] * (population - k) for a in ARMS}
    if start_rng is not None:
        for a in ARMS:
            start_rng(a).shuffle(arms[a])
    evals = {a: {0: 0, 1: 0} for a in ARMS}
    history = []
    for g in range(generations):
        boards = sample(g)
        need = sorted(set(arms["selection"]) | set(arms["random_parents"]))
        out = evaluate(g, boards, need)
        acc = {gt: sum(v) / len(v) for gt, v in out.items()}
        history.append({"gen": g, "share": {a: sum(P) / population for a, P in arms.items()},
                        "population": {a: list(P) for a, P in arms.items()}, "accuracy": acc,
                        "mean_accuracy": {a: sum(acc[x] for x in P) / population for a, P in arms.items()}})
        for a, P in arms.items():
            for gt in set(P):
                evals[a][gt] += len(boards) * P.count(gt)
        if g < generations - 1:
            for a in ARMS:
                arms[a] = next_population(arms[a], acc, evals[a], a, breed_rng(g, a), survivors, flip)
    return history


def adoption_D(history: list[dict]) -> float:
    """Mean over generations 1.. of the selection arm's advocate share minus the control's (A11's adoption measure)."""
    xs = [h["share"]["selection"] - h["share"]["random_parents"] for h in history[1:]]
    return sum(xs) / len(xs)


def load_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]
