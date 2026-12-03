"""A52 shared pieces: A28's two-gene evolution (scripts/a28/common.py) with a third arm in lockstep.

Arms, all on the same boards each generation:
  selection               A28's rule unchanged: rank by this generation's accuracy of the phenotype, ties to the genotype
                          with more evaluations (usually the incumbent), then index. The registered primary.
  selection_random_ties   the same, but ties broken at random. The registered sensitivity analysis: it answers whether a
                          result depends on A28's incumbent-favoring tie rule.
  random_parents          A28's control: elites and parents drawn at random.
Each phenotype runs once per board per generation and is shared by its copies and by every arm, so the third arm adds
calls only in generations where it holds a phenotype that neither other arm holds.

With arms=("selection", "random_parents"), evolve3 is A28's evolve2 call for call (tests/test_a52_middle.py checks it)."""
from __future__ import annotations

import random
from typing import Callable

from scripts.a28.common import PHENOTYPES, phenotype, shares

ARMS3 = ("selection", "selection_random_ties", "random_parents")
TIE = {"selection": "incumbent", "selection_random_ties": "random"}


def next_population(P: list[tuple], acc: dict, evals: dict, arm: str, rng: random.Random, survivors: int, flip: float) -> list[tuple]:
    pop = len(P)
    if arm in TIE:
        if TIE[arm] == "incumbent":
            order = sorted(range(pop), key=lambda i: (-acc[phenotype(P[i])], -evals[P[i]], i))
        else:
            idx = list(range(pop)); rng.shuffle(idx)
            order = sorted(idx, key=lambda i: -acc[phenotype(P[i])])   # stable sort: ties keep the shuffled order
        parents = [P[i] for i in order[:survivors]]
        elites = list(parents)
    elif arm == "random_parents":
        parents = [rng.choice(P) for _ in range(survivors)]
        elites = [rng.choice(P) for _ in range(survivors)]
    else:
        raise ValueError(f"unknown arm {arm}")
    kids = []
    while len(kids) < pop - survivors:
        p1, p2 = rng.choice(parents), rng.choice(parents)
        c = tuple(rng.choice((p1[j], p2[j])) for j in range(2))
        c = tuple(1 - x if rng.random() < flip else x for x in c)
        kids.append(c)
    return elites + kids


def evolve3(evaluate: Callable[[int, list, list[str]], dict], sample: Callable[[int], list], breed_rng: Callable[[int, str], random.Random],
            *, generations: int = 12, population: int = 12, survivors: int = 4, flip: float = 0.1,
            start: list[tuple[int, int]] | None = None, arms: tuple = ARMS3) -> list[dict]:
    """As scripts/a28/common.evolve2, over the given arms."""
    if start is not None and len(start) != population:
        raise ValueError("start must list one genotype per group")
    P = {a: list(start) if start is not None else [(0, 0)] * population for a in arms}
    evals = {a: {} for a in arms}
    history = []
    for g in range(generations):
        boards = sample(g)
        need = sorted({phenotype(x) for a in arms for x in P[a]}, key=PHENOTYPES.index)
        out = evaluate(g, boards, need)
        acc = {ph: sum(v) / len(v) for ph, v in out.items()}
        history.append({"gen": g, "share": {a: shares(Q) for a, Q in P.items()},
                        "population": {a: [list(x) for x in Q] for a, Q in P.items()}, "accuracy": acc,
                        "mean_accuracy": {a: sum(acc[phenotype(x)] for x in Q) / population for a, Q in P.items()}})
        for a, Q in P.items():
            for gt in set(Q):
                evals[a][gt] = evals[a].get(gt, 0) + len(boards) * Q.count(gt)
        if g < generations - 1:
            for a in arms:
                P[a] = next_population(P[a], acc, evals[a], a, breed_rng(g, a), survivors, flip)
    return history


def S_board_arm(h: list[dict], arm: str) -> float:
    """Mean over generations 1.. of the arm's board share (B or A)."""
    xs = [x["share"][arm]["board"] for x in h[1:]]
    return sum(xs) / len(xs)


def S_adv_arm(h: list[dict], arm: str) -> float | None:
    """Mean over generations 1.. (those where the arm holds any board group) of the advocate's share among its board
    groups; None if the arm never held a board."""
    xs = [x["share"][arm]["advocate_given_board"] for x in h[1:] if x["share"][arm]["advocate_given_board"] is not None]
    return sum(xs) / len(xs) if xs else None
