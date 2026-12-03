"""A28 shared pieces: the two-gene evolution of the three roles (used by the live run and by the replay, so both apply
exactly the same selection, breeding and ranking).

Genome: (board, advocate), each 0 or 1. Phenotype: V (voting: every agent answers alone, plurality of 10) if board = 0,
whatever the advocate gene; B (the plain board: 5 proposers, 5 deliberators) if board = 1 and advocate = 0; A (A22's
advocate board, triggered: 5 proposers, then 1 advocate and 4 deciders where 3 or more of the 5 posted answers agree,
the plain board elsewhere) if both are 1. The advocate gene is silent in a voting group: the adversary needs a board to
attack.

A11's rules with two genes: population 12; the top 4 are kept (selection: by this generation's accuracy of their
phenotype, ties to the genotype with more evaluations, then index; control: elites and parents drawn at random); the
other 8 are offspring of two parents by uniform crossover (each gene from either parent), each gene flipped with
probability 0.1 (A11's per-gene rate). Every group starts as a pure voter, genotype (0, 0)."""
from __future__ import annotations

import random
from typing import Callable

ARMS = ("selection", "random_parents")
PHENOTYPES = ("V", "B", "A")


def phenotype(gt: tuple[int, int]) -> str:
    return "V" if gt[0] == 0 else ("B" if gt[1] == 0 else "A")


def next_population(P: list[tuple], acc: dict, evals: dict, arm: str, rng: random.Random, survivors: int, flip: float) -> list[tuple]:
    pop = len(P)
    if arm == "selection":
        order = sorted(range(pop), key=lambda i: (-acc[phenotype(P[i])], -evals[P[i]], i))
        parents = [P[i] for i in order[:survivors]]
        elites = list(parents)
    else:
        parents = [rng.choice(P) for _ in range(survivors)]
        elites = [rng.choice(P) for _ in range(survivors)]
    kids = []
    while len(kids) < pop - survivors:
        p1, p2 = rng.choice(parents), rng.choice(parents)
        c = tuple(rng.choice((p1[j], p2[j])) for j in range(2))
        c = tuple(1 - x if rng.random() < flip else x for x in c)
        kids.append(c)
    return elites + kids


def shares(P: list[tuple]) -> dict:
    n = len(P)
    ph = [phenotype(g) for g in P]
    board = sum(x != "V" for x in ph)
    return {"V": ph.count("V") / n, "B": ph.count("B") / n, "A": ph.count("A") / n, "board": board / n,
            "advocate_given_board": (ph.count("A") / board) if board else None,
            "advocate_allele": sum(g[1] for g in P) / n}


def evolve2(evaluate: Callable[[int, list, list[str]], dict], sample: Callable[[int], list], breed_rng: Callable[[int, str], random.Random],
            *, generations: int = 12, population: int = 12, survivors: int = 4, flip: float = 0.1,
            start: list[tuple[int, int]] | None = None) -> list[dict]:
    """evaluate(gen, boards, phenotypes) -> {phenotype: [0/1 per board]} (each phenotype once per board, shared by its
    copies and both arms; voting needs no calls); sample(gen) -> the generation's boards; breed_rng(gen, arm) -> that
    step's RNG. start: generation 0's genotypes in both arms (default, and the registered design: every group a pure
    voter; the live smoke test passes a mix so that every institution runs). Returns one record per generation."""
    if start is not None and len(start) != population:
        raise ValueError("start must list one genotype per group")
    arms = {a: list(start) if start is not None else [(0, 0)] * population for a in ARMS}
    evals = {a: {} for a in ARMS}
    history = []
    for g in range(generations):
        boards = sample(g)
        need = sorted({phenotype(x) for a in ARMS for x in arms[a]}, key=PHENOTYPES.index)
        out = evaluate(g, boards, need)
        acc = {ph: sum(v) / len(v) for ph, v in out.items()}
        history.append({"gen": g, "share": {a: shares(P) for a, P in arms.items()},
                        "population": {a: [list(x) for x in P] for a, P in arms.items()}, "accuracy": acc,
                        "mean_accuracy": {a: sum(acc[phenotype(x)] for x in P) / population for a, P in arms.items()}})
        for a, P in arms.items():
            for gt in set(P):
                evals[a][gt] = evals[a].get(gt, 0) + len(boards) * P.count(gt)
        if g < generations - 1:
            for a in ARMS:
                arms[a] = next_population(arms[a], acc, evals[a], a, breed_rng(g, a), survivors, flip)
    return history


def S_board(h: list[dict]) -> float:
    """Mean over generations 1.. of the selection arm's board share (B or A)."""
    xs = [x["share"]["selection"]["board"] for x in h[1:]]
    return sum(xs) / len(xs)


def S_advocate_given_board(h: list[dict]) -> float | None:
    """Mean over generations 1.. (those with any board group in the selection arm) of the advocate's share among board
    groups; None if the selection arm never held a board."""
    xs = [x["share"]["selection"]["advocate_given_board"] for x in h[1:] if x["share"]["selection"]["advocate_given_board"] is not None]
    return sum(xs) / len(xs) if xs else None
