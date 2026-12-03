"""A28: the two-gene evolution of the three roles (phenotypes, breeding, and the statistics)."""
from __future__ import annotations

import random

from scripts.a28.common import S_advocate_given_board, S_board, evolve2, next_population, phenotype, shares


def test_the_advocate_is_silent_without_a_board():
    assert [phenotype(g) for g in ((0, 0), (0, 1), (1, 0), (1, 1))] == ["V", "V", "B", "A"]
    s = shares([(0, 1)] * 6 + [(1, 0)] * 3 + [(1, 1)] * 3)
    assert s["V"] == 0.5 and s["board"] == 0.5 and s["advocate_given_board"] == 0.5 and s["advocate_allele"] == 0.75


def test_selection_keeps_the_better_phenotype_and_flip_brings_in_both_genes():
    P = [(0, 0)] * 10 + [(1, 1)] * 2
    kids = next_population(P, {"V": 0.2, "A": 0.6}, {(0, 0): 360, (1, 1): 72}, "selection", random.Random(1), 4, 0.0)
    assert kids[:4] == [(1, 1), (1, 1), (0, 0), (0, 0)]
    mutants = next_population([(0, 0)] * 12, {"V": 0.5}, {(0, 0): 1}, "selection", random.Random(3), 4, 1.0)
    assert mutants[4:] == [(1, 1)] * 8


def test_groups_start_as_voters_and_a_better_board_then_advocate_spread_under_selection():
    rng = random.Random(5)
    score = {"V": 0, "B": 1, "A": 1}

    def evaluate(g, boards, need):   # the board pays; on 'trap' boards the advocate pays more
        return {ph: [(score[ph] + (ph == "A" and b % 2 == 0)) >= 1 and (ph != "B" or b % 2 == 1) for b in boards] for ph in need}
    h = evolve2(lambda g, boards, need: {ph: [int(x) for x in v] for ph, v in evaluate(g, boards, need).items()},
                lambda g: list(range(36)), lambda g, arm: rng, generations=12)
    assert h[0]["share"]["selection"]["V"] == 1.0 and len(h) == 12
    assert h[-1]["share"]["selection"]["A"] >= 0.5 and S_board(h) > 0.5
    assert S_advocate_given_board(h) is not None


def test_a_mixed_start_runs_every_institution_and_the_default_start_is_all_voters():
    needs = []

    def evaluate(g, boards, need):
        needs.append(need)
        return {ph: [1] * len(boards) for ph in need}
    mixed = [(0, 0)] * 4 + [(1, 0)] * 4 + [(1, 1)] * 4
    h = evolve2(evaluate, lambda g: list(range(6)), lambda g, arm: random.Random(7), generations=2, start=mixed)
    assert needs[0] == ["V", "B", "A"] and h[0]["share"]["selection"]["board"] == 2 / 3
    assert h[0]["share"]["selection"]["advocate_given_board"] == 0.5
    needs.clear()
    h = evolve2(evaluate, lambda g: list(range(6)), lambda g, arm: random.Random(7), generations=2)
    assert needs[0] == ["V"] and h[0]["share"]["random_parents"]["V"] == 1.0
    try:
        evolve2(evaluate, lambda g: [0], lambda g, arm: random.Random(7), generations=1, start=[(0, 0)])
        raise AssertionError("a start of the wrong size must be refused")
    except ValueError:
        pass
