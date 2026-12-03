"""A52: the three-arm evolution is A28's for its two arms, and the random-ties arm breaks ties at random."""
from __future__ import annotations

import random

from scripts.a28.common import evolve2
from scripts.a52.common import ARMS3, S_adv_arm, S_board_arm, evolve3, next_population


def _evaluate(g, boards, need):
    return {ph: [int((b + g + len(ph)) % 3 != 0) if ph != "V" else int(b % 2 == 0) for b in boards] for ph in need}


def test_two_arms_reproduce_a28_exactly():
    def rngs(tag):
        return lambda g, arm: random.Random(hash((tag, g, arm)) & 0xFFFFFFFF)
    h2 = evolve2(_evaluate, lambda g: list(range(36)), rngs("x"), generations=12)
    h3 = evolve3(_evaluate, lambda g: list(range(36)), rngs("x"), generations=12, arms=("selection", "random_parents"))
    assert [x["population"] for x in h2] == [x["population"] for x in h3]
    assert [x["share"] for x in h2] == [x["share"] for x in h3]


def test_the_third_arm_does_not_change_the_other_two():
    def rngs(g, arm):
        return random.Random(hash(("y", g, arm)) & 0xFFFFFFFF)
    h2 = evolve3(_evaluate, lambda g: list(range(36)), rngs, generations=12, arms=("selection", "random_parents"))
    h3 = evolve3(_evaluate, lambda g: list(range(36)), rngs, generations=12)
    for a in ("selection", "random_parents"):
        assert [x["population"][a] for x in h2] == [x["population"][a] for x in h3]
    assert set(h3[0]["share"]) == set(ARMS3)


def test_random_ties_do_not_favor_the_incumbent():
    P = [(0, 0)] * 8 + [(1, 0)] * 4
    acc = {"V": 0.5, "B": 0.5}
    evals = {(0, 0): 1000, (1, 0): 10}
    inc = next_population(P, acc, evals, "selection", random.Random(1), 4, 0.0)
    assert inc[:4] == [(0, 0)] * 4   # A28's rule: ties to the more-evaluated incumbent
    seen = set()
    for s in range(200):
        seen.add(tuple(next_population(P, acc, evals, "selection_random_ties", random.Random(s), 4, 0.0)[:4]).count((1, 0)))
    assert max(seen) >= 2 and 0 in seen
    better = next_population(P, {"V": 0.4, "B": 0.6}, evals, "selection_random_ties", random.Random(2), 4, 0.0)
    assert better[:4] == [(1, 0)] * 4   # a real difference still decides


def test_statistics_per_arm():
    h = evolve3(lambda g, b, need: {ph: [1] * len(b) for ph in need}, lambda g: list(range(6)),
                lambda g, arm: random.Random(3), generations=3, start=[(1, 1)] * 6 + [(1, 0)] * 6)
    for arm in ARMS3:
        assert 0 <= S_board_arm(h, arm) <= 1
        assert S_adv_arm(h, arm) is None or 0 <= S_adv_arm(h, arm) <= 1
