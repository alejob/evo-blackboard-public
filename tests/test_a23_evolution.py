"""A23: the one-gene evolution rules (shared by the live run and the replay), the adoption measure and the board pools."""
from __future__ import annotations

import random

import pytest

from evo_blackboard.benchmarks.arc_agi import DEFAULT_DATA_ROOT
from scripts.a17.planted_board import ROOT, SOURCES
from scripts.a23.common import adoption_D, consensus_boards, evolve, next_population

# The board pools need two local inputs that are never versioned: the ARC-AGI-1 dataset and Luna's A10, A12 and A14
# call logs under runs/ (A17's proposal loader). Without them (as in CI) these tests skip.
needs_local_inputs = pytest.mark.skipif(
    not ((DEFAULT_DATA_ROOT / "evaluation").is_dir() and all((ROOT / s / "calls.jsonl").is_file() for s in SOURCES)),
    reason="needs the local ARC-AGI-1 dataset and the A10/A12/A14 call logs under runs/")


def test_selection_keeps_the_better_genotype_and_breaks_ties_to_the_incumbent():
    P = [0] * 8 + [1] * 4
    kids = next_population(P, {0: 0.5, 1: 0.6}, {0: 100, 1: 10}, "selection", random.Random(1), 4, 0.0)
    assert kids[:4] == [1, 1, 1, 1] and set(kids[4:]) == {1} and len(kids) == 12
    tie = next_population(P, {0: 0.5, 1: 0.5}, {0: 100, 1: 10}, "selection", random.Random(1), 4, 0.0)
    assert tie[:4] == [0, 0, 0, 0] and set(tie[4:]) == {0}


def test_control_ignores_accuracy_and_flip_mutates():
    P = [0] * 6 + [1] * 6
    seen = {tuple(next_population(P, {0: 0.0, 1: 1.0}, {0: 1, 1: 1}, "random_parents", random.Random(s), 4, 0.0)[:4]) for s in range(30)}
    assert any(0 in e for e in seen)   # random elites, not the best
    flipped = next_population([0] * 12, {0: 0.5}, {0: 1}, "selection", random.Random(3), 4, 1.0)
    assert flipped[:4] == [0, 0, 0, 0] and set(flipped[4:]) == {1}


def test_evolve_spreads_a_better_advocate_under_selection_and_records_every_generation():
    rng = random.Random(7)
    hist = evolve(lambda g, boards, gts: {gt: [gt] * len(boards) for gt in gts}, lambda g: list(range(36)),
                  lambda g, arm: rng, generations=8, flip=0.1)
    assert len(hist) == 8 and hist[0]["share"] == {"selection": 0.0, "random_parents": 0.0}
    assert hist[-1]["share"]["selection"] >= 0.5 and adoption_D(hist) > 0
    frozen = evolve(lambda g, boards, gts: {gt: [1] * len(boards) for gt in gts}, lambda g: list(range(36)),
                    lambda g, arm: random.Random(g), generations=4, flip=0.0)
    assert all(h["share"]["selection"] == 0.0 and h["share"]["random_parents"] == 0.0 for h in frozen)


@needs_local_inputs
def test_consensus_board_pools_match_a22():
    right, wrong, tasks = consensus_boards()
    assert (len(right), len(wrong)) == (666, 394)
    assert all(b["source"] == "arc1" for b in right + wrong)


@needs_local_inputs
def test_parallel_calls_inside_a_board_give_the_same_outcome_as_sequential():
    from scripts.a23.common import advocate_board, plain_board
    from scripts.group_structure_evolution import FakeModel
    right, wrong, tasks = consensus_boards()
    for b in (right[0], wrong[0], wrong[5]):
        t = tasks[b["problem_id"]]
        for fn in (plain_board, advocate_board):
            seq, par = [], []
            r1 = fn(FakeModel(), t, b["posted"], (9, "t", b["problem_id"]), {"part": "t"}, "medium", seq, parallel=False)
            r2 = fn(FakeModel(), t, b["posted"], (9, "t", b["problem_id"]), {"part": "t"}, "medium", par, parallel=True)
            assert r1["board_correct"] == r2["board_correct"] and r1["tokens"] == r2["tokens"]
            key = lambda c: (c["role"], c["slot"], c["seed"], c.get("attempt"))  # noqa: E731
            assert sorted(map(key, seq)) == sorted(map(key, par))


def test_initial_share_sets_generation_zero_and_default_is_none():
    rng = random.Random(1)
    flat = lambda g, boards, gts: {gt: [0] * len(boards) for gt in gts}  # noqa: E731
    half = evolve(flat, lambda g: list(range(6)), lambda g, arm: rng, generations=2, initial=0.5)
    assert half[0]["share"] == {"selection": 0.5, "random_parents": 0.5}
    assert half[0]["population"]["selection"].count(1) == 6
    none = evolve(flat, lambda g: list(range(6)), lambda g, arm: rng, generations=2)
    assert none[0]["share"] == {"selection": 0.0, "random_parents": 0.0}


def test_start_rng_shuffles_generation_zero_without_changing_its_share_and_default_is_unchanged():
    flat = lambda g, boards, gts: {gt: [1] * len(boards) for gt in gts}  # noqa: E731
    base = evolve(flat, lambda g: list(range(6)), lambda g, arm: random.Random(g), generations=1, initial=0.5)
    assert base[0]["population"]["selection"] == [1] * 6 + [0] * 6
    shuffled = evolve(flat, lambda g: list(range(6)), lambda g, arm: random.Random(g), generations=1, initial=0.5,
                      start_rng=lambda arm: random.Random(1 if arm == "selection" else 2))
    for arm in ("selection", "random_parents"):
        P = shuffled[0]["population"][arm]
        assert sorted(P) == [0] * 6 + [1] * 6 and P != [1] * 6 + [0] * 6
