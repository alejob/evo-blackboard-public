"""The post hoc stopping rules (scripts/a50/posthoc_anytime.py): the vote recount, stop at three agreeing, the first K
back, the one-context arm's answer at a moment, and the committed data reproducing every logged board."""

from __future__ import annotations

import pytest

from scripts.a50 import posthoc_anytime as pa


def test_plurality_ties_to_the_lowest_slot_and_none_abstains():
    assert pa.plurality([(3, "a"), (1, "b"), (0, None), (4, "b"), (2, "a")]) == "b"
    assert pa.plurality([(0, None), (1, None)]) is None


def test_three_agreeing_stops_early_with_the_full_answer():
    voters = [(0, 50.0, "RIGHT"), (1, 10.0, "x"), (2, 20.0, "RIGHT"), (3, 30.0, "RIGHT"), (4, 90.0, "x")]
    rules = pa.board_rules(voters, "RIGHT")
    assert rules["full"] == (90.0, True)
    assert rules["q3"] == (50.0, True)
    assert rules["first1"] == (10.0, False)
    assert rules["first2"] == (20.0, False)          # one each: the tie goes to slot 1's wrong answer
    assert rules["first3"] == (30.0, True)
    assert rules["first5"] == rules["full"]


def test_no_three_agree_waits_for_all_five():
    voters = [(0, 5.0, "a"), (1, 6.0, "b"), (2, 7.0, "a"), (3, 8.0, "b"), (4, 40.0, None)]
    rules = pa.board_rules(voters, "b")
    assert rules["q3"] == rules["full"] == (40.0, False)   # 2-2 tie goes to slot 0's "a"


def test_one_context_answer_is_the_latest_round_ended_by_then():
    rounds = [(10.0, False), (20.0, True), (30.0, False)]
    assert pa.conv_at(rounds, 5.0) is False
    assert pa.conv_at(rounds, 20.0) is True
    assert pa.conv_at(rounds, 29.9) is True
    assert pa.conv_at(rounds, 100.0) is False


@pytest.mark.parametrize("ms", ["luna", "haiku"])
def test_committed_data_reproduces_every_logged_board(ms):
    if not (pa.DATA / "a47_data" / f"{ms}_judge_grids.jsonl").exists():
        pytest.skip("A47 judge grids not exported")
    # the loaders assert the full rule's answer and time, and the one-context arm's answer at the finish, board by board
    assert len(pa.load_a47(ms)) == {"luna": 128, "haiku": 78}[ms]
    assert len(pa.load_timed("a50", ms)) == 240
    assert len(pa.load_timed("a49", ms)) > 0
