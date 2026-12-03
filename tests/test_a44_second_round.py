"""A44: the second round reads the first round's answers through plain_board's prompt; the extra judges are A43's."""
from __future__ import annotations
import json, pathlib, threading

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from scripts.a23.common import plain_board
from scripts.a40 import sequential as seq
from scripts.a43 import deep_board as db
from scripts.a44 import second_round as sr

RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]
TASK = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)
POSTED = [{"grid": WRONG, "rationale": "copy", "confidence": "high", "exact": False}] * 3 + \
         [{"grid": RIGHT, "rationale": "recolor", "confidence": "low", "exact": True}] * 2
PARTS = (seq.SEED, "luna", "natural", "t_00", 0)


class Recorder:
    def __init__(self):
        self.seen = []; self.lock = threading.Lock()

    def complete(self, task, prompt, seed, schema, effort):
        with self.lock:
            self.seen.append((prompt, seed, effort))
        return json.dumps({"output": RIGHT, "rationale": "r", "confidence": "high"}), 10, 5


def rec(grid, failed=False):
    return {"grid": grid, "rationale": "why", "confidence": "medium", "call_failed": failed}


def test_second_round_reads_the_first_rounds_answers_as_plain_boards_posted_answers():
    first = [rec(WRONG), rec(RIGHT), rec(WRONG), rec([[3]]), rec(WRONG)]
    posted2 = sr.reports(first)
    assert posted2 == [{"grid": r["grid"], "rationale": "why", "confidence": "medium"} for r in first] and sr.split(posted2)
    board, second = Recorder(), Recorder()
    plain_board(board, TASK, posted2, (*PARTS, "a44second"), {}, "medium", [])
    for j in range(5):
        sr.second_judge(second, TASK, posted2, PARTS, j, "xhigh", {}, [])
    assert [p for p, _, _ in second.seen] == [p for p, _, _ in board.seen]
    assert all(e == "xhigh" for _, _, e in second.seen) and len({s for _, s, _ in second.seen} & {s for _, s, _ in board.seen}) == 0


def test_extra_judges_see_a43s_views_with_seeds_of_their_own():
    board, deep, extra = Recorder(), Recorder(), Recorder()
    plain_board(board, TASK, POSTED, PARTS, {}, "medium", [])
    for j in range(1, 5):
        db.deep_judge(deep, TASK, POSTED, PARTS, j, "xhigh", {}, [])
    for j in range(5):
        sr.extra_judge(extra, TASK, POSTED, PARTS, j, "xhigh", {}, [])
    assert [p for p, _, _ in extra.seen] == [p for p, _, _ in board.seen] and [p for p, _, _ in extra.seen][1:] == [p for p, _, _ in deep.seen]
    assert not ({s for _, s, _ in extra.seen} & ({s for _, s, _ in deep.seen} | {s for _, s, _ in board.seen}))


def test_only_boards_with_five_readable_answers_enter_and_unanimous_boards_are_not_split():
    assert sr.reports([rec(WRONG)] * 4 + [rec(None)]) is None and sr.reports([rec(WRONG)] * 4 + [rec(WRONG, failed=True)]) is None
    assert not sr.split(sr.reports([rec(WRONG)] * 5))


ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not all((ROOT / f).exists() for f in ("runs/a41/luna_xhigh/calls.jsonl", "runs/a43/luna/calls.jsonl")),
                    reason="needs A41's and A43's call logs, which are not in the repository")
def test_the_first_round_is_a43s_five_judges_on_every_board():
    first = sr.first_round("luna")
    assert len(first) == 832 and all(len(v) == 5 and all(c is not None for c in v) for v in first.values())


def test_the_resend_after_the_sleep_keeps_each_prompt_and_draws_a_seed_of_its_own():
    from scripts.a44 import resend_sleep as rs
    posted2 = sr.reports([rec(WRONG), rec(RIGHT), rec(WRONG), rec([[3]]), rec(WRONG)])
    for fn, posted in ((sr.second_judge, posted2), (sr.extra_judge, POSTED)):
        run, again = Recorder(), Recorder()
        fn(run, TASK, posted, PARTS, 2, "xhigh", {}, [])
        fn(again, TASK, posted, PARTS, 2, "xhigh", {}, [], seed_offset=rs.RESEND_SEED)
        assert again.seen[0][0] == run.seen[0][0] and again.seen[0][1] == run.seen[0][1] + rs.RESEND_SEED
    timed_out = [{"part": p, "problem_id": q, "board": b, "role": r, "slot": j, "call_failed": True, "error": "APIClientError: API completion endpoint timed out"}
                 for p, q, b, r, j in rs.LOST]
    rs.check_lost(timed_out)
    try:
        rs.check_lost([{**timed_out[0], "error": "empty message content"}] + timed_out[1:]); raise AssertionError("should refuse")
    except SystemExit:
        pass


def test_transient_retry_resends_on_dropped_connections_and_flex_outages_only():
    class Flaky:
        def __init__(self, msgs):
            self.n, self.msgs = 0, msgs

        def complete(self, *a, **k):
            self.n += 1
            if self.n <= len(self.msgs):
                raise RuntimeError(self.msgs[self.n - 1])
            return "ok", 1, 1
    waits = []
    m = sr.TransientRetry(Flaky(["API completion endpoint unavailable at x: [SSL] record layer failure", "Flex processing is temporarily unavailable"]),
                          tries=6, wait=1, sleep=waits.append)
    assert m.complete() == ("ok", 1, 1) and waits == [1, 2]
    try:
        sr.TransientRetry(Flaky(["bad request"]), sleep=waits.append).complete(); raise AssertionError("should raise")
    except RuntimeError as e:
        assert str(e) == "bad request"
