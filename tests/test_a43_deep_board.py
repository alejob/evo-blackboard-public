"""A43: the deep board's judges 2 to 5 read plain_board's prompts for their positions, at the deep setting."""
from __future__ import annotations
import json, pathlib, threading

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from scripts.a23.common import plain_board
from scripts.a40 import sequential as seq
from scripts.a43 import deep_board as db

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


def test_deep_judges_read_plain_boards_prompts_for_positions_two_to_five_at_the_deep_setting():
    board, deep = Recorder(), Recorder()
    plain_board(board, TASK, POSTED, PARTS, {}, "medium", [])
    for j in range(1, 5):
        db.deep_judge(deep, TASK, POSTED, PARTS, j, "xhigh", {}, [])
    assert [p for p, _, _ in deep.seen] == [p for p, _, _ in board.seen[1:]]
    assert all(e == "xhigh" for _, _, e in deep.seen) and all(s1 != s2 for (_, s1, _), (_, s2, _) in zip(deep.seen, board.seen[1:]))

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "runs/a41/luna_xhigh/calls.jsonl").exists(), reason="needs A41's call log, which is not in the repository")
def test_judge_one_is_a41s_long_judge_at_the_matched_setting():
    assert db.SETTING == {"luna": "xhigh", "haiku": "high"}
    long = db.a41_long("luna")
    assert len(long) == 832 and all(c["setting"] == "xhigh" for c in long.values())


def test_flex_retry_resends_only_on_temporarily_unavailable_and_then_gives_up():
    class Flaky:
        def __init__(self, fails, msg):
            self.n, self.fails, self.msg = 0, fails, msg

        def complete(self, *a, **k):
            self.n += 1
            if self.n <= self.fails:
                raise RuntimeError(self.msg)
            return "ok", 1, 1
    waits = []
    m = db.FlexRetry(Flaky(2, "Flex processing is temporarily unavailable"), tries=6, wait=1, sleep=waits.append)
    assert m.complete() == ("ok", 1, 1) and waits == [1, 2]
    other = db.FlexRetry(Flaky(1, "bad request"), sleep=waits.append)
    try:
        other.complete(); raise AssertionError("should raise")
    except RuntimeError:
        pass
    down = db.FlexRetry(Flaky(9, "temporarily unavailable"), tries=3, wait=1, sleep=lambda s: None)
    try:
        down.complete(); raise AssertionError("should raise")
    except RuntimeError:
        assert down.model.n == 3
