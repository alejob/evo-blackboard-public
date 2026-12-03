"""A46: one judge in one conversation, continued until it has written the deep board's tokens."""
from __future__ import annotations
import json

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from scripts.a40 import sequential as seq
from scripts.a41.long_judge import long_prompt
from scripts.a46 import one_context as oc

RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]
TASK = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)
POSTED = [{"grid": WRONG, "rationale": "copy", "confidence": "high", "exact": False}] * 3 + \
         [{"grid": RIGHT, "rationale": "recolor", "confidence": "low", "exact": True}] * 2
PARTS = (seq.SEED, "luna", "natural", "t_00", 0)


class Scripted:
    """A conversation turn that answers from a script and records the messages it was sent."""
    sent: list = []

    def __init__(self, messages, answers, tokens=1000, fail_at=None):
        self.messages, self.answers, self.tokens, self.fail_at = messages, answers, tokens, fail_at
        self.text = None; self.reasoning_details = None; self.usage = {}

    def complete(self, task, prompt, seed, schema, effort):
        t = 1 + sum(m["role"] == "assistant" for m in self.messages)
        Scripted.sent.append((t, [dict(m) for m in self.messages], prompt, effort))
        if self.fail_at == t:
            raise RuntimeError("boom")
        self.text = json.dumps({"output": self.answers[(t - 1) % len(self.answers)], "rationale": f"r{t}", "confidence": "high"})
        self.reasoning_details = [{"type": "reasoning.text", "text": f"thought {t}", "signature": "s"}]
        self.usage = {"prompt_tokens": 100 * t, "completion_tokens": self.tokens}
        return self.text, 100 * t, self.tokens


def run(answers, target, tokens=1000, fail_at=None):
    Scripted.sent = []
    calls, turns = [], []
    conv = oc.converse(lambda msgs: Scripted(msgs, answers, tokens, fail_at), TASK, POSTED, PARTS, "xhigh", target, {"part": "natural", "board": 0},
                       calls, turns, oc.Gate("luna", None))
    return conv, calls, turns


def test_stops_once_the_conversation_has_written_the_target_and_carries_reasoning_back():
    conv, calls, _ = run([WRONG, RIGHT], target=2500)
    assert [t["turn"] for t in conv["turns"]] == [1, 2, 3] and conv["stopped"] == "target"
    first, second, third = (m for _, m, _, _ in Scripted.sent)
    assert first == [{"role": "user", "content": long_prompt(TASK, POSTED, PARTS)}]
    assert second[1]["role"] == "assistant" and second[1]["reasoning_details"][0]["text"] == "thought 1"
    assert second[2] == {"role": "user", "content": oc.CONTINUE} and len(third) == 5
    assert all(e == "xhigh" for *_, e in Scripted.sent) and len({c["seed"] for c in calls}) == 3


def test_row_takes_the_last_answer_and_counts_changes():
    conv, _, _ = run([WRONG, RIGHT], target=2500)
    a43 = {"k_posted": 2, "deep_board_correct": True, "long_correct": False, "board_correct": False, "deep_tokens": {"prompt": 1, "completion": 2500}}
    u = {"part": "natural", "problem_id": "t_00", "source": "arc1", "board": 0}
    row = oc.board_row("luna", "xhigh", u, TASK, conv, a43, None, 2500)
    assert row["turns_correct"] == [False, True, False] and row["final_correct"] is False and row["turn1_correct"] is False
    assert row["changes"] == 2 and row["wrong_to_right"] == 1 and row["right_to_wrong"] == 1 and row["reached_target"]
    assert row["plurality_correct"] is False and row["reasoning_carried"] is True


def test_cap_of_eight_turns_and_a_failed_turn_ends_the_conversation_keeping_earlier_answers():
    conv, _, _ = run([RIGHT], target=10**9, tokens=10)
    assert len(conv["turns"]) == oc.MAX_TURNS and conv["stopped"] == "max_turns"
    conv, calls, _ = run([RIGHT], target=10**9, fail_at=3)
    assert [t["turn"] for t in conv["turns"]] == [1, 2] and conv["stopped"] == "failed"
    assert sum(c["call_failed"] for c in calls) == 2   # the turn and its one retry


def test_gate_closes_above_the_ceiling():
    g = oc.Gate("luna", 0.001)
    g.add({"prompt_tokens": 10_000, "completion_tokens": 10_000})   # 0.0005 + 0.0025
    assert g.closed()
