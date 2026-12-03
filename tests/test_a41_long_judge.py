"""A41: one judge thinking longer against the board. The long judge's prompt is judge 1's, the requests carry each
setting's thinking allowance, and the analysis picks the setting matched to the board's thinking."""
from __future__ import annotations
import json, threading

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from scripts.a23.common import plain_board
from scripts.a40 import sequential as seq
from scripts.a41 import long_judge as lj
from scripts.a41.analyze_a41 import analyze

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


def test_the_long_judge_reads_judge_ones_prompt_byte_for_byte_with_its_own_seed_and_effort():
    board, long = Recorder(), Recorder()
    plain_board(board, TASK, POSTED, PARTS, {}, "medium", [])
    rec = lj.long_judge(long, TASK, POSTED, PARTS, "xhigh", "xhigh", {}, [])
    assert long.seen[0][0] == board.seen[0][0] == lj.long_prompt(TASK, POSTED, PARTS)
    assert long.seen[0][1] != board.seen[0][1] and long.seen[0][2] == "xhigh"
    assert rec["grid"] == RIGHT and rec["role"] == "long_judge" and rec["setting"] == "xhigh"


def test_requests_carry_the_settings_thinking_allowance(monkeypatch):
    from scripts.group_structure_evolution import LiveModel
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    sent = []

    def fake_post(self, payload):
        sent.append(payload)
        return {"choices": [{"message": {"content": json.dumps({"output": RIGHT, "rationale": "r", "confidence": "high"})},
                             "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 5}}, 1
    from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
    monkeypatch.setattr(OpenAICompatibleAPIClient, "_post_payload", fake_post)
    for setting, reasoning in (("matched", {"max_tokens": lj.MATCHED_HAIKU}), ("high", {"effort": "high"})):
        m = LiveModel("anthropic/claude-haiku-5.5", lj.MAX_TOKENS, None, 1.0, 1.0, extra_body=lj.haiku_extra_body(setting))
        lj.long_judge(m, TASK, POSTED, PARTS, setting, lj.SETTINGS["haiku"][setting]["effort"], {}, [])
        p = sent[-1]
        assert p["reasoning"] == reasoning and p["max_tokens"] == 65_536 and "seed" not in p and "top_p" not in p


def _row(setting, b, long_ok, comp):
    return {"model_set": "luna", "setting": setting, "part": "natural", "problem_id": f"t{b % 6}", "source": "arc1", "board": b,
            "k_posted": 1, "long_correct": long_ok, "long_failed": False, "long_tokens": {"prompt": 100, "completion": comp},
            "board_correct": True, "judge1_correct": False, "chain_last_correct": True, "chain_vote_correct": True,
            "board_failed": 0, "board_tokens": {"prompt": 500, "completion": 20_000}, "judge1_tokens": {"prompt": 100, "completion": 4_000}}


def test_the_analysis_takes_the_setting_closest_to_the_boards_thinking_as_primary():
    rows = [_row("high", b, b % 2 == 0, 9_000) for b in range(36)] + [_row("xhigh", b, b % 3 != 0, 18_000) for b in range(36)]
    res = analyze(rows, draws=300)["luna"]["natural"]
    assert res["matched_setting"] == "xhigh"
    assert abs(res["primary_board_minus_long_matched"]["mean"] - 12 / 36) < 1e-3
    assert abs(res["settings"]["high"]["board_minus_long"]["mean"] - 0.5) < 1e-9
    assert res["output_tokens_per_board"]["board_five_judges"] == 20_000
