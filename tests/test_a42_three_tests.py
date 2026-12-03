"""A42: the three tests' prompts and boards. The one-context prompt is judge 1's with only the instruction and reply
format changed; the self-advocate prompt is the advocate board's decider prompt with the advocate's case replaced by
the judge's own; mixed boards draw the same task and board for each source, 3 + 2 alternating."""
from __future__ import annotations
import collections, json, pathlib

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.devils_advocate import render_advocate_decider_prompt
from evo_blackboard.experiments.group_structure import render_deliberator_prompt
from scripts.a23.common import RULES, STRUCTURE
from scripts.a40 import sequential as seq
from scripts.a42 import three_tests as t3

RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]
TASK = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)
POSTED = [{"grid": WRONG, "rationale": "copy", "confidence": "high", "exact": False}] * 3 + \
         [{"grid": RIGHT, "rationale": "recolor", "confidence": "low", "exact": True}] * 2
PARTS = (seq.SEED, "luna", "natural", "t_00", 0)
ROOT = pathlib.Path(__file__).resolve().parents[1]
needs_runs = pytest.mark.skipif(not (ROOT / "runs/probes/a10_curve_arc1_luna6/calls.jsonl").exists(),
                                reason="needs the banked Luna and Haiku answers, which are not in the repository")


def test_the_one_context_prompt_is_judge_ones_with_only_the_instruction_and_reply_format_changed():
    board = render_deliberator_prompt(TASK, seq.views(POSTED, PARTS)[0], STRUCTURE)
    one = t3.one_context_prompt(TASK, POSTED, PARTS)
    head = board.rsplit("\n\n", 2)[0]
    assert one.startswith(head) and one.endswith(t3.ONE_CONTEXT_REPLY)
    assert t3.ONE_CONTEXT_INSTRUCTION in one and one.count("## Proposal ") == board.count("## Proposal ")
    s = t3.one_context_schema(TASK)
    assert list(s["properties"])[0] == "assessments" and s["required"] == ["assessments", "output", "rationale", "confidence"]


def test_a_one_context_reply_yields_five_assessment_grids_and_the_final_answer():
    m = t3.OneContextModel(t3.FakeModel())
    rec = t3.one_context_call(m, TASK, POSTED, PARTS, {}, "medium", [])
    assert len(rec["assessment_grids"]) == 5 and all(g is not None for g in rec["assessment_grids"]) and rec["grid"] is not None
    assert t3._assessments("not json") == [None] * 5


def test_the_self_advocate_prompt_replaces_only_the_advocates_case_with_the_judges_own():
    lead, slots, order, shown, nums = t3._shared_order(POSTED, (1, "x"))
    dec = render_advocate_decider_prompt(TASK, shown, nums, {"case": "c", "alternative": 0}, RULES)
    slf = t3.render_self_advocate_prompt(TASK, shown, nums)
    cut = dec.index("A devil's advocate, who did not attempt")
    assert slf.startswith(dec[:cut]) and t3.SELF_ADVOCATE_TEXT.strip()[:40] in slf and slf.endswith(t3.SELF_ADVOCATE_REPLY)
    assert "case_against" in t3.self_advocate_schema(TASK)["properties"]


@needs_runs
def test_mixed_boards_share_task_and_board_across_sources_and_alternate_three_and_two():
    units, _ = t3.mixed_units()
    by = collections.defaultdict(dict)
    for u in units:
        by[(u["problem_id"], u["board"])][u["posted_source"]] = u
    assert all(len(v) == 3 for v in by.values()) and len(by) == 24 * t3.MIXED_BOARDS_PER_TASK
    for (p, b), v in by.items():
        c = collections.Counter(v["mixed"]["posted_models"])
        assert c == ({"luna": 3, "haiku": 2} if b % 2 == 0 else {"luna": 2, "haiku": 3})
        assert set(v["luna"]["posted_models"]) == {"luna"} and set(v["haiku"]["posted_models"]) == {"haiku"}
