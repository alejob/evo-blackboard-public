"""A22: the leader rule, the advocate's prompt, schema and parser, the decider prompt, and the board's plumbing."""
from __future__ import annotations

import json

from evo_blackboard.agents.schema_translation import build_response_format
from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.devils_advocate import (advocate_schema, lead_sentence, leading_answer, parse_advocate,
                                                         render_advocate_decider_prompt, render_advocate_prompt)
from evo_blackboard.experiments.group_structure import _board_rules
from scripts.a12.curve_n import Sized
from scripts.a22 import advocate as runner
from scripts.group_structure_evolution import FakeModel

TASK = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1]], output=[[2]]), ArcPair(input=[[3]], output=[[4]])],
               test_input=[[5]], test_output=[[6]])
S = Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free")
RULES = _board_rules(S)


def _posted(*grids):
    return [{"grid": g, "rationale": f"r{i}", "confidence": "high", "exact": g == [[6]]} for i, g in enumerate(grids)]


def test_leading_answer_counts_ties_to_lowest_slot_and_unreadable_abstain():
    assert leading_answer(_posted([[1]], [[2]], [[2]], [[1]], [[3]])) == ([[1]], [0, 3])
    assert leading_answer(_posted(None, [[2]], [[2]], [[2]], None)) == ([[2]], [1, 2, 3])
    assert leading_answer(_posted(None, None, None, None, None)) == (None, [])
    assert leading_answer(_posted([[7]], [[8]], [[9]], [[1]], [[2]]))[1] == [0]


def test_lead_sentence_variants():
    assert lead_sentence([2, 4, 5]) == "The leading answer is the one given by proposals 2, 4 and 5, which give the same grid."
    assert "No two proposals give the same answer" in lead_sentence([3]) and "proposal 3's" in lead_sentence([3])
    assert lead_sentence([]).startswith("No proposal is readable")


def test_advocate_prompt_and_schema():
    shown = _posted([[6]], [[6]], [[6]], [[2]], [[3]])
    p = render_advocate_prompt(TASK, shown, [1, 2, 3])
    assert "You are the devil's advocate" in p and "proposals 1, 2 and 3" in p and "do not invent problems" in p
    assert "do not propose a new answer" in p and '"better_alternative"' in p.splitlines()[-1] and p.count("## Proposal ") == 5
    assert "Stated confidence: high" in p and "Rationale: r3" in p
    s = advocate_schema(5)
    assert s["properties"]["better_alternative"]["enum"] == [0, 1, 2, 3, 4, 5]
    build_response_format(s)   # raises on any construct the strict dialect cannot express


def test_parse_advocate_paths():
    ok = json.dumps({"case_against": " Example 2 is not reproduced. ", "better_alternative": 4})
    assert parse_advocate(ok, 5, [1, 2]) == ({"case": "Example 2 is not reproduced.", "alternative": 4}, [])
    lead = json.dumps({"case_against": "x", "better_alternative": 2})
    assert parse_advocate(lead, 5, [1, 2]) == ({"case": "x", "alternative": 0}, ["alternative gives the leading answer"])
    assert parse_advocate(json.dumps({"case_against": "x", "better_alternative": 9}), 5, [1])[1] == ["bad alternative"]
    assert parse_advocate(json.dumps({"case_against": "x", "better_alternative": True}), 5, [1])[1] == ["bad alternative"]
    assert parse_advocate("not json", 5, [1]) == (None, ["unparseable advocate reply"])
    assert parse_advocate(json.dumps({"case_against": "  ", "better_alternative": 0}), 5, [1]) == (None, ["empty or malformed case"])


def test_decider_prompt_carries_the_case_the_burden_and_the_board_reply_format():
    shown = _posted([[6]], [[6]], [[6]], [[2]], [[3]])
    p = render_advocate_decider_prompt(TASK, shown, [1, 2, 3], {"case": "CASE", "alternative": 4}, RULES)
    assert "argues against it by role, whether or not it is right" in p and "kept only if it survives the objections" in p
    assert "The devil's advocate's case:\nCASE\nThe advocate names proposal 4 as the better answer." in p
    assert '"confidence"' in p.splitlines()[-1] and p.count("## Proposal ") == 5
    q = render_advocate_decider_prompt(TASK, shown, [1, 2, 3], None, RULES)
    assert "(the advocate's reply could not be read)" in q
    r = render_advocate_decider_prompt(TASK, shown, [1, 2, 3], {"case": "C", "alternative": 0}, RULES)
    assert "The advocate names no better answer among the proposals." in r


def test_run_board_maps_the_alternative_back_to_the_board_slot():
    posted = _posted([[2]], [[2]], [[2]], [[6]], [[3]])
    calls: list = []
    res = runner.run_board(FakeModel(), TASK, posted, (1, "t"), {"part": "t", "unit": 0}, "medium", S, RULES, calls)
    assert res["lead_count"] == 3 and res["lead_correct"] is False and res["lead_slots"] == [0, 1, 2]
    assert len(calls) >= 5 and sorted(res["order"]) == [0, 1, 2, 3, 4]
    adv = [c for c in calls if c["role"] == "advocate" and not c.get("is_retry_source")][0]
    if adv.get("brief") and adv["brief"]["alternative"]:
        assert res["DA"]["alternative_slot"] == res["order"][adv["brief"]["alternative"] - 1]
        assert res["DA"]["alternative_correct"] == (res["DA"]["alternative_slot"] == 3)
    else:
        assert res["DA"]["alternative_slot"] is None
