"""A18 roles: refuter prompt and schema, verdict parsing, decider prompt."""
from __future__ import annotations

import json

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.division_of_labor import (parse_verdicts, refuter_schema, render_decider_prompt,
                                                          render_refuter_prompt)
from evo_blackboard.experiments.group_structure import _board_rules
from evo_blackboard.agents.schema_translation import build_response_format
from scripts.a12.curve_n import Sized


def _task():
    return ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1]], output=[[2]]), ArcPair(input=[[3]], output=[[4]])],
                   test_input=[[5]], test_output=[[6]])


POSTED = [{"slot": i, "grid": [[i]], "rationale": f"r{i}", "confidence": "high"} for i in range(5)]


def test_refuter_prompt_shows_proposals_not_answer_and_drops_task_reply_line():
    p = render_refuter_prompt(_task(), POSTED)
    assert p.count("## Proposal ") == 5 and "You are a refuter" in p and '"verdicts"' in p
    assert 'Reply with JSON only: {"output"' not in p and "## Example 2 input" in p


def test_refuter_schema_translates_strictly():
    s = refuter_schema(_task(), 5)
    item = s["properties"]["verdicts"]["items"]
    assert item["properties"]["first_failing_example"]["enum"] == [0, 1, 2]
    build_response_format(s)  # raises on any construct the strict dialect cannot express


def test_parse_verdicts_good_partial_and_bad():
    good = json.dumps({"verdicts": [{"proposal": i, "fits_all_examples": i == 2, "first_failing_example": 0 if i == 2 else 1,
                                     "note": "n"} for i in range(1, 6)]})
    v, err = parse_verdicts(good, 5)
    assert len(v) == 5 and v[2]["fits"] and not v[1]["fits"] and err == []
    v, err = parse_verdicts(json.dumps({"verdicts": [{"proposal": 1, "fits_all_examples": True, "first_failing_example": 0, "note": ""}]}), 5)
    assert list(v) == [1] and any("1 of 5" in e for e in err)
    assert parse_verdicts("not json", 5) == (None, ["unparseable refuter reply"])


def test_decider_prompt_attaches_each_refuters_check_and_keeps_board_reply_format():
    s = Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free")
    checks = [[{"fits": True, "first_failing_example": 0, "note": "ok"}, None] for _ in range(5)]
    p = render_decider_prompt(_task(), POSTED, checks, _board_rules(s))
    assert p.count("Refuter checks:") == 5 and p.count("- Refuter 1: fits every worked example") == 5
    assert p.count("- Refuter 2: no check recorded") == 5 and '"confidence"' in p.splitlines()[-1]
