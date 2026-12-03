"""A19 roles: coder prompt, strict schema, tolerant program parsing, the tool report and both decider prompts. The
verdict rule itself is tested end to end in test_rule_runner.py; here it is exercised through judge() without the box."""
from __future__ import annotations

import json

from evo_blackboard.agents.schema_translation import build_response_format
from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.group_structure import _board_rules
from evo_blackboard.experiments.rule_runner import CNV, FAILS, FITS, judge
from evo_blackboard.experiments.tool_roles import (TOOL_RULE_TEXT, coder_schema, parse_programs, render_coder_prompt,
                                                   render_generalist_decider_prompt, render_specialist_decider_prompt,
                                                   render_tool_report)
from scripts.a12.curve_n import Sized


def _task():
    return ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1]], output=[[2]]), ArcPair(input=[[3]], output=[[4]])],
                   test_input=[[5]], test_output=[[6]])


POSTED = [{"slot": i, "grid": [[i]], "rationale": f"r{i}", "confidence": "high"} for i in range(5)]
RULES = _board_rules(Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free"))


def _run(*grids):
    return {"status": "ok", "outputs": [{"ok": g is not None, "grid": g, "error": None if g is not None else "crash: E"} for g in grids]}


FITS_CHECK = judge(_run([[6]], [[2]], [[4]]), [[6]], [[[2]], [[4]]])
FAILS_CHECK = judge(_run([[6]], [[2]], [[4, 4]]), [[6]], [[[2]], [[4]]])
CNV_CHECK = judge(_run([[7]], [[2]], [[4]]), [[6]], [[[2]], [[4]]])
NO_PROGRAM = judge(None, [[6]], [[[2]], [[4]]])


def test_coder_prompt_shows_the_refuters_evidence_and_asks_for_programs_not_answers():
    p = render_coder_prompt(_task(), POSTED)
    assert p.count("## Proposal ") == 5 and "Rationale: r3" in p and "Stated confidence: high" in p
    assert "You are a coder" in p and "do not propose an answer" in p and "def transform(grid)" in p
    assert "copy, itertools, collections, math, functools and operator" in p and "underscore" in p
    assert 'Reply with JSON only: {"output"' not in p and "## Example 2 input" in p and "## Test input" in p
    assert p.rstrip().endswith("No prose, no code fences.") and '"programs"' in p.splitlines()[-1]
    assert "even if you think it is wrong" in p and "hard-code" in p


def test_coder_schema_translates_strictly():
    s = coder_schema(5)
    item = s["properties"]["programs"]["items"]
    assert item["properties"]["proposal"]["enum"] == [1, 2, 3, 4, 5] and item["required"] == ["proposal", "code"]
    build_response_format(s)   # raises on any construct the strict dialect cannot express


def test_parse_programs_good_partial_fenced_and_bad():
    good = json.dumps({"programs": [{"proposal": i, "code": f"def transform(grid):\n    return [[{i}]]\n"} for i in range(1, 6)]})
    progs, err = parse_programs(good, 5)
    assert sorted(progs) == [1, 2, 3, 4, 5] and err == [] and "[[3]]" in progs[3]
    fenced = "```json\n" + json.dumps({"programs": [{"proposal": 2, "code": "```python\ndef transform(grid):\n    return grid\n```"}]}) + "\n```"
    progs, err = parse_programs(fenced, 5)
    assert progs == {2: "def transform(grid):\n    return grid"} and any("1 of 5" in e for e in err)
    messy = json.dumps({"programs": [{"proposal": 1, "code": "x"}, {"proposal": 1, "code": "y"}, {"proposal": 9, "code": "z"},
                                     {"proposal": True, "code": "w"}, {"proposal": 3, "code": 7}, {"proposal": 4, "code": "  "},
                                     {"code": "v"}, "junk"]})
    progs, err = parse_programs(messy, 5)
    assert progs == {1: "x"}
    assert "bad or repeated proposal number 1" in err and "bad or repeated proposal number 9" in err
    assert err.count("unreadable entry") == 4 and "empty program for proposal 4" in err
    assert parse_programs("not json", 5) == (None, ["unparseable coder reply"])
    assert parse_programs(json.dumps({"programs": "x"}), 5) == (None, ["unparseable coder reply"])
    assert parse_programs(json.dumps({"programs": []}), 5) == (None, ["programs for 0 of 5 proposals"])


def test_verdicts_through_judge():
    assert (FITS_CHECK["verdict"], FAILS_CHECK["verdict"], CNV_CHECK["verdict"], NO_PROGRAM["verdict"]) == (FITS, FAILS, CNV, CNV)


def test_tool_report_lines():
    assert render_tool_report(FITS_CHECK, "coder 1's program") == [
        "Tool report on coder 1's program:", "- reproduces this proposal's posted answer: yes", "- example 1: pass",
        "- example 2: pass", "- verdict: FITS"]
    assert render_tool_report(FAILS_CHECK, "your program")[3:] == [
        "- example 2: fail (shape mismatch: expected 1x1, got 1x2)", "- verdict: FAILS"]
    cells = judge(_run([[6]], [[9]], [[4]]), [[6]], [[[2]], [[4]]])
    assert "- example 1: fail (1 of 1 cells differ)" in render_tool_report(cells, "x")
    assert render_tool_report(CNV_CHECK, "x")[1] == "- reproduces this proposal's posted answer: no"
    assert render_tool_report(CNV_CHECK, "x")[-1] == "- verdict: COULD NOT VERIFY"
    assert render_tool_report(NO_PROGRAM, "x") == ["Tool report on x:", "- no program was written for this proposal",
                                                     "- verdict: COULD NOT VERIFY"]
    assert render_tool_report(None, "x")[1] == "- no program was written for this proposal"
    rejected = judge({"status": "rejected", "outputs": [{"ok": False, "grid": None, "error": "not run: rejected"}] * 3},
                     [[6]], [[[2]], [[4]]])
    assert render_tool_report(rejected, "x") == [
        "Tool report on x:", "- reproduces this proposal's posted answer: no (the program was rejected by the checker)",
        "- verdict: COULD NOT VERIFY"]
    partial = judge(_run([[6]], [[2]], None), [[6]], [[[2]], [[4]]])
    # review decision 2026-10-03: under COULD NOT VERIFY no example-by-example lines are shown, only the reason
    assert render_tool_report(partial, "x") == [
        "Tool report on x:", "- reproduces this proposal's posted answer: yes",
        "- not checked: a worked example could not be checked", "- verdict: COULD NOT VERIFY"]
    assert not any(line.startswith("- example") for line in render_tool_report(CNV_CHECK, "x"))


def test_specialist_decider_prompt_attaches_both_coders_reports_and_keeps_board_reply_format():
    reports = [[FITS_CHECK, None] for _ in range(5)]
    p = render_specialist_decider_prompt(_task(), POSTED, reports, RULES)
    assert p.count("Tool report on coder 1's program:") == 5 and p.count("Tool report on coder 2's program:") == 5
    assert p.count("- no program was written for this proposal") == 5 and TOOL_RULE_TEXT in p
    assert "Then 2 coders, who did not attempt the task" in p and "none has been checked" not in p
    assert "COULD NOT VERIFY says nothing about the proposal" in p and "gets a worked example wrong" in p
    assert p.index(TOOL_RULE_TEXT) < p.index("## Proposal 1")
    assert '"confidence"' in p.splitlines()[-1] and p.count("## Proposal ") == 5


def test_generalist_decider_prompt_shows_only_its_own_report():
    p = render_generalist_decider_prompt(_task(), POSTED, [FAILS_CHECK] * 5, RULES)
    assert p.count("Tool report on your program:") == 5 and "coder 1" not in p and "Earlier, you wrote a program" in p
    assert TOOL_RULE_TEXT in p and '"confidence"' in p.splitlines()[-1] and p.count("- verdict: FAILS") == 5
