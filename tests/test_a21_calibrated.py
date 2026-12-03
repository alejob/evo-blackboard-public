"""A21: the calibrated report text, the unchanged A19 default, the calibration numbers against A19's committed rows, and
the rebuild of A19's checks from logged program outputs."""
from __future__ import annotations

import json

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.group_structure import _board_rules
from evo_blackboard.experiments.rule_runner import judge
from evo_blackboard.experiments.tool_roles import (TOOL_RULE_TEXT, calibrated_rule_text,
                                                   render_specialist_decider_prompt)
from scripts.a12.curve_n import Sized
from scripts.a19.common import pack
from scripts.a21 import calibrated_deciders as cd

TASK = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1]], output=[[2]]), ArcPair(input=[[3]], output=[[4]])],
               test_input=[[5]], test_output=[[6]])
POSTED = [{"grid": [[i]], "rationale": f"r{i}", "confidence": "high"} for i in range(5)]
RULES = _board_rules(Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free"))
RATES = {"FITS": (79, 3), "FAILS": (9, 22), "COULD NOT VERIFY": (11, 75)}


def test_calibrated_text_states_the_rates_and_drops_a19s_interpretive_sentences():
    t = calibrated_rule_text(RATES)
    assert "- FITS: 79% of the programs for proposals that were correct, and 3% of those for proposals that were wrong." in t
    assert "- COULD NOT VERIFY: 11% of the programs" in t and "75% of those" in t
    assert "says nothing about the proposal" not in t and "So a program that produces" not in t
    assert t.startswith("How to read a tool report.") and "misreads part of the rule" in t


def test_a19_prompt_is_unchanged_by_default_and_only_the_rule_paragraph_changes():
    reports = [[None, None] for _ in range(5)]
    a19 = render_specialist_decider_prompt(TASK, POSTED, reports, RULES)
    assert a19 == render_specialist_decider_prompt(TASK, POSTED, reports, RULES, rule_text=TOOL_RULE_TEXT)
    cal = render_specialist_decider_prompt(TASK, POSTED, reports, RULES, rule_text=calibrated_rule_text(RATES))
    assert a19.replace(TOOL_RULE_TEXT, calibrated_rule_text(RATES)) == cal


def test_calibration_constants_match_a19s_committed_rows():
    m = cd.measured_calibration()
    assert m == {p: {s: {v: tuple(x) for v, x in d.items()} for s, d in c.items()} for p, c in cd.CALIBRATION.items()}


def _record(run, check, code_sha="abc"):
    rec = {"unit": 0, "agent": 0, "slot": 0, "code_sha": code_sha, "status": run["status"] if run else None,
           **json.loads(json.dumps({f: check[f] for f in ("verdict", "reason", "reproduces_posted", "examples", "constant_output")}))}
    if run is not None:
        rec["outputs"] = [{"ok": o["ok"], "grid": pack(o["grid"]), "error": o["error"]} for o in run["outputs"]]
    return rec


@pytest.mark.parametrize("test_out, ex2_out, verdict", [([[6]], [[4]], "FITS"), ([[6]], [[4, 4]], "FAILS"),
                                                       ([[9]], [[4]], "COULD NOT VERIFY")])
def test_rebuild_check_reproduces_the_logged_verdict(test_out, ex2_out, verdict):
    run = {"status": "ok", "outputs": [{"ok": True, "grid": g, "error": None} for g in (test_out, [[2]], ex2_out)]}
    check = judge(run, [[6]], [[[2]], [[4]]])
    assert check["verdict"] == verdict
    assert cd.rebuild_check(_record(run, check), TASK, [[6]])["verdict"] == verdict


def test_rebuild_check_refuses_a_mismatch_and_handles_no_program_and_unreadable():
    run = {"status": "ok", "outputs": [{"ok": True, "grid": g, "error": None} for g in ([[6]], [[2]], [[4]])]}
    rec = _record(run, judge(run, [[6]], [[[2]], [[4]]]))
    rec["verdict"] = "FAILS"
    with pytest.raises(cd.MismatchError):
        cd.rebuild_check(rec, TASK, [[6]])
    no_prog = _record(None, judge(None, [[6]], [[[2]], [[4]]]), code_sha=None)
    assert cd.rebuild_check(no_prog, TASK, [[6]])["reason"] == "no program was written for this proposal"
    unread = _record(None, judge(None, None, [[[2]], [[4]]], no_program_reason="the proposal is unreadable"))
    assert cd.rebuild_check(unread, TASK, None)["reason"] == "the proposal is unreadable"
    no_prog_unreadable = _record(None, judge(None, None, [[[2]], [[4]]]), code_sha=None)
    assert cd.rebuild_check(no_prog_unreadable, TASK, None)["reason"] == "no program was written for this proposal"
