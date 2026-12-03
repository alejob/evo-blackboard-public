"""A26: the supervisor over the devil's advocate (prompts, parser, and the reuse of the banked advocate cases)."""
from __future__ import annotations

import json
import random

import pytest

from evo_blackboard.benchmarks.arc_agi import DEFAULT_DATA_ROOT, ArcPair, ArcTask
from evo_blackboard.experiments.supervisor import (parse_supervisor, render_supervisor_prompt, render_withheld_decider_prompt,
                                                   supervisor_schema)
from scripts.a17.planted_board import ROOT, SOURCES
from scripts.a23.common import RULES

needs_local_inputs = pytest.mark.skipif(
    not ((DEFAULT_DATA_ROOT / "evaluation").is_dir() and all((ROOT / s / "calls.jsonl").is_file() for s in SOURCES)
         and (ROOT / "runs/a22/planted/calls.jsonl").is_file() and (ROOT / "runs/a23/bank/calls.jsonl").is_file()),
    reason="needs the local ARC-AGI-1 dataset and the A10/A12/A14, A22 and A23 call logs under runs/")


def _task():
    return ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])],
                   test_input=[[1, 1], [0, 0]], test_output=[[2, 2], [0, 0]])


def _shown():
    return [{"grid": [[2, 2], [0, 0]], "rationale": "recolor 1 to 2", "confidence": "high"},
            {"grid": [[1, 1], [0, 0]], "rationale": "copy", "confidence": "low"}]


def test_parser_reads_the_three_verdicts_and_never_raises():
    for v in ("holds", "fails", "unsure"):
        parsed, err = parse_supervisor(json.dumps({"verdict": v, "reason": "checked example 1"}))
        assert parsed == {"verdict": v, "reason": "checked example 1"} and err == []
    for bad in ("not json", json.dumps({"verdict": "maybe", "reason": ""}), json.dumps({"reason": "x"}), "[]", ""):
        parsed, err = parse_supervisor(bad)
        assert parsed is None and err
    assert set(supervisor_schema()["properties"]["verdict"]["enum"]) == {"holds", "fails", "unsure"}


def test_supervisor_sees_the_case_and_the_lead_but_never_the_test_output():
    brief = {"case": "Example 1 is not reproduced by proposal 1's rule.", "alternative": 2}
    p = render_supervisor_prompt(_task(), _shown(), [1], brief)
    assert brief["case"] in p and "proposal 2 as the better answer" in p and "proposal 1's" in p
    assert "withheld from them" in p and '"verdict"' in p
    assert "Test output" not in p and "test output" not in p.lower().replace("test input", "")


def test_withheld_prompt_drops_the_case_and_says_why():
    p = render_withheld_decider_prompt(_task(), _shown(), [1], RULES)
    assert "withheld it" in p and "supervisor" in p and "Example 1 is not reproduced" not in p
    assert "better answer" not in p and '"output"' in p


@needs_local_inputs
def test_planted_cases_reuse_the_logged_advocate_cases_in_their_shown_order():
    from scripts.a26.supervisor_test import planted_units
    from scripts.group_structure_evolution import stable_seed
    units, tasks = planted_units()
    assert len(units) == 3180 and {u["draw"] for u in units} == {0, 1, 2}
    assert all(u["brief"] is not None for u in units)
    k4 = lambda r: (r["version"], r["problem_id"], r["k"], r["board"])  # noqa: E731
    a22 = {k4(r): r for r in map(json.loads, open(ROOT / "docs/a22_data/planted_rows.jsonl"))}
    for u in [u for u in units if u["draw"] == 0][:200]:
        order = list(range(5)); random.Random(stable_seed("a22vis", *u["order_parts"])).shuffle(order)
        assert order == a22[tuple(u["key"])]["order"]
