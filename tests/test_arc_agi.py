"""Offline tests for the ARC-AGI-1 benchmark family.

Dataset-dependent tests skip when data/arc_agi_1 is absent (the dataset is a
local benchmark input, never versioned). Structural tests always run.
"""
from __future__ import annotations

import json

import pytest

from evo_blackboard.agents.schema_translation import build_response_format, validate_instance
from evo_blackboard.benchmarks.arc_agi import (
    DEFAULT_DATA_ROOT,
    arc_structured_output_schema,
    load_arc_tasks,
    parse_arc_response,
    plurality_vote,
    render_arc_board_prompt,
    render_arc_prompt,
    score_arc_response,
)

needs_data = pytest.mark.skipif(
    not (DEFAULT_DATA_ROOT / "evaluation").is_dir(),
    reason="ARC-AGI-1 dataset not installed under data/arc_agi_1")


# ------------------------------------------------------------- structural

def test_plurality_vote_is_deterministic_and_oracle_free():
    a, b = [[1, 2]], [[3, 4]]
    winner, meta = plurality_vote([a, b, None, a])
    assert winner == a and meta["winner_votes"] == 2 and meta["votes_cast"] == 3


def test_plurality_tie_breaks_to_lowest_index():
    winner, meta = plurality_vote([[[1]], [[2]]])
    assert winner == [[1]] and meta["tied"] is True


def test_all_abstain_yields_no_answer():
    winner, meta = plurality_vote([None, None])
    assert winner is None and meta["votes_cast"] == 0


def test_parser_fails_closed_on_garbage():
    grid, demos, errors = parse_arc_response("the answer is probably a spiral")
    assert grid is None and errors == ["malformed JSON"]


def test_parser_rejects_out_of_range_cells():
    grid, _demos, errors = parse_arc_response(json.dumps({"output": [[0, 17]]}))
    assert grid is None and any("0..9" in e for e in errors)


def test_parser_rejects_ragged_grids():
    grid, _demos, errors = parse_arc_response(json.dumps({"output": [[1, 2], [3]]}))
    assert grid is None and any("width" in e for e in errors)


# ------------------------------------------------------- dataset-dependent

@needs_data
def test_loader_is_deterministic_and_fingerprinted():
    first = load_arc_tasks("evaluation", count=5, seed=7)
    second = load_arc_tasks("evaluation", count=5, seed=7)
    assert [t.problem_id for t in first] == [t.problem_id for t in second]
    assert all(t.instance_fingerprint for t in first)


@needs_data
def test_verifier_accepts_truth_and_rejects_corruption():
    task = load_arc_tasks("evaluation", count=1, seed=7)[0]
    good = json.dumps({"output": task.test_output})
    assert score_arc_response(task, good).verification_result.is_semantically_correct
    shifted = [[(c + 1) % 10 for c in row] for row in task.test_output]
    bad = json.dumps({"output": shifted})
    assert not score_arc_response(task, bad).verification_result.is_semantically_correct


@needs_data
def test_schema_translates_and_admits_ground_truth():
    task = load_arc_tasks("evaluation", count=1, seed=7)[0]
    schema = arc_structured_output_schema(task)
    build_response_format(schema)
    validate_instance({"output": task.test_output}, schema)


@needs_data
def test_board_prompt_carries_proposals_but_no_authority():
    """Counts, provenance, or scores on the board would confound the design."""
    task = load_arc_tasks("evaluation", count=1, seed=7)[0]
    grids = [[[1, 2]], [[1, 2]], None]
    prompt = render_arc_board_prompt(task, grids)
    assert "Proposal 1" in prompt and "(unreadable)" in prompt
    assert "votes" not in prompt.lower() and "score" not in prompt.lower()
    assert render_arc_prompt(task, mode="test_only").splitlines()[0] in prompt
