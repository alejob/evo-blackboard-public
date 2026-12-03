"""A27: natural consensus boards for the adversary evolution (deterministic, drawn only from the environment's tasks)."""
from __future__ import annotations

import pytest

from evo_blackboard.benchmarks.arc_agi import DEFAULT_DATA_ROOT
from evo_blackboard.experiments.devils_advocate import leading_answer
from scripts.a17.planted_board import ROOT, SOURCES

needs_local_inputs = pytest.mark.skipif(
    not ((DEFAULT_DATA_ROOT / "evaluation").is_dir() and all((ROOT / s / "calls.jsonl").is_file() for s in SOURCES)),
    reason="needs the local ARC-AGI-1 dataset and the A10/A12/A14 call logs under runs/")


@needs_local_inputs
def test_boards_are_natural_consensus_boards_from_the_environment_and_reproducible():
    from scripts.a27.natural_evolve import natural_inputs, sample_boards
    envs, tasks, props, src = natural_inputs()
    assert (len(envs["Trap"]), len(envs["Reliable"])) == (13, 42)
    a = sample_boards(envs, props, tasks, "Trap", 127101, 0, 36)
    b = sample_boards(envs, props, tasks, "Trap", 127101, 0, 36)
    assert [x["pool_ids"] for x in a] == [x["pool_ids"] for x in b]
    assert all(x["problem_id"] in envs["Trap"] and len(leading_answer(x["posted"])[1]) >= 3 for x in a)
    c = sample_boards(envs, props, tasks, "Trap", 127101, 1, 36)
    assert [x["pool_ids"] for x in a] != [x["pool_ids"] for x in c]
