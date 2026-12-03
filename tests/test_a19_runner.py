"""A19 runner plumbing (scripts/a19/common.py): fixture programs hit every verdict path, a coder's programs map back to
the right board slots through its shuffled order, cell rows, and the output-folder guard."""
from __future__ import annotations

import json
import re

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments import rule_runner as rr
from scripts.a19 import common
from scripts.a19.common import cell_rows, coder_job, fake_program, pack, prepare_out, unpack, visible

needs_box = pytest.mark.skipif(rr.box_problem() is not None, reason=f"the locked box cannot run here: {rr.box_problem()}")
TASK = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 2]], output=[[2, 1]]), ArcPair(input=[[3, 4]], output=[[4, 3]])],
               test_input=[[5, 6]], test_output=[[6, 5]])


def test_pack_round_trip_and_visible_hides_correctness():
    g = [[0, 1, 2], [3, 4, 5]]
    assert pack(g) == "012/345" and unpack(pack(g)) == g and pack(None) is None
    assert visible({"grid": g, "rationale": "r", "confidence": "high", "exact": True}) == {"grid": g, "rationale": "r", "confidence": "high"}


@needs_box
@pytest.mark.parametrize("kind, verdict, reason", [
    ("fits", "FITS", None), ("fails", "FAILS", None),
    ("identity", "COULD NOT VERIFY", "the program's test output is not this proposal's posted answer"),
    ("crash", "COULD NOT VERIFY", "the program crashed on the test input"),
    ("rejected", "COULD NOT VERIFY", "the program was rejected by the checker"),
    ("invalid", "COULD NOT VERIFY", "the program returned an invalid grid on the test input"),
])
def test_fixture_programs_drive_every_verdict_path(kind, verdict, reason):
    _, check = rr.check_program(fake_program(kind, TASK, [[9, 9]]), TASK.train_pairs, TASK.test_input, [[9, 9]])
    assert (check["verdict"], check["reason"]) == (verdict, reason)


class EchoCoder:
    """A stand-in model whose programs return exactly the grid each proposal shows in the prompt it received."""

    def complete(self, task, prompt, seed, schema, effort):
        shown = re.findall(r"## Proposal (\d+) \(1x1\)\n(\d)", prompt)
        programs = [{"proposal": int(i), "code": f"def transform(grid):\n    return [[{g}]]\n"} for i, g in shown]
        return json.dumps({"programs": programs}), 100, 100


@needs_box
def test_coder_programs_map_back_to_their_board_slots():
    posted = [{"grid": [[d]], "rationale": "r", "confidence": "low", "exact": d == 3} for d in (7, 3, 8, 1, 4)]
    calls, programs = [], []
    for agent in range(4):   # several shuffles
        checks, rec = coder_job(EchoCoder(), TASK, posted, "S1", agent, "coder", (1, "x"), "medium", {"unit": 0}, calls,
                                programs, 6.0)
        assert all(c["reproduces_posted"] is True for c in checks)   # each slot judged against its own proposal
    assert [p["posted_exact"] for p in programs if p["agent"] == 0] == [p["posted_exact"] for p in sorted(
        [p for p in programs if p["agent"] == 0], key=lambda p: p["shown_as"])]
    assert sorted(p["slot"] for p in programs if p["agent"] == 1) == [0, 1, 2, 3, 4]
    assert all('"exact"' not in json.dumps(c.get("programs")) for c in calls)


def test_cell_rows_board_answer_pairs_and_tokens():
    good, bad = [[6, 5]], [[0]]
    dec = [{"grid": g, "call_failed": False, "prompt_tokens": 10, "completion_tokens": 1} for g in (good, bad, good)]
    coders = [{"call_failed": False, "programs": {"1": "x"}, "prompt_tokens": 5, "completion_tokens": 2}] * 3
    checks = [[{"verdict": "FITS", "reproduces_posted": True}, None, {"verdict": "FAILS", "reproduces_posted": True}]] * 5
    rows = cell_rows({"G1": {"coders": coders, "checks": checks, "deciders": dec}}, good)
    g1 = rows["G1"]
    assert g1["board_correct"] and g1["pairs_correct"] == [True, True, False]   # (0,1) ties to the first: good
    assert g1["verdicts"][0] == ["FITS", "COULD NOT VERIFY", "FAILS"] and g1["fidelity"][0] == [True, None, True]
    assert g1["tokens"] == {"prompt": 45, "completion": 9, "calls": 6}


def test_cell_rows_pair_tie_goes_to_the_first_generalist():
    good, bad = [[6, 5]], [[0]]
    dec = [{"grid": g, "call_failed": False, "prompt_tokens": 0, "completion_tokens": 0} for g in (bad, good, good)]
    row = cell_rows({"G1": {"coders": [], "checks": [], "deciders": dec}}, good)["G1"]
    assert row["pairs_correct"] == [False, False, True] and row["board_correct"]


def test_output_folder_guard(tmp_path):
    out = prepare_out(tmp_path, "run")
    (out / "programs.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="choose a new --out"):
        prepare_out(tmp_path, "run")


def test_box_monitor_aborts_only_when_the_box_itself_fails():
    m = common.BoxMonitor()
    common.ABORT.clear()
    ok = {"status": "ok", "seconds": 0.1}
    for _ in range(100):
        m.record("S1", ok, {"verdict": "FITS"})
    for _ in range(19):
        m.record("S1", {"status": "crashed", "seconds": 0.1}, {"verdict": "COULD NOT VERIFY"})   # the program's fault
    assert not common.ABORT.is_set()
    for _ in range(20):
        m.record("S1", {"status": "refused", "seconds": 0.0}, {"verdict": "COULD NOT VERIFY"})
    assert common.ABORT.is_set()
    common.ABORT.clear()
