"""A31: the supervisor's stances, the reuse of A26's banked outcomes, and the analysis."""
from __future__ import annotations
import json, pathlib, subprocess, sys

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.supervisor import SUPERVISOR_INSTRUCTION, SUPERVISOR_STANCES, render_supervisor_prompt
from scripts.a31.analyze_a31 import compare, harmful, helpful, separation

ROOT = pathlib.Path(__file__).resolve().parents[1]
HAVE_LOGS = all((ROOT / p).exists() for p in ("runs/a22/planted/calls.jsonl", "runs/a23/bank/calls.jsonl", "runs/probes/a10_curve_arc1_luna6"))


def test_a_stance_only_adds_its_paragraph_and_no_stance_is_a26s_prompt():
    task = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])],
                   test_input=[[1, 1], [0, 0]], test_output=[[2, 2], [0, 0]])
    shown = [{"grid": task.test_output, "rationale": "r", "confidence": "high"}] * 5
    brief = {"case": "the rule fails on example 2", "alternative": 3}
    base = render_supervisor_prompt(task, shown, [1, 2, 3], brief)
    assert base == render_supervisor_prompt(task, shown, [1, 2, 3], brief, None)
    assert not any(text in base for text in SUPERVISOR_STANCES.values())
    for stance, text in SUPERVISOR_STANCES.items():
        prompt = render_supervisor_prompt(task, shown, [1, 2, 3], brief, stance)
        assert prompt.replace(" " + text, "") == base          # the stance paragraph is the only difference
        assert text in prompt and prompt.index(text) > prompt.index("Your verdict decides what the deciders see")
    assert set(SUPERVISOR_STANCES) == {"strict", "doubting"} and "{lead}" in SUPERVISOR_INSTRUCTION


def row(task, lead_correct, plain, advocate, withheld, supervisor, a26_withheld, a26_supervisor):
    return {"problem_id": task, "lead_correct": lead_correct, "plain": plain, "advocate": advocate, "withheld": withheld,
            "supervisor": supervisor, "a26_withheld": a26_withheld, "a26_supervisor": a26_supervisor}


def test_separation_rises_only_when_harmful_cases_are_withheld_more_than_helpful_ones():
    rows = []
    for t in range(6):
        # harmful: leader right, plain right, advocate wrong. This supervisor withholds all of them; A26's withheld half.
        rows += [row(f"t{t}", True, 1, 0, True, 1, i % 2 == 0, 1 if i % 2 == 0 else 0) for i in range(4)]
        # helpful: leader wrong, plain wrong, advocate right. Both supervisors withhold a quarter.
        rows += [row(f"t{t}", False, 0, 1, i == 0, 0 if i == 0 else 1, i == 0, 0 if i == 0 else 1) for i in range(4)]
    assert all(harmful(r) != helpful(r) for r in rows)
    assert separation(rows, lambda r: r["withheld"]) == pytest.approx(1.0 - 0.25)
    assert separation(rows, lambda r: r["a26_withheld"]) == pytest.approx(0.5 - 0.25)
    res = compare({"strict": rows}, draws=200)
    assert res["harmful_cases"] == 24 and res["helpful_cases"] == 24
    assert res["separation"]["strict"]["minus_a26"][0] == pytest.approx(0.5) and res["separation"]["strict"]["better_than_a26"]
    assert res["against_a26"]["strict"]["leader_right"][0] == pytest.approx(0.5)     # every harmful case is now saved
    assert res["against_a26"]["strict"]["leader_wrong"][0] == pytest.approx(0.0)
    assert res["three_supervisors"]["a26"]["leader_right"]["share_withheld"] == 0.5
    # a stricter threshold with the same blind spot: more of both kinds withheld, separation unchanged
    shifted = []
    for t in range(6):
        shifted += [row(f"t{t}", True, 1, 0, i < 3, 1 if i < 3 else 0, i % 2 == 0, 1 if i % 2 == 0 else 0) for i in range(4)]   # 75% against 50%
        shifted += [row(f"t{t}", False, 0, 1, i < 2, 0 if i < 2 else 1, i == 0, 0 if i == 0 else 1) for i in range(4)]         # 50% against 25%
    res = compare({"strict": shifted}, draws=200)
    assert res["separation"]["strict"]["minus_a26"][0] == pytest.approx(0.0) and not res["separation"]["strict"]["better_than_a26"]
    assert res["against_a26"]["strict"]["leader_right"][0] > 0 > res["against_a26"]["strict"]["leader_wrong"][0]   # a trade, not a gain


@pytest.mark.skipif(not HAVE_LOGS, reason="needs the banked A22/A23 call logs, which are not in the repository")
def test_a_fake_run_reuses_the_banks_and_only_pays_for_newly_withheld_cases(tmp_path):
    out = f"runs/a31_fake_test_{tmp_path.name}"
    try:
        subprocess.run([sys.executable, "scripts/a31/paranoid_supervisor.py", "--mode", "fake", "--part", "planted", "--stance", "strict",
                        "--limit", "240", "--out", out], cwd=ROOT, check=True, capture_output=True)
        rows = [json.loads(l) for l in open(ROOT / out / "rows.jsonl")]
        calls = [json.loads(l) for l in open(ROOT / out / "calls.jsonl")]
        assert len(rows) == 240
        decider_keys = {(tuple(c["key"]), c["draw"]) for c in calls if c.get("role") == "decider"}
        for r in rows:
            k = (tuple(r["key"]), r["draw"])
            if not r["withheld"]:
                assert r["supervisor"] == r["advocate"] and r["deciders_from"] == "advocate bank" and k not in decider_keys
            elif r["a26_withheld"]:
                assert r["supervisor"] == r["a26_supervisor"] and r["deciders_from"] == "a26 bank" and k not in decider_keys
            else:
                assert r["deciders_from"] == "new" and k in decider_keys and len(r["deciders_correct"]) == 4
        assert {r["deciders_from"] for r in rows} == {"advocate bank", "a26 bank", "new"}
        from scripts.a26.analyze_a26 import planted
        assert "primary_supervisor_minus_advocate_leader_right" in planted(rows)      # A26's analysis reads these rows
    finally:
        import shutil
        if (ROOT / out).exists():
            shutil.move(str(ROOT / out), str(tmp_path / "fake_run"))
