"""A39: confirmation pools drawn from a model's bank, and the atlas and cell rule applied to them."""
from __future__ import annotations
import json, pathlib, random, subprocess, sys

import pytest

from evo_blackboard.benchmarks.arc_agi import DEFAULT_DATA_ROOT, ArcPair, ArcTask
from scripts.cerberos.confirm_from_bank import draw, run
from scripts.group_structure_evolution import FakeModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not (DEFAULT_DATA_ROOT / "evaluation").is_dir(), reason="needs the local ARC-AGI-1 dataset")
RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]


def task(tid):
    return ArcTask(task_id=tid, train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)


def bank_for(pids, n=30, right=8):
    return {p: [{"problem_id": p, "grid": RIGHT if i < right else WRONG, "rationale": "r", "confidence": "high", "exact": i < right,
                 "source": "curve10_x", "seed": i} for i in range(n)] for p in pids}


def test_pools_are_seeded_draws_and_rows_carry_the_curve_keys():
    ts = [task("ta"), task("tb")]; bank = bank_for([t.problem_id for t in ts])
    assert draw(bank, "ta_00", 10, 1, 0) == draw(bank, "ta_00", 10, 1, 0) and draw(bank, "ta_00", 10, 1, 0) != draw(bank, "ta_00", 10, 1, 1)
    assert len({q["seed"] for q in draw(bank, "ta_00", 10, 1, 3)}) == 10                     # no answer twice in a pool
    rows = run(FakeModel(), bank, ts, reps=4, agents=10, seed=1, tag=9)
    assert len(rows) == 8 and set(rows[0]) >= {"problem_id", "rep", "agents", "k_all", "voting", "half_all_prc"}
    assert all(r["agents"] == 10 and 0 <= r["k_all"] <= 8 and len(r["answers"]) == 10 for r in rows)
    with pytest.raises(SystemExit, match="banked answers"):
        draw(bank, "ta_00", 31, 1, 0)


def test_the_atlas_and_cell_rule_read_curve_and_confirmation_rows_together():
    from scripts.a39.atlas_and_cells import analyze
    rng = random.Random(4); curve = {"arc1": [], "arc1_mid": [], "arc2": []}; confirm = {"arc1": [], "arc1_mid": [], "arc2": []}
    for i in range(30):                                       # 30 ARC-AGI-1 tasks: the first 12 reward the board strongly
        pid = f"t{i:02d}_00"; lst = "arc1" if i % 2 else "arc1_mid"; gain = 0.45 if i < 12 else 0.0; solo = 0.1 + 0.01 * (i % 10)
        for rep in range(13):
            v = rng.random() < 0.3; b = v or (rng.random() < gain)
            (curve if rep < 3 else confirm)[lst].append({"problem_id": pid, "rep": rep, "agents": 10, "k_all": round(10 * solo), "voting": v, "half_all_prc": b})
    res = analyze(curve, confirm, draws=300)
    assert res["confirmation"]["arc1"]["pools"] == 300 and res["confirmation"]["arc1"]["board_minus_voting"][0] > 0
    assert res["atlas"]["arc1"]["tasks_with_shrunk_premium"] == 30 and res["cells"]["rule_applies"] and res["cells"]["size"] == 12
    assert set(res["cells"]["hill"]) == {f"t{i:02d}_00" for i in range(12)}            # the planted hill is found
    assert not set(res["cells"]["hill"]) & set(res["cells"]["noreward"])


def test_the_rule_falls_back_to_a_smaller_size_in_the_registered_order():
    from scripts.a39.atlas_and_cells import analyze
    rng = random.Random(5); curve = {"arc1": [], "arc1_mid": [], "arc2": []}; confirm = {"arc1": [], "arc1_mid": [], "arc2": []}
    for i in range(20):                                       # 20 tasks: two cells of 12 are impossible, of 10 possible
        pid = f"t{i:02d}_00"; gain = 0.45 if i < 10 else 0.0
        for rep in range(13):
            v = rng.random() < 0.3; b = v or (rng.random() < gain)
            (curve if rep < 3 else confirm)["arc1"].append({"problem_id": pid, "rep": rep, "agents": 10, "k_all": 2, "voting": v, "half_all_prc": b})
    res = analyze(curve, confirm, draws=200)
    assert res["cells"]["rule_applies"] and res["cells"]["size"] == 10 and len(res["cells"]["sizes_that_failed"]) == 2


def test_too_few_tasks_and_the_rule_says_so():
    from scripts.a39.atlas_and_cells import analyze
    curve = {"arc1": [{"problem_id": f"t{i}_00", "rep": r, "agents": 10, "k_all": 2, "voting": False, "half_all_prc": r % 2 == 0}
                      for i in range(10) for r in range(6)], "arc1_mid": [], "arc2": []}
    res = analyze(curve, {"arc1": [], "arc1_mid": [], "arc2": []}, draws=100)
    assert res["cells"]["rule_applies"] is False and "cannot be applied" in res["cells"]["reason"]


def test_gemmas_confirmation_lists_follow_the_fixed_rule():
    from scripts.a39.make_confirm_lists import lists
    got = lists()
    assert {k: len(v) for k, v in got.items()} == {"arc1": 13, "arc1_mid": 12, "arc2": 12}
    for lst, ids in got.items():
        assert json.loads((ROOT / f"scripts/a39/confirm_{lst}.json").read_text())["evolution_pool"] == ids


@needs_data
def test_the_runner_on_gemmas_real_bank_offline(tmp_path):
    out = f"runs/_test_a39_{tmp_path.name}"
    p = subprocess.run([sys.executable, "scripts/cerberos/confirm_from_bank.py", "--mode", "fake", "--bank", "runs/a16/cerberos/kevin_handoff_20261020",
                        "--split", "scripts/a39/confirm_arc2.json", "--benchmark", "arc2", "--reps", "2", "--out", out], cwd=ROOT, capture_output=True, text=True)
    try:
        assert p.returncode == 0, p.stderr[-2000:]
        s = json.loads((ROOT / out / "summary.json").read_text())
        assert s["pools"] == 24 and s["tasks"] == 12 and s["calls"] == 24 * 5 and s["failed_after_retry"] == 0
    finally:
        import shutil
        if (ROOT / out).exists():
            shutil.move(str(ROOT / out), str(tmp_path / "moved"))
