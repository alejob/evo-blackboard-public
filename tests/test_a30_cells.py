"""A30: the A10 rules as functions (scripts/a30/cells.py) must give back Luna 6's committed A10 lists, atlas and cells
when applied to Luna's committed rows, so that applying them to another model applies the same rule."""
from __future__ import annotations
import json, pathlib

import pytest

from scripts.a30.cells import KEYS_A10, KEYS_CURVE_N, atlas, cells, confirm_ids, load_rows

ROOT = pathlib.Path(__file__).resolve().parents[1]
# fake runs of curve_n.py load the ARC-AGI-1 evaluation tasks, which are not in the repository (as in test_arc_agi.py)
from evo_blackboard.benchmarks.arc_agi import DEFAULT_DATA_ROOT  # noqa: E402
needs_data = pytest.mark.skipif(not (DEFAULT_DATA_ROOT / "evaluation").is_dir(), reason="needs the local ARC-AGI-1 dataset")


def luna(name):
    return load_rows(ROOT / "docs/a10_data/curve_rows" / f"{name}_rows.jsonl")


def committed(path):
    return json.loads((ROOT / path).read_text())


@pytest.mark.parametrize("name", ["arc1", "arc1_mid", "arc2"])
def test_the_confirmation_rule_gives_back_lunas_lists(name):
    assert confirm_ids(luna(f"curve_{name}"), KEYS_A10) == sorted(committed(f"scripts/a10/confirm_{name}.json")["evolution_pool"])


@pytest.mark.parametrize("src,names", [("arc1", ["arc1", "arc1_mid"]), ("arc2", ["arc2"])])
def test_the_atlas_gives_back_lunas_atlas(src, names):
    rows = []
    for n in names:
        rows += luna(f"curve_{n}") + luna(f"confirm_{n}")
    mine, ref = atlas(rows, KEYS_A10), committed("docs/a10_data/a10_task_atlas.json")[src]
    assert (mine["mu"], mine["tau"]) == (ref["mu"], ref["tau"])
    assert [t["problem_id"] for t in mine["tasks"]] == [t["problem_id"] for t in ref["tasks"]]
    for a, b in zip(mine["tasks"], ref["tasks"]):
        assert {k: a.get(k) for k in ("pools", "solo", "voting", "prc_D", "prc_D_prem", "h_eb", "shrink_w")} == \
               {k: b.get(k) for k in ("pools", "solo", "voting", "prc_D", "prc_D_prem", "h_eb", "shrink_w")}


def test_the_cell_rule_gives_back_lunas_cells():
    c = cells(committed("docs/a10_data/a10_task_atlas.json")["arc1"]["tasks"])
    assert c["hill"] == sorted(committed("scripts/a10/split_hill12.json")["evolution_pool"])
    assert c["noreward"] == sorted(committed("scripts/a10/split_noreward12.json")["evolution_pool"])
    assert not set(c["hill"]) & set(c["noreward"])


def rows_for(task, pools, k, voting, board):
    return [{"problem_id": task, "rep": r, "agents": 10, "k_all": k, "voting": voting[r % len(voting)],
             "half_all": board[r % len(board)], "half_all_prc": board[r % len(board)],
             "half_all_prc|everyone": board[r % len(board)]} for r in range(pools)]


def test_the_rules_read_curve_n_rows():
    rows = []
    for i in range(14):   # hill: the board always right, voting never
        rows += rows_for(f"h{i:02d}", 13, 1 + i % 4, [False], [True])
    for i in range(14):   # flat: board and voting agree
        rows += rows_for(f"f{i:02d}", 13, 1 + i % 4, [True, False], [True, False])
    rows += rows_for("easy", 3, 9, [True], [True]) + rows_for("never", 3, 0, [False], [False])
    ids = confirm_ids(rows, KEYS_CURVE_N)
    assert "easy" not in ids and "never" not in ids and len(ids) == 28   # solo .9 and 0 fall outside [.05, .50]
    a = atlas(rows, KEYS_CURVE_N)
    assert sum("h_eb" in t for t in a["tasks"]) == 28                     # the 3-pool tasks get no shrunk premium
    c = cells(a["tasks"])
    assert all(t.startswith("h") for t in c["hill"]) and all(t.startswith("f") for t in c["noreward"])
    assert len(c["hill"]) == len(c["noreward"]) == 12


def test_the_cell_rule_refuses_when_it_cannot_be_applied():
    rows = []
    for i in range(30):   # every task is a hill, so there is no flat task to match
        rows += rows_for(f"h{i:02d}", 13, 2, [False], [True, True, False])
    with pytest.raises(SystemExit):
        cells(atlas(rows, KEYS_CURVE_N)["tasks"])
    with pytest.raises(SystemExit):
        cells(atlas(rows[: 13 * 10], KEYS_CURVE_N)["tasks"])


@needs_data
def test_stage1_analysis_on_fake_runs(tmp_path):
    """The analysis reads what curve_n.py writes (fake mode), keeps the sources apart and applies the primary rule."""
    import subprocess, sys
    from scripts.a30 import analyze_stage1
    runs = ROOT / "runs" / f"a30_fake_test_{tmp_path.name}"
    split = tmp_path / "split.json"
    ids = committed("scripts/a10/curve_arc1.json")["evolution_pool"][:6]
    split.write_text(json.dumps({"evolution_pool": ids}))
    try:
        for name, extra in (("curve10_arc1", ["--reps", "3"]),
                            ("confirm10_arc1", ["--reps", "10", "--arms", "half_all", "half_all_prc", "--skip-blind-grid"])):
            subprocess.run([sys.executable, "scripts/a12/curve_n.py", "--mode", "fake", "--agents", "10", "--seed", "7",
                            "--split", str(split), "--out", str(runs.relative_to(ROOT) / name)] + extra,
                           cwd=ROOT, check=True, capture_output=True)
        res = analyze_stage1.analyze(runs, draws=200)
        assert set(res["curve"]) == {"arc1"} and set(res["confirmation"]) == {"arc1"}
        assert res["curve"]["arc1"]["all"]["tasks"] == 6 and res["curve"]["arc1"]["all"]["pools"] == 18
        conf = res["confirmation"]["arc1"]
        assert conf["pools"] == 60 and set(conf["arms"]) == {"half_all", "half_all_prc", "half_all|everyone", "half_all_prc|everyone"}
        est = conf["arms"]["half_all_prc"]["premium_over_voting"]
        rows = load_rows(runs / "confirm10_arc1/rows.jsonl")
        assert est[0] == pytest.approx(sum(float(r["half_all_prc"]) - float(r["voting"]) for r in rows) / len(rows), abs=1e-4)
        assert est[1] <= est[0] <= est[2]
        assert res["primary"]["estimate"] == est and res["primary"]["met"] == (est[0] > 0 and est[1] > 0)
    finally:
        import shutil
        shutil.move(str(runs), str(tmp_path / "fake_runs")) if runs.exists() else None


def test_bootstrap_point_estimate_is_the_pooled_mean():
    from scripts.a30.analyze_stage1 import boot
    est = boot({"a": [1.0, 0.0, 1.0], "b": [0.0]}, draws=200)
    assert est[0] == 0.5 and est[1] <= 0.5 <= est[2]
    assert boot({}) is None


@needs_data
def test_size_comparison_on_fake_runs(tmp_path):
    """Amendment 4: the 25-agent premium minus the 10-agent premium, read from what curve_n.py writes at both sizes."""
    import subprocess, sys
    from scripts.a30 import analyze_stage1
    runs = ROOT / "runs" / f"a30_fake_sizes_{tmp_path.name}"
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"evolution_pool": committed("scripts/a10/curve_arc1.json")["evolution_pool"][:6]}))
    try:
        for name, agents in (("curve10_arc1", "10"), ("curve25_arc1", "25")):
            subprocess.run([sys.executable, "scripts/a12/curve_n.py", "--mode", "fake", "--agents", agents, "--seed", "7", "--reps", "3",
                            "--split", str(split), "--out", str(runs.relative_to(ROOT) / name)], cwd=ROOT, check=True, capture_output=True)
        res = analyze_stage1.compare_sizes(runs, draws=200)
        assert set(res) == {"arc1"} and res["arc1"]["all"]["tasks"] == 6
        arm = res["arc1"]["all"]["arms"]["half_all_prc"]
        small = load_rows(runs / "curve10_arc1/rows.jsonl"); large = load_rows(runs / "curve25_arc1/rows.jsonl")
        prem = lambda rows: sum(float(r["half_all_prc"]) - float(r["voting"]) for r in rows) / len(rows)  # noqa: E731
        assert arm["premium_small"] == pytest.approx(prem(small), abs=1e-4) and arm["premium_large"] == pytest.approx(prem(large), abs=1e-4)
        assert arm["change"][0] == pytest.approx(prem(large) - prem(small), abs=1e-4) and arm["change"][1] <= arm["change"][0] <= arm["change"][2]
    finally:
        import shutil
        shutil.move(str(runs), str(tmp_path / "fake_runs")) if runs.exists() else None


@needs_data
def test_confirmation_lists_from_proposal_records_equal_those_from_the_finished_rows(tmp_path):
    """Amendment 5: the confirmation rule reads only solo rates, so it can be applied from the curve's proposal records
    before the curve's later phases are back. Same numbers as from the finished rows."""
    import subprocess, sys
    from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
    from scripts.a30.cells import proposal_rows, solo_by_task
    data = ROOT / "data"
    if not data.exists():
        pytest.skip("needs the ARC data")
    runs = ROOT / "runs" / f"a30_fake_calls_{tmp_path.name}"
    split = tmp_path / "split.json"
    ids = committed("scripts/a10/curve_arc1.json")["evolution_pool"][:8]
    split.write_text(json.dumps({"evolution_pool": ids}))
    try:
        subprocess.run([sys.executable, "scripts/a12/curve_n.py", "--mode", "fake", "--agents", "10", "--seed", "7", "--reps", "3",
                        "--split", str(split), "--out", str(runs.relative_to(ROOT) / "curve10_arc1")], cwd=ROOT, check=True, capture_output=True)
        rows = load_rows(runs / "curve10_arc1/rows.jsonl"); calls = load_rows(runs / "curve10_arc1/calls.jsonl")
        truth = {t.problem_id: t.test_output for t in load_arc_tasks("evaluation")}
        rebuilt = proposal_rows(calls, truth)
        assert {(r["problem_id"], r["rep"]): r["k_all"] for r in rebuilt} == {(r["problem_id"], r["rep"]): r["k_all"] for r in rows}
        assert solo_by_task(rebuilt, KEYS_CURVE_N) == solo_by_task(rows, KEYS_CURVE_N)
        assert confirm_ids(rebuilt, KEYS_CURVE_N) == confirm_ids(rows, KEYS_CURVE_N)
        with pytest.raises(SystemExit):                       # a proposal missing: refuse
            proposal_rows([c for c in calls if not (c.get("phase") == "propose" and c["slot"] == 3 and c["rep"] == 0)], truth)
    finally:
        import shutil
        shutil.move(str(runs), str(tmp_path / "fake_runs")) if runs.exists() else None


def test_stage2_simulation_runs_on_lunas_cells_and_gives_a_sane_threshold():
    """scripts/a30/sim_stage2.py is A11's simulation with the atlas and cells as arguments. A short run on Luna's
    committed atlas and cells: the null threshold is positive and well below the effect at the measured premium."""
    from scripts.a30.sim_stage2 import simulate
    T = {t["problem_id"]: t for t in committed("docs/a10_data/a10_task_atlas.json")["arc1"]["tasks"] if "h_eb" in t}
    cells_ = {c: committed(f"scripts/a10/split_{c}12.json")["evolution_pool"] for c in ("hill", "noreward")}
    res = simulate(T, cells_, n=240)
    assert res["groups"] == 30 and res["seeds"] == 8 and res["min_positive"] == 5
    assert 0.05 < res["D"]["threshold"] < 0.25                       # A11's eight-seed threshold was 0.16
    assert res["D"]["power"]["premium x1"]["mean"] > res["D"]["threshold"] > res["D"]["null_mean"]
    assert res["D"]["power"]["premium x1"]["power"] >= res["D"]["power"]["premium x0.5"]["power"]


def test_the_cell_rule_with_cells_of_seven():
    """Amendment 7: the same rule with a smaller cell (the ARC-AGI-2 atlas has 15 tasks)."""
    rows = []
    for i in range(8):
        rows += rows_for(f"h{i}", 13, 2, [False], [True])
    for i in range(7):
        rows += rows_for(f"f{i}", 13, 2 + i % 3, [True, False], [True, False])
    a = atlas(rows, KEYS_CURVE_N)
    c = cells(a["tasks"], size=7)
    assert len(c["hill"]) == len(c["noreward"]) == 7 and not set(c["hill"]) & set(c["noreward"])
    assert all(t.startswith("h") for t in c["hill"]) and all(t.startswith("f") for t in c["noreward"])
    with pytest.raises(SystemExit):
        cells(a["tasks"], size=8)                              # 15 tasks cannot give two cells of 8


def test_the_committed_arc2_cells_follow_the_rule_on_the_committed_atlas():
    a = committed("docs/a30_data/task_atlas.json")["arc2"]["tasks"]
    c = cells(a, size=7)
    assert c["hill"] == sorted(committed("scripts/a30/split_arc2_hill7.json")["evolution_pool"])
    assert c["noreward"] == sorted(committed("scripts/a30/split_arc2_noreward7.json")["evolution_pool"])
    c1 = cells(committed("docs/a30_data/task_atlas.json")["arc1"]["tasks"])
    assert c1["hill"] == sorted(committed("scripts/a30/split_hill12.json")["evolution_pool"])
