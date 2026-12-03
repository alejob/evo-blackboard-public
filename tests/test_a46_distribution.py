"""A46 post hoc: concentration of success across tasks, and the task bootstrap (synthetic data only)."""
from __future__ import annotations
import random

import pytest

from scripts.a40.analyze_a40 import SEED, clustered
from scripts.a46 import distribution_posthoc as dp


def rows_for(spec: dict[str, list[tuple]], model="luna", part="natural") -> list[dict]:
    """spec: task -> list of (G, C, L, T1) outcomes, one tuple per board."""
    out = []
    for t, boards in spec.items():
        for i, (g, c, l, t1) in enumerate(boards):
            out.append({"model_set": model, "part": part, "problem_id": t, "board": i, "deep_board_correct": g,
                        "final_correct": c, "long_correct": l, "turn1_correct": t1})
    return out


def test_all_or_nothing_is_one():
    c, degen = dp.concentration([1.0, 0.0, 1.0, 0.0, 0.0])
    assert c == pytest.approx(1.0) and not degen


def test_identical_rate_on_every_task_is_zero():
    c, _ = dp.concentration([0.6] * 7)
    assert c == pytest.approx(0.0)


def test_equals_between_task_variance_share():
    ps = [0.1, 0.5, 0.9, 1.0, 0.3]
    pbar = sum(ps) / len(ps)
    var = sum((p - pbar) ** 2 for p in ps) / len(ps)
    c, _ = dp.concentration(ps)
    assert c == pytest.approx(var / (pbar * (1 - pbar)))
    assert 0 <= c <= 1


def test_degenerate_mean_is_one_by_convention():
    assert dp.concentration([1.0, 1.0]) == (1.0, True)
    assert dp.concentration([0.0, 0.0, 0.0]) == (1.0, True)


def test_corrected_removes_the_finite_board_floor():
    # identical p on every task: the corrected within-task variance exceeds the total by n/(n-1)
    c, _ = dp.concentration([0.5] * 4, [3] * 4, corrected=True)
    assert c == pytest.approx(1 - 3 / 2)
    c1, _ = dp.concentration([1.0, 0.0], [10, 10], corrected=True)
    assert c1 == pytest.approx(1.0)


def test_task_bootstrap_draws_the_same_tasks_as_clustered():
    rng = random.Random(7)
    spec = {f"t{i:02d}": [(rng.random() < 0.7, rng.random() < 0.6, rng.random() < 0.5, rng.random() < 0.5) for _ in range(5)]
            for i in range(12)}
    rows = rows_for(spec)
    groups = {}
    for r in rows:
        groups.setdefault(r["problem_id"], []).append(r)
    by_task = {t: dp.summarize_task(v) for t, v in groups.items()}
    stat = lambda tasks: {"d": (sum(t["s"]["G"] for t in tasks) - sum(t["s"]["C"] for t in tasks)) / sum(t["n"] for t in tasks)}  # noqa: E731
    mine = dp.task_bootstrap(by_task, stat, 2000)["d"]
    ref = clustered(rows, lambda r: r["deep_board_correct"] - r["final_correct"], 2000)
    assert round(mine["est"], 4) == ref["mean"]
    assert [round(x, 4) for x in mine["ci95"]] == ref["ci95"]


def test_task_bootstrap_constant_statistic():
    by_task = {f"t{i}": {"n": 2, "s": {"G": 1}} for i in range(5)}
    out = dp.task_bootstrap(by_task, lambda ts: {"k": 3.0}, 200, SEED)
    assert out["k"] == {"est": 3.0, "ci95": [3.0, 3.0]}


def test_analyze_end_to_end_and_oracle_gain():
    # G all-or-nothing by task; C the same average spread evenly; L always wrong on half the tasks
    spec = {}
    for i in range(10):
        g = i % 2 == 0
        spec[f"t{i}"] = [(g, j < 2, g, j < 2) for j in range(4)]
    res = dp.analyze(rows_for(spec), 500)
    s = res["sets"]["luna_natural"]
    assert s["arms"]["G"]["concentration"]["est"] == pytest.approx(1.0)
    assert s["arms"]["C"]["concentration"]["est"] == pytest.approx(0.0)
    assert s["arms"]["G"]["accuracy"]["est"] == s["arms"]["C"]["accuracy"]["est"] == 0.5
    assert s["arm_counts"]["G"] == {"tasks_all_solved": 5, "tasks_never_solved": 5}
    assert s["differences"]["G-C"]["concentration"]["est"] == pytest.approx(1.0)
    gc = s["complementarity"]["G,C"]
    assert gc["boards"] == {"both": 10, "G_only": 10, "C_only": 10, "neither": 10}
    assert gc["either"]["est"] == 0.75 and gc["oracle_gain"]["est"] == 0.25
    gl = s["complementarity"]["G,L"]
    assert gl["oracle_gain"]["est"] == 0.0 and gl["oracle_gain"]["ci95"][0] >= 0
    assert s["degenerate_resamples"]["G"] >= 0


def test_readings():
    assert dp.primary_reading({"a": "above 0", "b": "above 0"}).startswith("the group is steadier")
    assert dp.primary_reading({"a": "spans 0", "b": "spans 0"}).startswith("no distributional advantage")
    assert dp.primary_reading({"a": "below 0", "b": "below 0"}).startswith("no distributional advantage")
    assert dp.primary_reading({"a": "above 0", "b": "spans 0"}).startswith("mixed")
    assert dp.primary_reading({"a": "spans 0", "b": "below 0"}).startswith("mixed")
    up = {"est": 0.1, "ci95": [0.02, 0.2]}; flat = {"est": 0.1, "ci95": [-0.02, 0.2]}; down = {"est": -0.1, "ci95": [-0.2, 0.02]}
    assert dp.prediction_outcome({"a": up, "b": up}).startswith("held")
    assert dp.prediction_outcome({"a": up, "b": flat}).startswith("direction as predicted")
    assert dp.prediction_outcome({"a": up, "b": down}) == "not supported"
