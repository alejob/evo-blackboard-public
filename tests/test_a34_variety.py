"""A34: the within-task slope, the level table, the reweighting, and the board rebuild check."""
from __future__ import annotations
import random

import pytest

from scripts.a34.analyze_a34 import analyze, fe_slope, standardized
from scripts.a34.features import features


def test_the_slope_is_within_task_and_ignores_differences_between_tasks():
    rng = random.Random(1); rows = []
    for t in range(40):                      # tasks with more variety have a much higher payoff, but within a task variety does nothing
        base = t % 4 + 1
        for _ in range(60):
            x = base + rng.choice((0, 1))
            rows.append({"problem_id": f"t{t}", "x": x, "y": 0.2 * base + rng.gauss(0, 0.05)})
    s = fe_slope(rows, lambda r: r["x"], lambda r: r["y"], draws=400)
    assert abs(s["slope"]) < 0.02 and not s["supported"] and s["tasks"] == 40
    for r in rows:                           # now add a true within-task effect of 0.1 a level
        r["y"] += 0.1 * r["x"]
    s = fe_slope(rows, lambda r: r["x"], lambda r: r["y"], draws=400)
    assert s["slope"] == pytest.approx(0.1, abs=0.02) and s["supported"] and s["lo"] > 0.05


def test_no_variation_in_variety_gives_no_slope():
    rows = [{"problem_id": "a", "x": 2, "y": 1}, {"problem_id": "a", "x": 2, "y": 0}]
    assert fe_slope(rows, lambda r: r["x"], lambda r: r["y"], draws=50) is None


def test_reweighting_to_the_other_models_mix_of_levels():
    target = [{"problem_id": f"t{i}", "distinct5": k, "y": y} for i in range(10) for k, y in ((1, 0.0), (2, 1.0))]   # payoff 0 at level 1, 1 at level 2
    other = [{"problem_id": "o", "distinct5": 1}] + [{"problem_id": "o", "distinct5": 2}] * 3 + [{"problem_id": "o", "distinct5": 5}]
    s = standardized(target, other, lambda r: r["y"], draws=200)
    assert s["value"] == pytest.approx(0.75) and s["levels"] == [1, 2] and s["weight_covered"] == pytest.approx(0.8)   # level 5 is absent in the target


def make(model_slope_adv: float, n_tasks: int = 30, seed: int = 2) -> list[dict]:
    rng = random.Random(seed); rows = []
    for t in range(n_tasks):
        env = "Trap" if t % 2 else "Easy"
        for b in range(80):
            d = rng.choice((1, 1, 2, 3, 4, 5)); cons = d <= 3
            v = int(rng.random() < 0.3); bb = int(rng.random() < 0.3 + 0.08 * (d - 1))
            aa = int(rng.random() < 0.3 + 0.08 * (d - 1) + model_slope_adv * (d - 1)) if cons else bb
            rows.append({"problem_id": f"t{t}", "env": env, "consensus": cons, "distinct5": d, "distinct10": d + rng.choice((0, 1, 2)),
                         "right5": rng.choice((0, 1)), "V": v, "B": bb, "A": aa})
    return rows


def test_analysis_finds_a_planted_slope_and_its_absence():
    res = analyze({"luna": make(0.15), "haiku": make(0.0)}, draws=300)
    assert res["luna"]["H1_board_minus_voting"]["all"]["supported"] and res["haiku"]["H1_board_minus_voting"]["all"]["supported"]
    assert res["luna"]["H2_advocate_minus_board"]["all"]["supported"] and not res["haiku"]["H2_advocate_minus_board"]["all"]["supported"]
    assert res["luna"]["H2_advocate_minus_board"]["all"]["slope"] == pytest.approx(0.15, abs=0.05)
    assert set(res["luna"]["levels"]["Trap"]["advocate_minus_board"]) == {"1", "2", "3"}       # consensus boards have at most three different answers
    assert set(res["trap_at_the_other_models_variety"]) == {"board_minus_voting", "advocate_minus_board"}


def test_a_board_is_rebuilt_from_its_ids_and_a_mismatch_stops():
    R, W, W2 = [[1]], [[2]], [[3]]
    idx = {("t_00", "run", i): [(g, e)] for i, (g, e) in enumerate([(W, False), (W, False), (W, False), (R, True), (W2, False), (R, True), (R, True), (W, False), (W, False), (W, False)])}
    rec = {"env": "Trap", "seed": 1, "gen": 2, "board": 3, "problem_id": "t_00", "source": "arc1", "ids": [["run", i] for i in range(10)],
           "posted_exact": [False, False, False, True, False], "consensus": True, "lead_correct": False, "V": 0, "B": 1, "A": None}
    f = features(rec, idx)
    assert (f["distinct5"], f["distinct10"], f["lead_count"], f["right5"], f["right10"]) == (3, 3, 3, 1, 3)
    with pytest.raises(SystemExit, match="disagrees"):
        features({**rec, "V": 1}, idx)
    with pytest.raises(SystemExit, match="cannot rebuild"):
        features({**rec, "ids": [["other_run", 0]] + rec["ids"][1:]}, idx)
