"""A35 predictor on made-up data (no model calls, no real data)."""
import random

from scripts.a35 import reach_predictor as rp


def _synthetic(model_rates, tasks, n=400, seed=1):
    """Boards whose plain-board outcome follows planted rates in each composition cell."""
    rng = random.Random(seed); rows = []
    for t, (pv, ppost) in tasks.items():
        for _ in range(n):
            u = rng.random()
            if u < pv:
                V, right5 = 1, 3
            elif u < pv + ppost:
                V, right5 = 0, 1
            else:
                V, right5 = 0, 0
            key = "k_keep" if V else ("k_post" if right5 else "k_none")
            B = int(rng.random() < model_rates[key])
            rows.append({"problem_id": t, "env": "Trap", "V": V, "right5": right5, "consensus": False,
                         "lead_correct": bool(V), "B": B, "A": None})
    return rows


def test_constants_recover_planted_rates():
    rates = {"k_keep": 0.95, "k_post": 0.5, "k_none": 0.05}
    rows = _synthetic(rates, {"t1": (0.3, 0.3), "t2": (0.5, 0.2)}, n=4000)
    k = rp.constants(rows)
    for key, v in rates.items():
        assert abs(k[key]["rate"] - v) < 0.03


def test_prediction_matches_measured_with_own_constants():
    rates = {"k_keep": 0.9, "k_post": 0.55, "k_none": 0.02}
    rows = _synthetic(rates, {"a": (0.2, 0.4), "b": (0.6, 0.1), "c": (0.1, 0.1)}, n=3000)
    comp, k, meas = rp.composition(rows), rp.constants(rows), rp.measured(rows)
    for t in comp:
        assert abs(rp.predict_task(comp[t], k)["board_premium"] - meas[t]["board_premium"]) < 0.04


def test_transfer_detects_a_different_pickup():
    hi = _synthetic({"k_keep": 0.95, "k_post": 0.7, "k_none": 0.1}, {"a": (0.2, 0.5)}, n=4000, seed=2)
    lo = _synthetic({"k_keep": 0.95, "k_post": 0.2, "k_none": 0.0}, {"a": (0.2, 0.5)}, n=4000, seed=3)
    comp_lo = rp.composition(lo)
    pred_with_hi = rp.predict_task(comp_lo["a"], rp.constants(hi))["board_premium"]
    pred_with_lo = rp.predict_task(comp_lo["a"], rp.constants(lo))["board_premium"]
    assert pred_with_hi > pred_with_lo + 0.2


def test_bank_composition_extremes_and_plurality_ties():
    assert rp.plurality_index(["x", "y", "y", "x"]) == "x"
    assert rp.plurality_index([None, None]) is None
    all_right = {"t": [{"key": "r", "exact": True}] * 30}
    c = rp.composition_from_bank(all_right, draws=200)["t"]
    assert c["pV"] == 1.0 and c["pNone"] == 0.0
    rare = {"t": [{"key": "r", "exact": True}] + [{"key": "w", "exact": False}] * 39}
    c = rp.composition_from_bank(rare, draws=2000)["t"]
    assert c["pV"] == 0.0 and abs(c["pPost"] - 5 / 40) < 0.03 and c["pc_lead_wrong_posted"] > 0
