"""A46 post hoc (not registered): the critical-path time proxy and the cost comparison (synthetic data only)."""
from __future__ import annotations
import random

import pytest

from scripts.a40.analyze_a40 import clustered
from scripts.a46 import time_cost_posthoc as tc


def judge(pid, board, slot, tokens, failed=False, attempt=0, part="natural"):
    return {"role": "deep_judge", "part": part, "problem_id": pid, "board": board, "slot": slot, "attempt": attempt,
            "call_failed": failed, "prompt_tokens": 0 if failed else 100, "completion_tokens": 0 if failed else tokens}


def turn(pid, board, t, tokens, failed=False, attempt=0, part="natural"):
    return {"role": "seq_judge", "part": part, "problem_id": pid, "board": board, "turn": t, "attempt": attempt,
            "call_failed": failed, "prompt_tokens": 0 if failed else 100, "completion_tokens": 0 if failed else tokens}


def row(pid, board, judges, long, turns, g=True, c=True, prompt=(400, 1000), part="natural"):
    """judges: completion tokens of A43's judges that answered; turns: completion tokens of the turns that answered."""
    return {"model_set": "luna", "part": part, "problem_id": pid, "board": board, "deep_board_correct": g, "final_correct": c,
            "a41_long_completion": long, "completion_tokens": sum(turns), "prompt_tokens": prompt[1],
            "deep_tokens": {"prompt": prompt[0], "completion": sum(judges) + long}}


def test_group_waits_for_its_slowest_judge_and_the_conversation_for_every_turn():
    rows = [row("t", 0, [300, 900, 200, 400], 500, [1000, 200, 300])]
    a43 = [judge("t", 0, s, x) for s, x in zip((1, 2, 3, 4), (300, 900, 200, 400))]
    a46 = [turn("t", 0, k, x) for k, x in zip((1, 2, 3), (1000, 200, 300))]
    (r,) = tc.critical_paths(rows, a43, a46)
    assert r["group_path"] == 900 and r["conversation_path"] == 1500
    assert r["deep_judges_answered"] == 4 and r["turns_answered"] == 3


def test_failed_attempts_count_for_nothing_and_the_long_judge_can_be_the_slowest():
    rows = [row("t", 0, [300], 700, [400, 250])]
    a43 = [judge("t", 0, 1, 300), judge("t", 0, 2, 0, failed=True), judge("t", 0, 2, 0, failed=True, attempt=1)]
    a46 = [turn("t", 0, 1, 0, failed=True), turn("t", 0, 1, 400, attempt=1), turn("t", 0, 2, 250)]
    (r,) = tc.critical_paths(rows, a43, a46)
    assert r["group_path"] == 700 and r["conversation_path"] == 650
    assert r["deep_judges_answered"] == 1 and r["turns_answered"] == 2
    f = tc.failures(a43, a46, [r])
    assert f["a43_new_deep_judges"] == {"failed_records": 2, "failed_record_tokens": 0, "first_attempts_failed": 1,
                                        "recovered_on_retry": 0, "not_recovered": 1}
    assert f["a46_conversation_turns"]["recovered_on_retry"] == 1 and f["a46_conversation_turns"]["not_recovered"] == 0


def test_logs_that_do_not_add_up_to_the_row_are_refused():
    rows = [row("t", 0, [300], 500, [400])]
    with pytest.raises(ValueError):
        tc.critical_paths(rows, [judge("t", 0, 1, 300)], [turn("t", 0, 1, 399)])
    with pytest.raises(ValueError):
        tc.critical_paths(rows, [judge("t", 0, 1, 301)], [turn("t", 0, 1, 400)])


def test_ratio_is_a_ratio_of_means_with_clustereds_task_draws():
    rng = random.Random(3)
    rows = [{"problem_id": f"t{i % 7}", "a": rng.randint(1, 50), "b": rng.randint(1, 50)} for i in range(40)]
    out = tc.clustered_ratio(rows, lambda r: r["a"], lambda r: r["b"], 500)
    assert out["mean"] == round(sum(r["a"] for r in rows) / sum(r["b"] for r in rows), 4)
    # with a denominator of 1 per board the ratio of means is the mean, so it must reproduce `clustered` draw for draw
    same = tc.clustered_ratio(rows, lambda r: r["a"], lambda r: 1, 500)
    ref = clustered(rows, lambda r: r["a"], 500)
    assert same["mean"] == ref["mean"] and same["ci95"] == ref["ci95"]
    assert out["ci95"][0] <= out["mean"] <= out["ci95"][1]


def test_price_at_list_prices_in_cents():
    assert tc.price_cents(1_000_000, 0) == pytest.approx(10.0)
    assert tc.price_cents(0, 1_000_000) == pytest.approx(50.0)


def test_analyze_end_to_end_and_the_complete_boards_variant():
    rows, a43, a46 = [], [], []
    for i in range(6):
        pid = f"t{i}"
        for b in range(2):
            missing = i == 0 and b == 0                           # one board where two of A43's judges failed
            judges = [1000, 2000] if missing else [1000, 2000, 1500, 500]
            rows.append(row(pid, b, judges, 800, [3000, 1000], g=bool(i % 2), c=True))
            a43 += [judge(pid, b, s, x) for s, x in zip((1, 2, 3, 4), judges)]
            a43 += [judge(pid, b, s, 0, failed=True) for s in (3, 4)] if missing else []
            a46 += [turn(pid, b, 1, 3000), turn(pid, b, 2, 1000)]
    res = tc.analyze({"luna": (rows, a43, a46)}, 200)
    s = res["sets"]["luna_natural"]
    assert s["all_boards"]["boards"] == 12 and s["complete_boards"]["boards"] == 11
    w = s["all_boards"]["wait_proxy_tokens"]
    assert w["group_mean"] == 2000 and w["conversation_mean"] == 4000
    assert w["ratio_conversation_over_group"]["mean"] == 2.0 and w["share_conversation_longer"]["mean"] == 1.0
    assert s["all_boards"]["accuracy_group_minus_conversation"]["mean"] == -0.5
    assert res["failures"]["luna"]["by_part"]["natural"]["boards_by_new_deep_judges_answered"] == {"2": 1, "4": 11}
    out = s["all_boards"]["output_tokens_ratio_conversation_over_group"]["mean"]
    assert out == round(4000 * 12 / (5800 * 11 + 3800), 4)
