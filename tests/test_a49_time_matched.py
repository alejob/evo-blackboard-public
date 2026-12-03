"""A49: the board against the continuing conversation at the board's finish time."""
from __future__ import annotations

import json
import pathlib
import random
import threading
import time

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.group_structure import render_deliberator_prompt, render_proposer_prompt, select_visible
from scripts.a40.analyze_a40 import clustered
from scripts.a48 import end_to_end as ee
from scripts.a49 import analyze_a49 as an
from scripts.a49 import recompute_d as rc
from scripts.a49 import time_matched as tm
from scripts.group_structure_evolution import stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]
LOCAL = (ROOT / "data/arc_agi_2/evaluation").exists() and (ROOT / "data/arc_agi_1/evaluation").exists()


def task(pid: str) -> ArcTask:
    return ArcTask(task_id=pid, train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)


def scripted_send(seconds=None, answers=None, fail=None, log=None, tokens=500):
    """Sleeps a fixed time per call, keyed by the caller's thread name (S0..S4, D0..D4, C) or its first letter; `answers`
    maps a role (or "C<round>") to a grid; `fail(role, turn, k)` fails the k-th call of that role."""
    seconds = seconds or {}; answers = answers or {}
    lock = threading.Lock(); n: dict[str, int] = {}

    def send(tk, messages, seed, schema, effort):
        r = threading.current_thread().name; turn = 1 + sum(m["role"] == "assistant" for m in messages)
        with lock:
            n[r] = n.get(r, 0) + 1; k = n[r]
            if log is not None:
                log.append((r, turn, time.monotonic(), seed, [dict(m) for m in messages]))
        s = seconds.get(f"{r}{turn}", seconds.get(r, seconds.get(r[0], 0.02)))
        time.sleep(s)
        usage = {"prompt_tokens": 1000 * turn, "completion_tokens": tokens, "cost": 0.001}
        body = {"id": f"{r}{k}", "provider": "Fake", "usage": usage, "choices": [{"finish_reason": "stop", "message": {}}]}
        if fail and fail(r, turn, k):
            e = RuntimeError("boom"); e.a47_body = body; e.a47_api_attempts = 1
            raise e
        grid = answers.get(f"{r}{turn}", answers.get(r, answers.get(r[0], RIGHT)))
        text = json.dumps({"output": grid, "rationale": "r", "confidence": "high"})
        body["choices"][0]["message"] = {"content": text, "reasoning_details": [{"type": "reasoning.text", "text": "t"}]}
        return text, body, 1
    return send


def make_ctx(send, pids=("t_00",), salt="a49"):
    ctx = tm.Ctx(); ctx.ms, ctx.effort, ctx.salt = "luna", "medium", salt
    ctx.tasks = {p: task(p) for p in pids}; ctx.source = {p: "arc1" for p in pids}
    ctx.send = send; ctx.ledger = ee.Ledger(None, (0.1, 0.5))
    ctx.launches, ctx.calls, ctx.turns, ctx.lock = [], [], [], threading.Lock()
    return ctx


def pick(pid="t_00", pool=0, order=0):
    return {"problem_id": pid, "pool": pool, "order": order}


def arm(att, name):
    return [a for a in att if a["arm"] == name]


def test_launch_board_stages_and_the_conversation_stops_just_past_the_board():
    log: list = []
    ctx = make_ctx(scripted_send(seconds={"S": 0.06, "D": 0.06, "C": 0.025}, log=log))
    row = tm.run_pool(ctx, pick())
    att = ctx.ledger.log; t0 = ctx.launches[0]["t0_mono"]
    s, d, c = arm(att, "solver"), arm(att, "deliberator"), arm(att, "conversation")
    assert len(s) == 5 and len(d) == 5 and row["proposer_dispatch_skew"] < 0.05 and 0 <= row["c_offset"] < 0.05
    p_end = max(a["end_mono"] for a in s)
    assert min(a["dispatch_mono"] for a in d) >= p_end and row["d_start_after_proposers"][1] < 0.05
    tb = max(a["end_mono"] for a in d)
    assert row["T_B"] == pytest.approx(tb - t0) and 0.12 <= row["T_B"] < 0.2
    c.sort(key=lambda a: a["turn"])
    assert all(b["dispatch_mono"] >= a["end_mono"] for a, b in zip(c, c[1:]))
    assert c[-1]["end_mono"] > tb and all(a["end_mono"] <= tb for a in c[:-1]) and row["c_stopped"] == "past_board"
    assert row["c_rounds"] == len(c) >= 4 and row["c_tb_round"] == len(c) - 1 and row["c_tb_answered"]
    assert row["T_C_stop"] == pytest.approx(c[-1]["end_mono"] - t0)
    assert row["work_B"] == 5000 and row["work_C_by_TB"] == 500 * (len(c) - 1) and row["work_C_total"] == 500 * len(c)


def test_matched_round_scoring_uses_the_latest_round_ended_by_the_board():
    # C answers wrong in rounds 1-2 and right from round 3; the board ends after about 0.12 s; rounds take 0.05 s, so
    # round 2 (ends ~0.10) is the latest by T_B, and round 3 (~0.15) is past it: C at T_B is wrong, C final is right
    answers = {"C1": WRONG, "C2": WRONG, "C3": RIGHT, "C4": RIGHT}
    ctx = make_ctx(scripted_send(seconds={"S": 0.06, "D": 0.06, "C": 0.05}, answers=answers))
    row = tm.run_pool(ctx, pick())
    assert row["c_tb_round"] == 2 and row["c_tb_correct"] is False and row["c_final_correct"] is True and row["c_rounds"] == 3
    assert row["b_correct"] is True


def test_no_round_by_the_board_counts_as_no_answer_and_the_cap_is_16():
    ctx = make_ctx(scripted_send(seconds={"S": 0.02, "D": 0.02, "C": 0.2}))
    row = tm.run_pool(ctx, pick())
    assert row["c_rounds"] == 1 and row["c_stopped"] == "past_board" and not row["c_tb_answered"] and row["c_tb_round"] == 0
    assert row["c_tb_correct"] is False
    ctx = make_ctx(scripted_send(seconds={"S": 0.02, "D": 0.5, "C": 0.005}))
    row = tm.run_pool(ctx, pick())
    assert row["c_rounds"] == 16 and row["c_stopped"] == "cap" and row["c_tb_round"] == 16


def test_a_failed_round_ends_the_conversation_and_a_failed_proposer_is_retried_before_the_deliberators_start():
    ctx = make_ctx(scripted_send(seconds={"S": 0.03, "D": 0.3, "C": 0.01}, fail=lambda r, t, k: (r == "C" and t == 3) or (r == "S1" and k == 1)))
    row = tm.run_pool(ctx, pick())
    att = ctx.ledger.log
    assert row["c_stopped"] == "failed" and row["c_rounds"] == 2 and row["retried"]["conversation"] == 1 and row["c_tb_round"] == 2
    retry = [a for a in arm(att, "solver") if a["slot"] == 1 and a["attempt"] == 1][0]
    assert min(a["dispatch_mono"] for a in arm(att, "deliberator")) >= retry["end_mono"] and row["failed_after_retry"]["solver"] == 0


def test_prompts_and_salted_seeds():
    log: list = []
    ctx = make_ctx(scripted_send(seconds={"S": 0.02, "D": 0.1, "C": 0.01}, log=log, answers={"S": WRONG}))
    tm.run_pool(ctx, pick("t_00", 2))
    t = task("t_00")
    assert all(m == [{"role": "user", "content": render_proposer_prompt(t)}] for r, _, _, _, m in log if r[0] == "S")
    posted = [{"slot": i, "grid": WRONG, "rationale": "r", "confidence": "high"} for i in range(5)]
    want = sorted(render_deliberator_prompt(t, select_visible(posted, ee.STRUCTURE, random.Random(stable_seed("a49", "vis", "luna", "t_00", 2, k))), ee.STRUCTURE)
                  for k in range(5))
    assert sorted(m[0]["content"] for r, _, _, _, m in log if r[0] == "D") == want
    c3 = [m for r, turn, _, _, m in log if r == "C" and turn == 3][0]
    assert c3[0] == {"role": "user", "content": render_proposer_prompt(t)} and c3[1]["reasoning_details"] and c3[2] == {"role": "user", "content": ee.CONTINUE}
    seeds = {r: s for r, _, _, s, _ in log if r != "C"}
    assert all(seeds[f"S{j}"] == stable_seed("a49", "cal", "luna", "t_00", 2, j) for j in range(5))
    assert all(seeds[f"D{k}"] == stable_seed("a49", "del", "luna", "t_00", 2, k) for k in range(5))
    cs = [s for r, turn, _, s, _ in sorted((x for x in log if x[0] == "C"), key=lambda x: x[1])]
    assert cs == [stable_seed("a49", "seq", "luna", "t_00", 2, n) for n in range(1, len(cs) + 1)]
    assert tm.MAX_ROUNDS == 16 and tm.FAIL_LIMIT == 0.05 and ee.EFFORT == "medium" and ee.MAX_TOKENS == 32768


def test_registered_task_lists_are_redrawn_exactly():
    reg = json.loads((ROOT / "docs/a49_data/tasks.json").read_text())
    hill = tm.hill_tasks()
    for ms in ("luna", "haiku"):
        e = tm.eligible(ms)
        assert e["chosen"] == reg[ms]["chosen"] and tm.pool_list(ms, list(e["chosen"])) == reg[ms]["pool_order"]
        assert not set(e["chosen"]) & hill and all(0.05 <= v["solo"] <= 0.5 for v in e["chosen"].values())
    assert len(reg["luna"]["chosen"]) == 20 and len(reg["luna"]["band_home"]) == 37
    assert len(reg["haiku"]["band_home"]) == 15 and len(reg["haiku"]["eligible_home"]) == 8 and len(reg["haiku"]["chosen"]) == 16
    assert len(reg["haiku"]["eligible_arc1"]) == 9 and len(reg["haiku"]["sampled_arc1"]) == 8
    a38 = json.loads((ROOT / "docs/a38_data/intervals.json").read_text())   # A38's middle band, the same definition
    assert a38["luna_10"]["middle_band"]["arc1_both"]["tasks"] == 37 and a38["haiku_10"]["middle_band"]["arc2"]["tasks"] == 15
    assert a38["haiku_10"]["middle_band"]["arc1_both"]["tasks"] == len(tm.middle_band("haiku", "arc1"))


def test_pools_are_nested():
    order = tm.pool_list("haiku", [f"p{i}_00" for i in range(16)])
    assert len(order) == 128 and order == tm.pool_list("haiku", [f"p{i}_00" for i in reversed(range(16))])
    five = tm.select(order, 5, None)
    assert len(five) == 80 and all(p["pool"] < 5 for p in five) and tm.select(order, 5, 2) == order[:2]


def synthetic_rows(seed=4):
    rng = random.Random(seed); rows = []
    for t in range(8):
        for p in range(4):
            rows.append({"problem_id": f"p{t}", "b_correct": rng.random() < 0.7, "c_tb_correct": rng.random() < 0.4,
                         "c_tb_answered": rng.random() < 0.9})
    return rows


def test_d_and_its_bootstrap():
    rows = synthetic_rows()
    d = clustered(rows, an.d_of, 4000)
    assert d["mean"] == pytest.approx(sum(int(r["b_correct"]) - int(r["c_tb_correct"]) for r in rows) / len(rows), abs=1e-4)
    assert d["ci95"][0] <= d["mean"] <= d["ci95"][1]
    assert an.reading_d([0.1, 0.3]).startswith("board ahead") and an.reading_d([-0.3, -0.1]).startswith("conversation ahead")
    assert an.reading_d([-0.1, 0.2]) == "not distinguished"
    r = {"c_round_correct": [False, True, False]}
    assert [an.answer_by_round(r, k) for k in (1, 2, 3, 5)] == [False, True, False, False] and an.answer_by_round({"c_round_correct": []}, 1) is False


def test_analysis_and_the_separate_recompute_agree(tmp_path):
    answers = {"C1": WRONG, "C2": RIGHT}
    ctx = make_ctx(scripted_send(seconds={"S": 0.03, "D": 0.03, "C": 0.025}, answers=answers), pids=tuple(f"t{i}_00" for i in range(4)))
    rows = [tm.run_pool(ctx, pick(p, b, 3 * i + b)) for i, p in enumerate(ctx.tasks) for b in range(3)]
    ctx.picks = [None] * len(rows); ctx.mode = "fake"; ctx.concurrency = 1
    ctx.transport = ee.transport_for("luna"); ctx.price = (0.1, 0.5)
    summ = tm.summarize(ctx, rows, [], None, time.time())
    for name, recs in (("rows", rows), ("attempts", ctx.ledger.log), ("launches", ctx.launches), ("calls_partial", ctx.calls)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (tmp_path / "summary.json").write_text(json.dumps(summ))
    res = an.one(tmp_path, 300)
    assert res["pools"] == 12 and res["primary"]["accuracy"]["board"] == 1.0
    p = rc.pools(*[[json.loads(x) for x in (tmp_path / f"{n}.jsonl").read_text().splitlines()] for n in ("launches", "attempts", "calls_partial")])
    d = sum(int(v["board"]) - int(v["c_tb"]) for v in p.values()) / len(p)
    assert round(d, 4) == res["primary"]["D"]["mean"]
    r = sum(v["stop"] for v in p.values()) / sum(v["T_B"] for v in p.values())
    assert round(r, 4) == res["secondary"]["R_CB_at_board_finish"]["mean"] and r > 1
    assert res["secondary"]["C_curve"][0]["round"] == 1 and res["secondary"]["C_curve"][0]["acc_carried_all_pools"] == 0.0


@pytest.mark.skipif(not LOCAL, reason="needs the ARC data, which is not in the repository")
def test_fake_run_end_to_end_with_the_ceiling(tmp_path):
    out = tmp_path / "fake"
    tm.main(["--mode", "fake", "--model-set", "haiku", "--pools-per-task", "3", "--concurrency", "2", "--ceiling", "0.06",
             "--pool-allowance", "0.01", "--fake-scale", "1e-7", "--out", str(out)])
    summ = json.loads((out / "summary.json").read_text())
    assert summ["why_stopped"] == "ceiling" and 0 < summ["pools_run"] < 48 and summ["pools_skipped"] == 48 - summ["pools_run"]
    assert set(tm.load_tasks(tm.registered("haiku")["chosen"])) == set(tm.registered("haiku")["chosen"])
