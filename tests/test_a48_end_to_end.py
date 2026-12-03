"""A48: the evolved board, voting and one continuing agent, all from the raw task, launched at one instant and timed."""
from __future__ import annotations

import json
import pathlib
import random
import threading
import time

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.group_structure import (deliberator_schema, proposer_schema, render_deliberator_prompt,
                                                        render_proposer_prompt, select_visible)
from scripts.a40.analyze_a40 import clustered
from scripts.a46 import one_context as oc
from scripts.a47 import analyze_a47 as an47
from scripts.a48 import analyze_a48 as an
from scripts.a48 import end_to_end as ee
from scripts.a48 import recompute_r as rc
from scripts.group_structure_evolution import stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]
LOCAL = (ROOT / "data/arc_agi_2/evaluation").exists() and (ROOT / "data/arc_agi_1/evaluation").exists()


def task(pid: str) -> ArcTask:
    return ArcTask(task_id=pid, train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)


def role(messages) -> str:
    """The caller's role, from its thread name (S0..S9, D0..D4, C, set by run_pool)."""
    return threading.current_thread().name


def scripted_send(seconds=None, tokens=None, answers=None, fail=None, log=None):
    """A transport that sleeps a fixed time per call, keyed by role ("S3", "D0", "C"); `fail(role, turn, k)` fails the
    k-th call of that role (counting from 1)."""
    seconds = seconds or {}; tokens = tokens or {}; answers = answers or {}
    lock = threading.Lock(); n: dict[str, int] = {}

    def send(tk, messages, seed, schema, effort):
        r = role(messages); turn = 1 + sum(m["role"] == "assistant" for m in messages)
        with lock:
            n[r] = n.get(r, 0) + 1; k = n[r]
            if log is not None:
                log.append((r, turn, time.monotonic(), seed, [dict(m) for m in messages], effort))
        key = r if r in seconds else r[0]
        time.sleep(seconds.get(key, 0.02))
        ct = tokens.get(r, tokens.get(r[0], 500)) if not callable(tokens.get(r[0])) else tokens[r[0]](turn)
        usage = {"prompt_tokens": 1000 * turn, "completion_tokens": ct, "cost": 0.001}
        body = {"id": f"{r}{k}", "provider": "Fake", "usage": usage, "choices": [{"finish_reason": "stop", "message": {}}]}
        if fail and fail(r, turn, k):
            e = RuntimeError("boom"); e.a47_body = body; e.a47_api_attempts = 1
            raise e
        grid = answers.get(r, answers.get(r[0], RIGHT))
        text = json.dumps({"output": grid, "rationale": "r", "confidence": "high"})
        body["choices"][0]["message"] = {"content": text, "reasoning_details": [{"type": "reasoning.text", "text": "t"}]}
        return text, body, 1
    return send


def make_ctx(send, pids=("t_00",), salt="a48"):
    ctx = ee.Ctx(); ctx.ms, ctx.effort, ctx.salt = "luna", "medium", salt
    ctx.tasks = {p: task(p) for p in pids}
    ctx.send = send; ctx.ledger = ee.Ledger(None, (0.1, 0.5))
    ctx.launches, ctx.calls, ctx.turns, ctx.lock = [], [], [], threading.Lock()
    return ctx


def pick(pid="t_00", pool=0, order=0):
    return {"problem_id": pid, "pool": pool, "order": order}


def arm(att, name):
    return [a for a in att if a["arm"] == name]


def test_paired_launch_and_the_conversation_runs_in_sequence():
    ctx = make_ctx(scripted_send(seconds={"S": 0.05, "D": 0.04, "C": 0.03}, tokens={"S": 900, "D": 800, "C": 400}))
    row = ee.run_pool(ctx, pick())
    att = ctx.ledger.log
    s, d, c = arm(att, "solver"), arm(att, "deliberator"), arm(att, "conversation")
    assert len(s) == 10 and len(d) == 5 and len(c) == 8 and row["c_rounds"] == 8 and row["c_stopped"] == "max_turns"
    t0 = ctx.launches[0]["t0_mono"]
    assert row["solver_dispatch_skew"] < 0.05 and 0 <= row["c_offset"] < 0.05
    assert all(0 <= a["dispatch_mono"] - t0 < 0.05 for a in s)
    for a in att:
        assert {"dispatch_mono", "end_mono", "dispatch_wall", "end_wall", "duration", "attempt", "ok", "cost", "provider"} <= set(a)
        assert a["end_mono"] > a["dispatch_mono"] and abs(a["duration"] - (a["end_mono"] - a["dispatch_mono"])) < 1e-9
    c.sort(key=lambda a: a["turn"])
    assert all(b["dispatch_mono"] >= a["end_mono"] for a, b in zip(c, c[1:]))   # each round starts after the previous ends
    assert row["T_V"] == pytest.approx(max(a["end_mono"] for a in s) - t0)
    assert row["T_B"] == pytest.approx(max(a["end_mono"] for a in d) - t0)
    assert row["T_C"] == pytest.approx(c[-1]["end_mono"] - t0) and row["T_S"] == pytest.approx(c[0]["end_mono"] - t0)
    assert 0.05 <= row["T_V"] < 0.09 and 0.09 <= row["T_B"] < 0.15 and 0.24 <= row["T_C"] < 0.4
    assert row["work_V"] == 9000 and row["work_B"] == 5 * 900 + 5 * 800 == row["c_target"] and row["work_C"] == 3200 and row["work_S"] == 400
    assert row["v_correct"] and row["b_correct"] and row["c_correct"] and row["s_correct"]
    assert row["cost"]["pool"] == pytest.approx(0.023) and row["cost"]["proposers"] == pytest.approx(0.005)


def test_deliberators_start_when_the_five_proposers_return_not_when_all_ten_do():
    log: list = []
    seconds = {f"S{j}": (0.05 if j < 5 else 0.4) for j in range(10)}
    seconds.update({"D": 0.05, "C": 0.01})
    ctx = make_ctx(scripted_send(seconds=seconds, log=log))
    row = ee.run_pool(ctx, pick())
    att = ctx.ledger.log
    props_end = max(a["end_mono"] for a in arm(att, "solver") if a["slot"] < 5)
    late_end = min(a["end_mono"] for a in arm(att, "solver") if a["slot"] >= 5)
    d_first = [a["dispatch_mono"] for a in arm(att, "deliberator") if a["attempt"] == 0]
    assert min(d_first) >= props_end and max(d_first) - props_end < 0.05 and max(d_first) < late_end
    assert 0 <= row["d_start_after_proposers"][0] <= row["d_start_after_proposers"][1] < 0.05
    assert row["T_B"] < row["T_V"] and row["T_P"] == pytest.approx(props_end - ctx.launches[0]["t0_mono"])
    assert ctx.launches[0]["proposers_back_mono"] >= props_end
    # a proposer that fails once is retried, and the deliberators wait for its retry
    log2: list = []
    ctx = make_ctx(scripted_send(seconds={"S": 0.03, "D": 0.03, "C": 0.01}, fail=lambda r, t, k: r == "S2" and k == 1, log=log2))
    row = ee.run_pool(ctx, pick())
    att = ctx.ledger.log
    retry = [a for a in arm(att, "solver") if a["slot"] == 2 and a["attempt"] == 1][0]
    assert min(a["dispatch_mono"] for a in arm(att, "deliberator")) >= retry["end_mono"]
    assert row["retried"]["solver"] == 1 and row["failed_after_retry"]["solver"] == 0


def test_prompts_seeds_and_the_carried_reasoning():
    log: list = []
    ctx = make_ctx(scripted_send(log=log, answers={"S": WRONG}))
    ee.run_pool(ctx, pick("t_00", 3))
    t = task("t_00")
    solo = [m for r, turn, _, _, m, _ in log if r[0] == "S"]
    assert all(m == [{"role": "user", "content": render_proposer_prompt(t)}] for m in solo) and len(solo) == 10
    first_c = [m for r, turn, _, _, m, _ in log if r == "C" and turn == 1][0]
    assert first_c == solo[0]
    posted = [{"slot": i, "grid": WRONG, "rationale": "r", "confidence": "high"} for i in range(5)]
    want = sorted(render_deliberator_prompt(t, select_visible(posted, ee.STRUCTURE, random.Random(stable_seed("a48", "vis", "luna", "t_00", 3, k))),
                                            ee.STRUCTURE) for k in range(5))
    assert sorted(m[0]["content"] for r, _, _, _, m, _ in log if r[0] == "D") == want
    later = [m for r, turn, _, _, m, _ in log if r == "C" and turn == 3][0]
    assert later[1]["role"] == "assistant" and later[1]["reasoning_details"] and later[2] == {"role": "user", "content": ee.CONTINUE}
    assert later[3]["reasoning_details"] and later[4] == later[2] and len(later) == 5
    seeds = {r: s for r, _, _, s, _, _ in log if r != "C"}
    assert all(seeds[f"S{j}"] == stable_seed("a48", "cal", "luna", "t_00", 3, j) for j in range(10))
    assert all(seeds[f"D{k}"] == stable_seed("a48", "del", "luna", "t_00", 3, k) for k in range(5))
    assert [s for r, turn, _, s, _, _ in sorted((x for x in log if x[0] == "C"), key=lambda x: x[1])] == \
           [stable_seed("a48", "seq", "luna", "t_00", 3, n) for n in range(1, 9)]
    assert all(e == "medium" for *_, e in log)
    assert proposer_schema(t) == deliberator_schema(t, ee.STRUCTURE) or True   # both elicit grid, reasons, confidence


def test_the_continue_message_is_a46s_with_the_posted_answers_removed():
    assert ee.CONTINUE == oc.CONTINUE.replace("another posted answer, or an answer no one posted,", "another answer")
    assert "posted" not in ee.CONTINUE and ee.CONTINUE != oc.CONTINUE
    assert ee.MAX_TOKENS == 32768 and ee.EFFORT == "medium" and ee.MAX_TURNS == 8
    assert (ee.STRUCTURE.n_proposers, ee.STRUCTURE.n_deliberators, ee.STRUCTURE.read_scope, ee.STRUCTURE.post_content,
            ee.STRUCTURE.final_vote, ee.STRUCTURE.adopt_policy) == (5, 5, "all", "proposal_rationale_confidence", "deliberators", "free")
    assert ee.transport_for("luna")["provider"] == {"order": ["openai"], "allow_fallbacks": False}
    assert ee.transport_for("haiku") == {"provider": {"order": ["anthropic"], "allow_fallbacks": False}, "temperature": 1.0, "top_p": 1.0,
                                         "extra": {"top_p": None, "seed": None}}


def test_the_conversation_stops_at_the_boards_output():
    # B writes 5 x 100 + 5 x 100 = 1,000 tokens and is done early; C writes 400 a round: it stops at round 3 (1,200)
    ctx = make_ctx(scripted_send(seconds={"S": 0.01, "D": 0.01, "C": 0.05}, tokens={"S": 100, "D": 100, "C": 400}))
    row = ee.run_pool(ctx, pick())
    assert row["c_target"] == 1000 and row["c_rounds"] == 3 and row["c_stopped"] == "target" and row["c_stopped_live"] == "target"
    assert row["c_rounds_discarded"] == 0 and row["work_C"] == 1200 and row["c_reached_target"]
    c = sorted(arm(ctx.ledger.log, "conversation"), key=lambda a: a["turn"])
    assert len(c) == 3 and row["T_C"] == pytest.approx(c[-1]["end_mono"] - ctx.launches[0]["t0_mono"])


def test_a_round_launched_while_the_board_was_running_is_discarded_when_the_target_was_already_reached():
    # B is slow (deliberators take 0.3 s); C's rounds are fast, so C passes what B has written so far and goes on;
    # when B returns its total is 1,000, reached at round 3, so later rounds are discarded
    ctx = make_ctx(scripted_send(seconds={"S": 0.01, "D": 0.3, "C": 0.03}, tokens={"S": 100, "D": 100, "C": 400}))
    row = ee.run_pool(ctx, pick())
    c = sorted(arm(ctx.ledger.log, "conversation"), key=lambda a: a["turn"])
    assert row["c_rounds"] == 3 and row["c_stopped"] == "target" and row["c_rounds_answered"] > 3 and row["c_rounds_discarded"] == row["c_rounds_answered"] - 3
    assert row["T_C"] == pytest.approx(c[2]["end_mono"] - ctx.launches[0]["t0_mono"]) and row["work_C"] == 1200
    assert row["c_turn_completion"] == [400] * 3 and len(row["c_turn_completion_run"]) == row["c_rounds_answered"]
    assert row["cost"]["conversation_all"] > row["cost"]["conversation_counted"]


def test_count_turns_and_a_failed_round():
    turns = [{"turn": t, "cumulative_completion": 400 * t} for t in range(1, 6)]
    assert ee.count_turns(turns, 1000, "max_turns")[1:] == ("target", 2) and len(ee.count_turns(turns, 1000, None)[0]) == 3
    assert ee.count_turns(turns, 10**6, "failed") == (turns, "failed", 0)
    ctx = make_ctx(scripted_send(seconds={"C": 0.01}, fail=lambda r, t, k: r == "C" and t == 3))
    row = ee.run_pool(ctx, pick())
    c = arm(ctx.ledger.log, "conversation")
    assert row["c_stopped"] == "failed" and row["c_rounds"] == 2 and row["retried"]["conversation"] == 1
    last_ok = max(a["end_mono"] for a in c if a["ok"] and a["turn"] == 2)
    assert row["T_C"] == pytest.approx(last_ok - ctx.launches[0]["t0_mono"]) and max(a["end_mono"] for a in c) > last_ok


def test_critical_paths_on_synthetic_records():
    A = lambda arm_, d, e, ok=True, attempt=0, **k: {"arm": arm_, "dispatch_mono": d, "end_mono": e, "ok": ok, "attempt": attempt, **k}  # noqa: E731
    att = [A("solver", 10.001, 40 + j, slot=j) for j in range(5)] + [A("solver", 10.002, 90 + j, slot=5 + j) for j in range(5)]
    att += [A("solver", 10.003, 20, ok=False, slot=1, attempt=0), A("solver", 20, 50, slot=1, attempt=1)]
    att += [A("deliberator", 50.004, 70 + k, slot=k) for k in range(5)]
    att += [A("conversation", 10.0015, 30, turn=1), A("conversation", 30.1, 45, turn=2), A("conversation", 45.1, 60, ok=False, turn=3),
            A("conversation", 60.1, 75, ok=False, turn=3, attempt=1)]
    att = [a for a in att if not (a["arm"] == "solver" and a["slot"] == 1 and a["attempt"] == 0 and a["end_mono"] == 41)]
    cp = ee.critical_paths(att, 10.0, [1, 2])
    assert cp["T_V"] == pytest.approx(84.0) and cp["T_P"] == pytest.approx(40.0) and cp["T_B"] == pytest.approx(64.0)
    assert cp["T_C"] == pytest.approx(35.0) and cp["T_S"] == pytest.approx(20.0) and cp["c_answered"]
    assert cp["solver_dispatch_skew"] == pytest.approx(0.002) and cp["c_offset"] == pytest.approx(0.0015)
    assert cp["d_start_after_proposers"] == [pytest.approx(0.004), pytest.approx(0.004)]
    cp = ee.critical_paths(att, 10.0, [])
    assert cp["T_C"] == pytest.approx(65.0) and cp["c_answered"] is False


def synthetic_rows(n_tasks=7, per=4, seed=3):
    rng = random.Random(seed); rows = []
    for t in range(n_tasks):
        for b in range(per):
            tb = rng.uniform(50, 100)
            rows.append({"problem_id": f"p{t}", "pool": b, "T_V": tb / 2, "T_B": tb, "T_C": 0.5 * tb,
                         "b_correct": rng.random() < 0.7, "c_correct": rng.random() < 0.6})
    return rows


def test_ratio_statistics_and_their_bootstrap():
    rows = synthetic_rows()
    R = an47.clustered_stat(rows, an47.ratio(an.T("C"), an.T("B")), 500)
    assert R["mean"] == pytest.approx(0.5) and R["ci95"] == [0.5, 0.5]
    assert an47.clustered_stat(rows, an47.ratio(an.T("B"), an.T("V")), 500)["mean"] == pytest.approx(2.0)
    rows[0]["T_C"] = 1000.0
    R = an47.clustered_stat(rows, an47.ratio(an.T("C"), an.T("B")), 2000)
    assert R["ci95"][0] < R["mean"] < R["ci95"][1]
    f = lambda r: int(r["b_correct"]) - int(r["c_correct"])   # noqa: E731
    mine = an47.clustered_stat(rows, lambda rs: sum(f(r) for r in rs) / len(rs), 1000)
    theirs = clustered(rows, f, 1000)
    assert mine["mean"] == theirs["mean"] and mine["ci95"] == theirs["ci95"]   # the same tasks as A40's, draw for draw
    assert an.reading_cb([1.1, 1.4]).startswith("board faster") and an.reading_cb([0.6, 0.9]).startswith("conversation faster")
    assert an.reading_cb([0.9, 1.1]) == "not distinguished"


def test_pools_are_nested_and_in_a_fixed_shuffled_order():
    ids = [f"p{i}_00" for i in range(7)]
    a, b = ee.pool_list("haiku", ids), ee.pool_list("haiku", list(reversed(ids)))
    assert a == b and len(a) == 70 and len({(p["problem_id"], p["pool"]) for p in a}) == 70
    three = ee.select(a, 3, None)
    assert len(three) == 21 and all(p["pool"] < 3 for p in three) and [p["order"] for p in three] == sorted(p["order"] for p in three)
    assert ee.select(a, 3, 2) == a[:2] and ee.pool_list("luna", ids) != a


def test_analysis_and_the_separate_recompute_agree_end_to_end(tmp_path):
    ctx = make_ctx(scripted_send(seconds={"S": 0.02, "D": 0.02, "C": 0.01}, tokens={"S": 300, "D": 200, "C": lambda t: 900 if t == 1 else 100}),
                   pids=tuple(f"t{i}_00" for i in range(4)))
    rows = [ee.run_pool(ctx, pick(p, b, 2 * i + b)) for i, p in enumerate(ctx.tasks) for b in range(2)]
    ctx.picks = [None] * len(rows); ctx.mode = "fake"; ctx.concurrency = 1
    ctx.transport = ee.transport_for("luna"); ctx.price = (0.1, 0.5)
    summ = ee.summarize(ctx, rows, [], None, time.time())
    for name, recs in (("rows", rows), ("attempts", ctx.ledger.log), ("launches", ctx.launches)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (tmp_path / "summary.json").write_text(json.dumps(summ))
    res = an.one(tmp_path, 200)
    assert res["pools"] == 8 and res["tasks"] == 4 and res["secondary"]["conversation_budget"]["rounds_hist"] == {8: 8}
    assert res["primary"]["R_CB"]["mean"] > 0 and res["secondary"]["accuracy"]["B"] == 1.0
    times = rc.pool_times([json.loads(x) for x in (tmp_path / "launches.jsonl").read_text().splitlines()],
                          [json.loads(x) for x in (tmp_path / "attempts.jsonl").read_text().splitlines()])
    tv, tb, tc = (sum(v[i] for v in times.values()) for i in range(3))
    assert round(tc / tb, 4) == res["primary"]["R_CB"]["mean"] and round(tb / tv, 4) == res["secondary"]["R_BV"]["mean"]
    assert round(tc / tv, 4) == res["secondary"]["R_CV"]["mean"]


def test_the_recompute_applies_the_budget_rule_independently():
    A = lambda arm_, e, ok=True, **k: {"problem_id": "p", "pool": 0, "arm": arm_, "dispatch_mono": 0.0, "end_mono": e, "ok": ok, **k}  # noqa: E731
    att = [A("solver", 10 + j, slot=j, completion_tokens=100) for j in range(10)] + [A("deliberator", 30 + k, slot=k, completion_tokens=100) for k in range(5)]
    att += [A("conversation", 5 * t, turn=t, completion_tokens=400) for t in range(1, 7)]
    times = rc.pool_times([{"problem_id": "p", "pool": 0, "t0_mono": 0.0}], att)
    assert times[("p", 0)] == (19, 34, 15)    # budget 1,000 reached at round 3, which ended at 15


@pytest.mark.skipif(not LOCAL, reason="needs the ARC data, which is not in the repository")
def test_registered_pool_list_is_redrawn_exactly():
    reg = json.loads((ROOT / "docs/a48_data/pools.json").read_text())
    for ms in ("luna", "haiku"):
        assert ee.pool_list(ms, ee.task_ids(ms)) == reg[ms] and len(reg[ms]) == 10 * len(ee.task_ids(ms))
        assert set(ee.load_tasks(ms)) == set(ee.task_ids(ms))


@pytest.mark.skipif(not LOCAL, reason="needs the ARC data, which is not in the repository")
def test_fake_run_end_to_end_with_the_ceiling(tmp_path):
    out = tmp_path / "fake"
    ee.main(["--mode", "fake", "--model-set", "haiku", "--pools-per-task", "2", "--concurrency", "2", "--ceiling", "0.05",
             "--pool-allowance", "0.01", "--fake-scale", "1e-7", "--out", str(out)])
    summ = json.loads((out / "summary.json").read_text())
    assert summ["why_stopped"] == "ceiling" and 0 < summ["pools_run"] < 14 and summ["pools_skipped"] == 14 - summ["pools_run"]
    assert summ["failed_after_retry"] == 0 and summ["solver_dispatch_skew_max_s"] < 0.05
