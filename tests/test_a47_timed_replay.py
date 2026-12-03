"""A47: the group and the one-context judge launched at one instant and timed, call by call."""
from __future__ import annotations

import json
import pathlib
import random
import threading
import time

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from scripts.a40.analyze_a40 import clustered
from scripts.a40 import sequential as seq
from scripts.a41.long_judge import long_prompt
from scripts.a46 import one_context as oc
from scripts.a47 import analyze_a47 as an
from scripts.a47 import recompute_r as rc
from scripts.a47 import timed_replay as tr

ROOT = pathlib.Path(__file__).resolve().parents[1]
RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]
LOCAL = (ROOT / "runs/a40/haiku/boards.json").exists() and (ROOT / "runs/a41/haiku_high/calls.jsonl").exists() and (ROOT / "data").exists()


def task(pid: str) -> ArcTask:
    return ArcTask(task_id=pid, train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)


POSTED = [{"grid": WRONG, "rationale": "copy", "confidence": "high", "exact": False}] * 3 + \
         [{"grid": RIGHT, "rationale": "recolor", "confidence": "low", "exact": True}] * 2


def scripted_send(g_seconds=0.05, c_seconds=0.03, fail=None, log=None):
    """A transport that sleeps a fixed time per call. The arm comes from the caller's thread name (set by the fixture
    below); `fail(arm, turn, k)` fails the call, k counting that arm's calls from 1."""
    lock = threading.Lock(); n = {"G": 0, "C": 0}

    def send(tk, messages, seed, schema, effort):
        arm = threading.current_thread().name.split("-")[0]
        turn = 1 + sum(m["role"] == "assistant" for m in messages)
        with lock:
            n[arm] += 1; k = n[arm]
            if log is not None:
                log.append((arm, turn, time.monotonic()))
        time.sleep(g_seconds if arm == "G" else c_seconds)
        usage = {"prompt_tokens": 1000 * turn, "completion_tokens": 900 if arm == "G" else 400, "cost": 0.001}
        body = {"id": f"{arm}{k}", "provider": "Fake", "usage": usage, "choices": [{"finish_reason": "stop", "message": {}}]}
        if fail and fail(arm, turn, k):
            e = RuntimeError("boom"); e.a47_body = body; e.a47_api_attempts = 1
            raise e
        text = json.dumps({"output": RIGHT if arm == "G" else WRONG, "rationale": "r", "confidence": "high"})
        body["choices"][0]["message"] = {"content": text, "reasoning_details": [{"type": "reasoning.text", "text": "t"}]}
        return text, body, 1
    return send


def make_ctx(send, pids=("t_00",), target=10**9):
    ctx = tr.Ctx(); ctx.ms, ctx.setting, ctx.effort = "luna", "xhigh", "xhigh"
    ctx.tasks = {p: task(p) for p in pids}
    a43 = {"k_posted": 2, "deep_board_correct": True, "long_correct": False, "board_correct": False, "deep_tokens": {"prompt": 1, "completion": target}}
    ctx.a43 = {("natural", p, str(b)): a43 for p in pids for b in range(4)}
    ctx.a41 = {}; ctx.send = send; ctx.ledger = tr.Ledger(None, (0.1, 0.5))
    ctx.launches, ctx.calls, ctx.turns, ctx.lock = [], [], [], threading.Lock()
    return ctx


def pick(pid="t_00", board=0, order=0):
    u = {"model_set": "luna", "part": "natural", "problem_id": pid, "source": "arc1", "board": board, "posted": POSTED}
    return {"unit": u, "rank": 0, "order": order}


@pytest.fixture(autouse=True)
def name_threads(monkeypatch):
    """Name each worker thread by its arm, so the scripted transport can tell G from C."""
    real = tr.TimedCall.complete

    def complete(self, *a, **k):
        threading.current_thread().name = self.meta["arm"] + "-worker"
        return real(self, *a, **k)
    monkeypatch.setattr(tr.TimedCall, "complete", complete)


def test_both_arms_launch_at_one_instant_and_the_conversation_runs_in_sequence():
    log: list = []
    ctx = make_ctx(scripted_send(log=log))
    row = tr.run_board(ctx, pick())
    att = ctx.ledger.log
    g = [a for a in att if a["arm"] == "G"]; c = [a for a in att if a["arm"] == "C"]
    assert len(g) == 5 and len(c) == 8 and row["turns"] == 8 and row["stopped"] == "max_turns"
    assert row["g_dispatch_skew"] < 0.05 and 0 <= row["c_offset"] < 0.05 and all(0 <= x < 0.05 for x in row["g_offsets"])
    for a in att:
        assert {"dispatch_mono", "end_mono", "dispatch_wall", "end_wall", "duration", "attempt", "ok", "cost", "provider"} <= set(a)
        assert a["end_mono"] > a["dispatch_mono"] and abs(a["duration"] - (a["end_mono"] - a["dispatch_mono"])) < 1e-9
    c.sort(key=lambda a: a["turn"])
    assert all(b["dispatch_mono"] >= a["end_mono"] for a, b in zip(c, c[1:]))   # each turn starts after the previous ends
    t0 = ctx.launches[0]["t0_mono"]
    assert row["T_G"] == pytest.approx(max(a["end_mono"] for a in g) - t0)
    assert row["T_C"] == pytest.approx(c[-1]["end_mono"] - c[0]["dispatch_mono"])
    assert 0.24 <= row["T_C"] < 0.6 and 0.05 <= row["T_G"] < 0.2
    assert row["g_vote_correct"] is True and row["final_correct"] is False and row["c_turn_completion"] == [400] * 8
    assert row["g_completion"] == [900] * 5 and row["g_cost"] == pytest.approx(0.005) and row["c_cost"] == pytest.approx(0.008)


def test_the_prompts_and_seeds_are_the_reused_codes_own_salted():
    sent = []
    base = scripted_send()

    def send(tk, messages, seed, schema, effort):
        sent.append((threading.current_thread().name.split("-")[0], [dict(m) for m in messages], seed, effort))
        return base(tk, messages, seed, schema, effort)
    ctx = make_ctx(send)
    tr.run_board(ctx, pick())
    first_c = [m for arm, m, _, _ in sent if arm == "C" and len(m) == 1][0]
    parts = seq.seed_parts(pick()["unit"])
    assert first_c == [{"role": "user", "content": long_prompt(task("t_00"), POSTED, parts)}]
    g_prompts = sorted(m[0]["content"] for arm, m, _, _ in sent if arm == "G")
    from evo_blackboard.experiments.group_structure import render_deliberator_prompt
    from scripts.a23.common import STRUCTURE
    assert g_prompts == sorted(render_deliberator_prompt(task("t_00"), v, STRUCTURE) for v in seq.views(POSTED, parts))
    later = [m for arm, m, _, _ in sent if arm == "C" and len(m) == 3][0]
    assert later[1]["role"] == "assistant" and later[1]["reasoning_details"] and later[2] == {"role": "user", "content": oc.CONTINUE}
    g_seeds = {s for arm, _, s, _ in sent if arm == "G"}
    from scripts.group_structure_evolution import stable_seed
    assert g_seeds == {stable_seed("a47", stable_seed("a43deep", *parts, j)) for j in range(5)}
    assert all(e == "xhigh" for *_, e in sent)


def test_a_failed_attempt_counts_in_the_group_time_and_a_failed_last_turn_does_not_count_in_the_conversation():
    fail = lambda arm, turn, k: (arm == "G" and k == 1) or (arm == "C" and turn == 3)   # noqa: E731
    ctx = make_ctx(scripted_send(fail=fail))
    row = tr.run_board(ctx, pick())
    att = ctx.ledger.log
    g = [a for a in att if a["arm"] == "G"]; c = [a for a in att if a["arm"] == "C"]
    assert row["g_retried"] >= 1 and any(not a["ok"] for a in g) and row["T_G"] >= 0.1   # a failed try, then the retry
    assert row["stopped"] == "failed" and row["turns"] == 2 and row["c_retried"] == 1
    last_ok = max(a["end_mono"] for a in c if a["ok"] and a["turn"] == 2)
    assert row["T_C"] == pytest.approx(last_ok - min(a["dispatch_mono"] for a in c))
    assert max(a["end_mono"] for a in c) > last_ok


def test_critical_paths_on_synthetic_records():
    A = lambda arm, d, e, ok=True, attempt=0, **k: {"arm": arm, "dispatch_mono": d, "end_mono": e, "ok": ok, "attempt": attempt, **k}  # noqa: E731
    att = [A("G", 10.001, 50, slot=0), A("G", 10.002, 70, slot=1), A("G", 10.003, 20, ok=False, slot=2), A("G", 20, 90, attempt=1, slot=2),
           A("G", 10.004, 40, slot=3), A("G", 10.002, 60, slot=4),
           A("C", 10.0015, 30, turn=1), A("C", 30.1, 45, turn=2), A("C", 45.1, 60, ok=False, turn=3), A("C", 60.1, 75, ok=False, turn=3, attempt=1)]
    cp = tr.critical_paths(att, 10.0, [1, 2])
    assert cp["T_G"] == pytest.approx(80.0) and cp["T_C"] == pytest.approx(45 - 10.0015)
    assert cp["g_dispatch_skew"] == pytest.approx(0.003) and cp["c_offset"] == pytest.approx(0.0015) and cp["c_answered"]
    cp = tr.critical_paths(att, 10.0, [])
    assert cp["T_C"] == pytest.approx(75 - 10.0015) and cp["c_answered"] is False


def synthetic_rows(n_tasks=12, per=2, seed=3):
    rng = random.Random(seed); rows = []
    for t in range(n_tasks):
        for b in range(per):
            tg = rng.uniform(50, 100)
            rows.append({"problem_id": f"p{t}", "board": b, "T_G": tg, "T_C": 2 * tg, "g_completion": [100, 300, None, 200, 250],
                         "c_turn_completion": [300, 200, 100], "g_vote_correct": rng.random() < 0.7, "final_correct": rng.random() < 0.6})
    return rows


def test_ratio_statistics_and_their_bootstrap():
    rows = synthetic_rows()
    R = an.clustered_stat(rows, an.ratio(lambda r: r["T_C"], lambda r: r["T_G"]), 500)
    assert R["mean"] == pytest.approx(2.0) and R["ci95"] == [2.0, 2.0]
    assert an.g_tokens(rows[0]) == 300 and an.c_tokens(rows[0]) == 600
    assert an.clustered_stat(rows, an.ratio(an.c_tokens, an.g_tokens), 200)["mean"] == pytest.approx(2.0)
    assert an.clustered_stat(rows, an.r_over_rtok, 200)["mean"] == pytest.approx(1.0)
    rows[0]["T_C"] = 1000.0
    R = an.clustered_stat(rows, an.ratio(lambda r: r["T_C"], lambda r: r["T_G"]), 2000)
    assert R["ci95"][0] < R["mean"] < R["ci95"][1]
    # the same tasks as A40's clustered, draw for draw: on a plain mean the two agree exactly
    f = lambda r: r["g_vote_correct"] - r["final_correct"]   # noqa: E731
    mine = an.clustered_stat(rows, lambda rs: sum(f(r) for r in rs) / len(rs), 1000)
    theirs = clustered(rows, f, 1000)
    assert mine["mean"] == theirs["mean"] and mine["ci95"] == theirs["ci95"]


def test_least_squares_recovers_a_known_duration_model():
    rng = random.Random(1)
    xs = [(rng.randint(1000, 60000), rng.randint(100, 20000)) for _ in range(200)]
    ys = [1.5 + 0.0001 * a + 0.01 * b for a, b in xs]
    fit = an.ols(xs, ys)
    assert fit["o_seconds"] == pytest.approx(1.5, abs=1e-3) and fit["a_seconds_per_1k_input"] == pytest.approx(0.1, abs=1e-4)
    assert fit["b_seconds_per_1k_output"] == pytest.approx(10.0, abs=1e-4) and fit["r2"] == pytest.approx(1.0)


def test_straggler_measure():
    r = {"g_judge_end": [10, 30, 25, None, 12], "g_completion": [100, 200, 900, None, 50]}
    assert an.straggler(r) == pytest.approx(5.0)    # the judge with the most tokens ended at 25; the last at 30


def test_sample_is_two_boards_per_task_nested_and_in_a_fixed_shuffled_order():
    units = [{"part": "natural", "problem_id": f"p{t}", "board": b} for t in range(7) for b in range(10)]
    s1 = tr.sample_boards("luna", units); s2 = tr.sample_boards("luna", list(reversed(units)))
    assert [(p["unit"]["problem_id"], p["unit"]["board"], p["rank"]) for p in s1] == [(p["unit"]["problem_id"], p["unit"]["board"], p["rank"]) for p in s2]
    assert len(s1) == 14 and len({(p["unit"]["problem_id"], p["unit"]["board"]) for p in s1}) == 14
    assert sorted(p["unit"]["problem_id"] for p in s1 if p["rank"] == 0) == [f"p{t}" for t in range(7)]
    one = tr.select(s1, 1, None)
    assert len(one) == 7 and [p["order"] for p in one] == sorted(p["order"] for p in one)
    assert tr.select(s1, 2, 3) == s1[:3]


def test_analysis_and_the_separate_recompute_agree_end_to_end(tmp_path):
    ctx = make_ctx(scripted_send(g_seconds=0.02, c_seconds=0.01), pids=tuple(f"t{i}_00" for i in range(4)))
    rows = [tr.run_board(ctx, pick(p, b, 2 * i + b)) for i, p in enumerate(ctx.tasks) for b in range(2)]
    ctx.picks = [None] * len(rows); ctx.tier = "standard"; ctx.mode = "fake"; ctx.concurrency = 1
    ctx.transport = {"provider": tr.LUNA_TIERS["standard"]["provider"]}; ctx.price = (0.1, 0.5)
    summ = tr.summarize(ctx, rows, [], None, time.time())
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "attempts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in ctx.ledger.log))
    (tmp_path / "launches.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ctx.launches))
    (tmp_path / "summary.json").write_text(json.dumps(summ))
    res = an.one(tmp_path, 200)
    assert res["boards"] == 8 and res["primary"]["R_seconds"]["mean"] > 1 and res["primary"]["S_share_conversation_longer"]["mean"] == 1.0
    assert res["duration_regression"]["G"]["n"] == 40 and res["accuracy"]["G_vote"] == 1.0
    times = rc.board_times([json.loads(x) for x in (tmp_path / "launches.jsonl").read_text().splitlines()],
                           [json.loads(x) for x in (tmp_path / "attempts.jsonl").read_text().splitlines()])
    r = sum(v[1] for v in times.values()) / sum(v[0] for v in times.values())
    assert round(r, 4) == res["primary"]["R_seconds"]["mean"]


@pytest.mark.skipif(not LOCAL, reason="needs A40's boards, A41's call log and the ARC data, which are not in the repository")
def test_registered_board_list_is_redrawn_exactly():
    reg = json.loads((ROOT / "docs/a47_data/boards.json").read_text())
    for ms in ("haiku",):
        sample, _ = tr.board_list(ms)
        assert [(p["order"], p["rank"], p["unit"]["problem_id"], p["unit"]["board"]) for p in sample] == \
               [(b["order"], b["rank"], b["problem_id"], b["board"]) for b in reg[ms]]


@pytest.mark.skipif(not LOCAL, reason="needs A40's boards, A41's call log and the ARC data, which are not in the repository")
def test_fake_run_end_to_end_with_the_ceiling(tmp_path):
    out = tmp_path / "fake"
    tr.main(["--mode", "fake", "--model-set", "haiku", "--limit", "8", "--concurrency", "2", "--ceiling", "0.06",
             "--board-allowance", "0.01", "--fake-scale", "1e-7", "--out", str(out)])
    summ = json.loads((out / "summary.json").read_text())
    assert summ["why_stopped"] == "ceiling" and 0 < summ["boards_run"] < 8 and summ["boards_skipped"] == 8 - summ["boards_run"]
    assert summ["failed_after_retry"] == 0 and summ["g_dispatch_skew_max_s"] < 0.05
