"""A51: the board against the conversation on owned GPUs (docs/exploratory_a51_owned_hardware_2026-11-05.md). Offline: the
servers are scripts/a51/fake_vllm.py stand-ins; no model, no GPU."""
from __future__ import annotations

import hashlib
import json
import pathlib
import socket
import statistics
import threading
import time

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
from scripts.a16_cerberos.curve import Call
from scripts.a47.timed_replay import Ledger
from scripts.a48.end_to_end import CONTINUE, TimedCall
from scripts.a49 import time_matched as tm
from scripts.a51 import analyze as an
from scripts.a51 import predict as pr
from scripts.a51 import race
from scripts.a51 import run_lanes
from scripts.a51 import slowdown as sd
from scripts.a51.fake_vllm import FakeGPU, FakeServer, october_rate
from scripts.group_structure_evolution import one_call, stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
RIGHT = [[2, 2], [0, 0]]
LOCAL = (ROOT / "data/arc_agi_1/evaluation").exists() and (ROOT / "data/arc_agi_2/training").exists()
needs_data = pytest.mark.skipif(not LOCAL, reason="needs the ARC data, which is not in the repository")


def task(pid: str = "t_00") -> ArcTask:
    return ArcTask(task_id=pid, train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]],
                   test_output=RIGHT)


def right(body, rng):
    return json.dumps({"output": RIGHT, "rationale": "r", "confidence": "high"})


def make_ctx(send, pids=("t_00",)):
    ctx = tm.Ctx(); ctx.ms, ctx.effort, ctx.salt, ctx.model, ctx.mode = "gemma", "native", "a51", "fake-gemma", "fake"
    ctx.tasks = {p: task(p) for p in pids}; ctx.source = {p: "arc1" for p in pids}
    ctx.send = send; ctx.ledger = Ledger(None, (0.0, 0.0))
    ctx.launches, ctx.calls, ctx.turns, ctx.lock = [], [], [], threading.Lock()
    return ctx


def free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    return port


# ------------------------------------------------------------------------------------------------ the problems

def test_registered_problem_order_is_redrawn_exactly():
    reg = json.loads((ROOT / "docs/a51_data/tasks.json").read_text())
    assert race.task_order() == reg
    a50 = json.loads((ROOT / "docs/a50_data/tasks.json").read_text())
    ids = [p["problem_id"] for p in reg["order"]]
    assert sorted(ids) == sorted(set(a50["luna"]["chosen"]) | set(a50["haiku"]["chosen"])) and len(ids) == 107
    assert [p["order"] for p in reg["order"]] == list(range(107)) and race.registered(5) == reg["order"][:5]
    with pytest.raises(SystemExit):
        race.registered(108)


# ------------------------------------------------------------------------------------------------ the transport

def test_the_request_is_the_curves_gemma_request():
    t = task(); prompt = render_proposer_prompt(t); schema = proposer_schema(t); seed = stable_seed("a51", "cal", "gemma", "t_00", 0, 3)
    curve = Call(t, "arc1", "solve", 0, 3, seed, prompt, schema).payload("served")
    assert race.payload("served", [{"role": "user", "content": prompt}], seed, schema) == curve
    assert curve["chat_template_kwargs"] == {"enable_thinking": True} and curve["max_tokens"] == 32768 and curve["stream"] is False


def test_a_length_out_an_empty_answer_and_an_http_error_fail_and_one_call_retries_with_a_new_seed():
    t = task()
    with FakeServer(answer=right, speed=50000, fail_every=1) as srv:
        lane = race.Lane("board", srv.endpoint, "fake-gemma")
        calls: list = []; m = TimedCall(lane.send, Ledger(None, (0, 0)), {"arm": "solver", "slot": 0}, None)
        rec = one_call(m, t, render_proposer_prompt(t), proposer_schema(t), "native", 1000, {"phase": "solve"}, calls)
        assert rec["call_failed"] and [r["finish_reason"] for r in m.records] == ["length", "length"]
        assert [b["seed"] for b in srv.requests] == [1000, 1000 + 50_021] and lane.inflight == 0
    with FakeServer(answer=lambda body, rng: "   ", speed=50000) as srv:
        with pytest.raises(RuntimeError, match="local call failed"):
            race.Lane("board", srv.endpoint, "m").send(t, [{"role": "user", "content": "x"}], 1, proposer_schema(t), "native")
    with FakeServer(speed=50000) as srv:
        with pytest.raises(RuntimeError) as err:
            race.Lane("board", srv.endpoint.replace("/v1/chat/completions", "/v1/nowhere"), "m").send(t, [{"role": "user", "content": "x"}], 1,
                                                                                                    proposer_schema(t), "native")
        assert err.value.a47_body["error"] == "not found"
    with FakeServer(answer=right, speed=50000) as srv:
        text, body, n = race.Lane("board", srv.endpoint, "m").send(t, [{"role": "user", "content": "x"}], 1, proposer_schema(t), "native")
        assert json.loads(text)["output"] == RIGHT and body["provider"] == "board" and n == 1


def test_the_conversation_sends_back_its_answers_not_its_thinking_and_runs_exactly_its_rounds():
    with FakeServer(answer=right, speed=50000) as srv:
        ctx = make_ctx(race.Lane("conversation", srv.endpoint, "m").send)
        row = race.conversation_alone(ctx, {"problem_id": "t_00", "order": 0, "source": "arc1"}, 3)
        assert row["c_rounds"] == row["rounds_planned"] == 3 and len(srv.requests) == 3 and row["c_stopped"] == "cap"
        third = srv.requests[2]["messages"]
        assert [m["role"] for m in third] == ["user", "assistant", "user", "assistant", "user"]
        assert third[1] == {"role": "assistant", "content": right(None, None)} and third[2]["content"] == CONTINUE
        assert [b["seed"] for b in srv.requests] == [stable_seed("a51", "seq", "gemma", "t_00", 0, k) for k in (1, 2, 3)]
        assert row["c_final_correct"] and row["work_C_total"] == sum(row["c_round_completion"])


def test_every_board_call_goes_to_the_board_gpu_and_every_round_to_the_conversation_gpu():
    with FakeServer(answer=right, speed=20000) as b, FakeServer(answer=right, speed=20000) as c:
        ctx = make_ctx(race.route(race.Lane("board", b.endpoint, "m"), race.Lane("conversation", c.endpoint, "m")))
        row = tm.run_pool(ctx, {"problem_id": "t_00", "pool": 0, "order": 0})
        assert len(b.requests) == 10 and len(c.requests) == row["c_rounds"] >= 1
        assert all(not any(m["role"] == "assistant" for m in r["messages"]) for r in b.requests)
        assert sum("## Proposal " in r["messages"][0]["content"] for r in b.requests) == 5
        assert all("## Proposal " not in r["messages"][0]["content"] for r in c.requests)
        assert {a["provider"] for a in ctx.ledger.log if a["arm"] != "conversation"} == {"board"}
        assert {a["provider"] for a in ctx.ledger.log if a["arm"] == "conversation"} == {"conversation"}
        assert row["b_correct"] and row["T_B"] > row["T_P"] > 0


def test_the_stand_in_gpu_shares_its_speed_as_its_formula_says():
    for n in (1, 5, 14, 20):
        g = FakeGPU(speed=1000); t0 = time.monotonic()
        jobs = [g.submit(1000, 10) for _ in range(n)]
        for j in jobs:
            j["event"].wait()
        expected = 1000 / (october_rate(min(n, 14)) * 1000 / min(n, 14)) * (2 if n > 14 else 1)
        assert time.monotonic() - t0 == pytest.approx(expected, rel=0.3) and round(g.generated) == 1000 * n
        g.stop.set()


# ------------------------------------------------------------------------------------------------ the runner

@needs_data
def test_split_parts_cover_the_problems_and_a_continued_run_leaves_out_finished_ones(tmp_path):
    for part in ("1/2", "2/2"):
        race.main(["--stage", "race", "--mode", "fake", "--load", "1", "--problems", "4", "--part", part, "--fake-speed", "20000",
                   "--sample-seconds", "0.05", "--out", str(tmp_path / part.replace("/", "of"))])
    a = [json.loads(x)["problem_id"] for x in (tmp_path / "1of2/rows.jsonl").read_text().splitlines()]
    b = [json.loads(x)["problem_id"] for x in (tmp_path / "2of2/rows.jsonl").read_text().splitlines()]
    order = [p["problem_id"] for p in race.registered(4)]
    assert a == order[0::2] and b == order[1::2]
    race.main(["--stage", "race", "--mode", "fake", "--load", "2", "--problems", "4", "--skip-done", str(tmp_path / "1of2/rows_partial.jsonl"),
               "--fake-speed", "20000", "--sample-seconds", "0.05", "--out", str(tmp_path / "cont")])
    c = [json.loads(x)["problem_id"] for x in (tmp_path / "cont/rows.jsonl").read_text().splitlines()]
    assert sorted(c) == sorted(b) and json.loads((tmp_path / "cont/plan.json").read_text())["skipped_as_done"] == sorted(a)
    summ = json.loads((tmp_path / "cont/summary.json").read_text())
    assert summ["lanes_by_arm"]["solver"] == {"board": 10} and set(summ["lanes_by_arm"]["conversation"]) == {"conversation"}
    assert any(json.loads(x)["lane"] == "board" for x in (tmp_path / "cont/metrics.jsonl").read_text().splitlines())


@needs_data
def test_stop_file_and_failure_rule(tmp_path):
    out = tmp_path / "stopped"; out.mkdir(); (out / "STOP").write_text("x")
    race.main(["--stage", "race", "--mode", "fake", "--load", "1", "--problems", "3", "--fake-speed", "20000", "--out", str(out)])
    s = json.loads((out / "summary.json").read_text())
    assert s["why_stopped"] == "stop file" and s["pools_run"] == 0 and s["pools_skipped"] == 3
    race.main(["--stage", "race", "--mode", "fake", "--load", "1", "--problems", "12", "--fake-speed", "20000", "--fake-fail-every", "1",
               "--out", str(tmp_path / "failing")])
    s = json.loads((tmp_path / "failing/summary.json").read_text())
    assert s["why_stopped"] == "failures" and 0 < s["pools_run"] < 12 and s["failed_after_retry"] == s["calls_final"]


# ------------------------------------------------------------------------------------------------ step 1

def fake_parent(tmp: pathlib.Path) -> pathlib.Path:
    """A parent root shaped like October's, with the real screen pool and ARC-AGI-1 evaluation files."""
    parent = tmp / "october"; src = parent / "source"; (parent / ".venv").mkdir(parents=True)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    pool = json.loads((ROOT / "scripts/a16/screen_pool.json").read_text())
    names = ["scripts/a16/screen_pool.json"] + sorted({f"data/arc_agi_1/evaluation/{p.split('_')[0]}.json" for p in pool["arc1"]})
    for n in names:
        (src / n).parent.mkdir(parents=True, exist_ok=True); (src / n).write_bytes((ROOT / n).read_bytes())
    model = tmp / "model"; model.mkdir(); (model / "w.bin").write_bytes(b"wxyz")
    (parent / "requirements.lock.txt").write_text("vllm==x\n")
    (parent / "weights_receipt.json").write_text(json.dumps({"revision": "rev", "files": [{"path": "w.bin", "bytes": 4, "sha256": sha(model / "w.bin")}]}))
    manifest = {"revision": "rev", "model_path": str(model), "served_model": "gemma", "max_model_len": 86016, "replicas": [],
                "server_args": ["--dtype", "bfloat16", "--max-model-len", "86016", "--max-num-seqs", "64"],
                "source_sha256": {n: sha(src / n) for n in names}, "runtime_sha256": {"requirements.lock.txt": sha(parent / "requirements.lock.txt")}}
    (parent / "manifest.json").write_text(json.dumps(manifest))
    return parent


@needs_data
def test_step1_preparation_keeps_octobers_condition_and_registers_1_5_and_10(tmp_path):
    from scripts.a51 import prepare
    root = tmp_path / "a51root"
    prepare.main(["--parent", str(fake_parent(tmp_path)), "--root", str(root), "--overlay", str(ROOT / "scripts"), "--checkout", str(ROOT)])
    m = json.loads((root / "manifest.json").read_text())
    assert m["benchmark"] == {"seed": 151001, "levels": [1, 5, 10], "warmup_seconds": 120, "window_seconds": 600, "sample_seconds": 15}
    assert m["server_args"][m["server_args"].index("--max-num-seqs") + 1] == "64" and len(m["task_fingerprints"]) == 40
    assert "scripts/cerberos/durable_bench.py" in m["source_sha256"] and m["lane_ports"] == [18421, 18422]
    assert m["transport_retries"] == 0 and m["transport_timeout_seconds"] is None
    assert str(root) in (root / "slowdown.sbatch").read_text() and "gpu:2" in (root / "lanes.sbatch").read_text()
    from scripts.cerberos.durable_bench import BenchmarkPlan
    assert BenchmarkPlan(**{**m["benchmark"], "levels": tuple(m["benchmark"]["levels"])}).levels == (1, 5, 10)
    with pytest.raises(RuntimeError):
        prepare.main(["--parent", str(tmp_path / "october"), "--root", str(root), "--overlay", str(ROOT / "scripts"), "--checkout", str(ROOT)])


def test_step1_analysis_gives_the_slowdown_per_stream():
    bench = {"levels": [{"in_flight": 1, "tokens_per_second": 25.0, "servers_running_mean": 1.0, "window_start_unix": 100, "window_end_unix": 700},
                        {"in_flight": 5, "tokens_per_second": 100.0, "servers_running_mean": 5.0, "window_start_unix": 800, "window_end_unix": 1400},
                        {"in_flight": 10, "tokens_per_second": 160.0, "servers_running_mean": 10.0, "window_start_unix": 1500, "window_end_unix": 2100}],
             "benchmark": {"warmup_seconds": 120}}
    calls = [{"ordinal": 1, "start": 10, "end": 410, "seconds": 400, "tokens": 10000, "ok": True, "length_out": False},
             {"ordinal": 2, "start": 650, "end": 1000, "seconds": 350, "tokens": 6200, "ok": True, "length_out": False}]
    res = sd.analyse(bench, None, calls)
    assert res["primary"] == {"slowdown_at_5": 1.25, "slowdown_at_10": 1.5625}
    assert res["call_rates_check"]["1"] == {"calls": 1, "median_rate": 25.0} and res["call_rates_check"]["5"]["calls"] == 0
    october = json.loads((ROOT / sd.OCTOBER).read_text())
    res = sd.analyse(bench, october)
    assert [r["in_flight"] for r in res["october"]] == [8, 16, 32, 64] and res["october"][0]["per_stream"] == pytest.approx(18.0965, abs=1e-3)


# ------------------------------------------------------------------------------------------------ the prediction

def test_the_predictor_on_hand_computed_cases():
    theta = pr.make_theta([(1, 10.0), (5, 25.0)])
    assert theta(1) == 10 and theta(5) == 25 and theta(3) == pytest.approx(17.5) and theta(40) == 25
    ones = [1.0] * pr.MAX_ROUNDS
    r = pr.race(1, 2, theta, lambda rng: 100, ones, __import__("random").Random(0))
    # proposers: 5 x 100 tokens at 25/5 a second = 20 s, deliberators the same: T_B = 40; rounds 100 tokens at 10 a second
    assert r["T_P"] == pytest.approx(20) and r["T_B"] == pytest.approx(40)
    assert r["matched_round"] == 4 and r["c_time_to_round"][1] == pytest.approx(10)
    al = pr.alone([2] * 20, theta, lambda rng: 100, ones, __import__("random").Random(0))
    assert al["T_C"] > 0 and al["pools_per_hour"] > 0
    assert pr.steady_rate([0, 0, 10, 20], 2) == pytest.approx(2 / 20 * 3600) and pr.steady_rate([0, 0], 2) is None
    pts, toks = pr.illustrative_inputs()
    res = pr.predict(pts, toks, 20, 3)
    assert res["loads"]["6"]["T_B_s"] > res["loads"]["1"]["T_B_s"] and res["gpu_hours"]["total"] > 0
    assert res["headline"]["conversation_alone_over_board_at_6_tasks_per_gpu_hour"] > 1
    sized = pr.size(pts, toks, budget=1.0, reps=2)
    assert sized["problems"] is None and min(sized["tried"]) == 30


# ------------------------------------------------------------------------------------------------ the launcher and the analysis

@needs_data
def test_the_launcher_starts_stand_in_servers_runs_the_stages_and_stops_them(tmp_path):
    root = tmp_path / "root"; (root / "logs").mkdir(parents=True); (root / "runs").mkdir()
    (root / "manifest.json").write_text(json.dumps({"lane_ports": [free_port(), free_port()], "served_model": "fake-gemma"}))
    assert run_lanes.main(["--root", str(root), "--fake-servers", "--fake-speed", "20000", "race", "1", "2"]) == 0
    rec = json.loads(next((root / "runs").glob("race_L1_*_receipt.json")).read_text())
    assert rec["exit_code"] == 0 and rec["summary"] and rec["fake_servers"]
    assert run_lanes.main(["--root", str(root), "--fake-servers", "--fake-speed", "20000", "conversation", "2"]) == 0
    conv = next(p for p in (root / "runs").glob("conversation_*") if p.is_dir())
    assert json.loads((conv / "summary.json").read_text())["pools_run"] == 2
    for port in json.loads((root / "manifest.json").read_text())["lane_ports"]:
        assert not run_lanes.healthy(port)


@needs_data
def test_the_analysis_recounts_every_board_and_reproduces_the_conversation_alone(tmp_path, monkeypatch):
    runs = []
    for load in (1, 3):
        out = tmp_path / f"L{load}"; runs.append(str(out))
        race.main(["--stage", "race", "--mode", "fake", "--load", str(load), "--problems", "20", "--fake-speed", "20000",
                   "--sample-seconds", "0.02", "--out", str(out)])
    race.main(["--stage", "conversation", "--mode", "fake", "--problems", "20", "--rounds-from", str(tmp_path / "L1/rows.jsonl"),
               "--fake-speed", "20000", "--sample-seconds", "0.02", "--out", str(tmp_path / "conv")])
    runs.append(str(tmp_path / "conv"))
    monkeypatch.setattr(an, "DATA", tmp_path / "data")
    counts = an.export(runs)
    assert counts["race_L1"]["rows"] == counts["race_L3"]["rows"] == counts["conversation"]["rows"] == 20
    an.main([])
    res = json.loads((tmp_path / "data/analysis.json").read_text())
    r1 = res["race"]["race_L1"]
    assert r1["pools"] == 20 and -1 <= r1["D"]["mean"] <= 1 and r1["T_Q3_mean_s"] <= r1["T_B_mean_s"]
    assert 0 <= r1["stop_at_three_saves"] < 1 and r1["pools_per_board_gpu_hour"] > 0
    assert res["conversation_alone"]["same_correctness_as_race_at_load_1"] == 1.0
    assert res["repeat_check"]["race_L3"]["same_length"] == 1.0 and res["repeat_check"]["race_L3"]["calls_compared"] > 0
    rows = [json.loads(x) for x in (tmp_path / "data/race_L1_rows.jsonl").read_text().splitlines()]
    d = statistics.mean(int(r["b_correct"]) - int(r["c_tb_correct"]) for r in rows)
    assert round(d, 4) == r1["D"]["mean"]
    calls = (tmp_path / "data/race_L1_calls.jsonl").read_text()
    assert '"grid": [[' not in calls
