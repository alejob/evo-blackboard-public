"""Synthetic scheduling, retirement and durable curve recovery; never use GPUs."""
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.benchmarks.arc_agi import ArcTask
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointError, CheckpointSession, UnknownCallOutcome,
)
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos import curve, elastic
from scripts.group_structure_evolution import stable_seed


@pytest.mark.parametrize("time,night,admit,retire", [
    ("00:00", True, True, False), ("06:29", True, True, False),
    ("06:30", True, False, False), ("06:59", True, False, False),
    ("07:00", False, False, True), ("12:00", False, False, True), ("23:59", False, False, True),
])
def test_server_time_schedule(time, night, admit, retire):
    now = datetime.fromisoformat("2026-10-02T" + time).replace(tzinfo=ZoneInfo("America/Santiago"))
    assert elastic.schedule(now) == {"night": night, "admit_extras": admit, "retire_extras": retire}


def control():
    return AllocationControl(CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0))


def test_draining_extra_cannot_receive_new_work_but_existing_lease_survives():
    pool = elastic.ReplicaPool(control(), capacity=1)
    base = elastic.Replica("base", 1, base=True, ready=True)
    extra = elastic.Replica("extra", 2, ready=True)
    pool.replicas = {"base": base, "extra": extra}
    with pool.lease() as first:
        assert first is base
        with pool.lease() as second:
            assert second is extra
            pool.set_accepting(extra, False)
            assert extra.active == 1
        assert extra.active == 0 and not extra.accepting
    with pool.lease() as next_call:
        assert next_call is base


def test_retirement_preserves_inflight_calls_and_never_stops_daytime_gpu(tmp_path, monkeypatch):
    pool = elastic.ReplicaPool(control())
    base = elastic.Replica("base", 1, base=True, ready=True)
    extra = elastic.Replica("extra", 2, ready=True, active=1)
    pool.replicas = {"base": base, "extra": extra}
    controller = elastic.Controller(tmp_path, {"schedule": {"timezone": "America/Santiago", "drain_minutes": 30},
                                             "replicas": []}, pool)
    monkeypatch.setattr(elastic, "check_scheduler_idle", lambda: "idle")
    now = datetime(2026, 10, 2, 7, tzinfo=ZoneInfo("America/Santiago"))
    controller.tick(now)
    assert "extra" in pool.replicas and not extra.accepting and extra.active == 1
    extra.active = 0
    controller.tick(now)
    assert list(pool.replicas) == ["base"] and base.ready and base.accepting
    events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [e["uuid"] for e in events if e["event"] == "stop_replica"] == ["extra"]
    controller.events.close()


def test_occupied_gpu_is_skipped_without_launch_or_process_kill(tmp_path, monkeypatch):
    pool = elastic.ReplicaPool(control())
    controller = elastic.Controller(tmp_path, {"schedule": {"timezone": "America/Santiago"}}, pool)
    monkeypatch.setattr(elastic, "check_scheduler_idle", lambda: "idle")
    monkeypatch.setattr(controller, "gpu_info", lambda: {"foreign": {"used_mib": 500, "utilization": 0}})
    monkeypatch.setattr(elastic.subprocess, "Popen", lambda *a, **kw: pytest.fail("foreign GPU used"))
    monkeypatch.setattr(elastic.os, "killpg", lambda *a: pytest.fail("foreign process killed"))
    controller.start_replica({"uuid": "foreign", "port": 18111})
    assert not pool.replicas
    with pytest.raises(RuntimeError, match="daytime GPU is occupied"):
        controller.start_replica({"uuid": "foreign", "port": 18111}, base=True)
    controller.events.close()


class SyntheticPool:
    def __init__(self, allocation):
        self.control = allocation
    @contextmanager
    def lease(self):
        self.control.check()
        yield SimpleNamespace(uuid="synthetic-gpu", port=18110, endpoint="http://fixture.invalid/v1/chat/completions")


def toy():
    return ArcTask(task_id="synthetic", train_pairs=[{"input": [[1]], "output": [[2]]}],
                   test_input=[[3]], test_output=[[4]])


SPEC = {"name": "curve10_synthetic", "source": "arc1", "agents": 10, "reps": 1, "seed": 116101}


def session(path, *, resume=False, allocation=None):
    return CheckpointSession(path / "checkpoints", fingerprint="frozen-curve", phase="curve", seed=116101,
                             config=CheckpointConfig(), control=allocation or control(), resume=resume, handle_signals=False)


def fake_response(job):
    schema = job.payload["response_format"]["json_schema"]["schema"]
    text = {"output": [[4]]}
    if "rationale" in schema["properties"]:
        text["rationale"] = "synthetic reasoning"
    if "confidence" in schema["properties"]:
        text["confidence"] = "high"
    body = {"choices": [{"message": {"content": json.dumps(text)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 9000}}
    return CompletionResponse(json.dumps(body), 100, 9000, "provider", body["usage"])


def test_historical_seed_prompt_sampling_and_arm_budget_are_preserved():
    jobs = curve.proposer_jobs([toy()], source="arc1", agents=10, reps=1, seed=116101)
    assert len(jobs) == 10
    assert jobs[0].seed == stable_seed("a12cal", 116101, 10, toy().problem_id, 0, 0)
    payload = jobs[0].payload("gemma")
    assert payload["temperature"] == payload["top_p"] == 1.0
    assert payload["max_tokens"] == 32768 and payload["chat_template_kwargs"]["enable_thinking"] is True
    props = {(toy().problem_id, 0, i): {"grid": [[4]], "rationale": "r", "confidence": "high"} for i in range(10)}
    decisions = curve.board_jobs([toy()], props, source="arc1", agents=10, reps=1, seed=116101)
    assert len(decisions) == 32
    assert len([j for j in decisions if j.phase == "blind_grid"]) == 5
    assert {j.arm for j in decisions if j.arm} == set(curve.arms_for(10))


@pytest.mark.parametrize("agents,expected", [(10, 42), (25, 102)])
def test_partial_pool_recovers_without_duplicate_calls_changed_prompts_or_tokens(tmp_path, monkeypatch, agents, expected):
    spec = {**SPEC, "agents": agents, "name": f"curve{agents}_synthetic"}
    seen = []
    def invoke(job, *, timeout):
        assert timeout is None
        seen.append(job.payload)
        return fake_response(job)
    original = curve.score_job
    fail_seed = curve.proposer_jobs([toy()], source="arc1", agents=agents, reps=1, seed=116101)[1].seed
    def interrupt(job, saved):
        if job.payload["seed"] == fail_seed:
            raise RuntimeError("synthetic death after saved response")
        return original(job, saved)
    monkeypatch.setattr(curve, "score_job", interrupt)
    with pytest.raises(RuntimeError), session(tmp_path) as cp:
        curve.run_curve(cp, [toy()], spec, SyntheticPool(cp.control), "gemma", tmp_path,
                        concurrency=1, invoke=invoke)
    sent_before = len(seen)
    assert 2 <= sent_before <= agents
    monkeypatch.setattr(curve, "score_job", original)
    with session(tmp_path, resume=True) as cp:
        result = curve.run_curve(cp, [toy()], spec, SyntheticPool(cp.control), "gemma", tmp_path,
                                 concurrency=1, invoke=invoke)
    assert len(seen) == len({p["seed"] for p in seen}) == expected
    assert result["calls"] == result["expected_calls"] == expected
    assert result["completion_tokens"] == expected * 9000
    assert result["accuracy"]["voting"] == result["accuracy"]["half_all_prc"] == 1.0
    with session(tmp_path, resume=True) as cp:
        replay = curve.run_curve(cp, [toy()], spec, SyntheticPool(cp.control), "gemma", tmp_path,
            concurrency=1, invoke=lambda *a, **kw: pytest.fail("duplicate inference"))
    assert result == replay


def test_unknown_outcome_blocks_all_new_dispatch_on_resume(tmp_path):
    def lost(*args, **kwargs):
        raise TimeoutError("synthetic connection loss")
    with pytest.raises(UnknownCallOutcome), session(tmp_path) as cp:
        curve.run_curve(cp, [toy()], SPEC, SyntheticPool(cp.control), "gemma", tmp_path, concurrency=1, invoke=lost)
    with pytest.raises(UnknownCallOutcome), session(tmp_path, resume=True) as cp:
        curve.run_curve(cp, [toy()], SPEC, SyntheticPool(cp.control), "gemma", tmp_path, concurrency=1,
                        invoke=lambda *a, **kw: pytest.fail("ambiguous call resent"))


def test_corrupt_response_rejected_before_any_new_dispatch(tmp_path):
    jobs = curve.proposer_jobs([toy()], source="arc1", agents=10, reps=1, seed=116101)[:1]
    with session(tmp_path) as cp:
        curve.run_calls(cp, jobs, SyntheticPool(cp.control), "gemma", concurrency=1,
                        invoke=lambda job, **kw: fake_response(job))
    next((tmp_path / "checkpoints/responses").glob("*/*.json")).write_text("corrupt")
    with pytest.raises(CheckpointError), session(tmp_path, resume=True) as cp:
        curve.run_curve(cp, [toy()], SPEC, SyntheticPool(cp.control), "gemma", tmp_path,
                        invoke=lambda *a, **kw: pytest.fail("dispatch after corruption"))
