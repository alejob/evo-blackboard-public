"""Synthetic scheduler outage, whole-wave context admission and immutable import."""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import subprocess
import threading
from zoneinfo import ZoneInfo

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.experiments.checkpoint import (
    CheckpointError, CheckpointSession, PauseRequested, UnknownCallOutcome,
    content_hash, read_checkpoint, write_checkpoint,
)
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos import curve, elastic, operator_control as ops, recovery, runtime
from scripts.a16_cerberos.context import ContextGuard
from test_a16_elastic_curve import SPEC, SyntheticPool, control, fake_response, toy


class Tokenizer:
    def __init__(self, length=100):
        self.length = length
        self.seen = []

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=True, add_generation_prompt=True, return_dict=False, enable_thinking=True)
        self.seen.append(messages)
        return [1] * self.length


def make_session(path, manifest, spec=SPEC, *, resume=False):
    return CheckpointSession(path / "runs" / spec["name"] / "checkpoints",
        fingerprint=content_hash({"registration": manifest["scientific_registration"], "curve": spec}),
        phase="curve", seed=spec["seed"], config=CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0),
        control=control(), resume=resume, handle_signals=False)


def reject():
    body = {"error": {"code": 400, "type": "BadRequestError",
                      "message": "max_tokens exceeds the model context length"}}
    return CompletionResponse(json.dumps(body), 0, 0, "provider", {})


@pytest.fixture
def parent(tmp_path, monkeypatch):
    root = tmp_path / "parent"
    root.mkdir()
    spec = {**SPEC, "task_fingerprints": {toy().problem_id: content_hash(toy().model_dump())}}
    manifest = {"curves": [spec], "condition": "old", "max_model_len": 49152,
                "served_model": "gemma", "scientific_registration": {"condition": "old"}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(recovery, "tasks_for", lambda *a: [toy()])
    # Independent blind controls isolate these fixtures from posted proposals.
    rejected_seed = curve.stable_seed("a12bg", spec["seed"], 10, toy().problem_id, 0, 0)
    length_seed = curve.stable_seed("a12bg", spec["seed"], 10, toy().problem_id, 0, 1)
    def invoke(job, **kwargs):
        if job.payload["seed"] == rejected_seed:
            return reject()
        response = fake_response(job)
        if job.payload["seed"] == length_seed:
            body = json.loads(response.text)
            body["choices"][0]["finish_reason"] = "length"
            body["usage"]["completion_tokens"] = 32768
            return CompletionResponse(json.dumps(body), 100, 32768, "provider", body["usage"])
        return response
    with make_session(root, manifest, spec) as cp:
        curve.run_curve(cp, [toy()], spec, SyntheticPool(cp.control), "gemma", root / "runs" / spec["name"],
                        concurrency=1, invoke=invoke)
    return root, manifest


def destination(tmp_path, parent, audit):
    old_root, old = parent
    root = tmp_path / "recovery"
    root.mkdir()
    manifest = {**old, "condition": "new", "max_model_len": 65536,
                "scientific_registration": {"condition": "new", "parent": audit["parent_manifest_sha256"]},
                "checkpoint": {"wall_time_seconds": None, "safety_margin_seconds": 0},
                "recovery": {**audit, "parent_condition": "old", "parent_max_model_len": 49152}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root, manifest


def test_context_overflow_checks_entire_wave_before_any_api_intent(tmp_path):
    manifest = {"scientific_registration": {}}
    jobs = curve.proposer_jobs([toy()], source="arc1", agents=10, reps=1, seed=SPEC["seed"])
    with pytest.raises(PauseRequested), make_session(tmp_path, manifest) as cp:
        curve.run_calls(cp, jobs, SyntheticPool(cp.control), "gemma", context_guard=ContextGuard(Tokenizer(32769), 65536),
                        invoke=lambda *a, **k: pytest.fail("overflow dispatched"))
    cp_root = tmp_path / "runs" / SPEC["name"] / "checkpoints"
    assert not list((cp_root / "requests").glob("*/*.json"))
    report = read_checkpoint(cp_root / "curve_progress.json")["context_preflight"]
    assert len(report["overflows"]) == 10 and report["output_budget"] == 32768


def test_exact_context_boundary_preserves_payload_and_replays_without_inference(tmp_path):
    manifest = {"scientific_registration": {}}
    jobs = curve.proposer_jobs([toy()], source="arc1", agents=10, reps=1, seed=SPEC["seed"])[:1]
    seen = []
    def invoke(job, **kwargs):
        seen.append(job.payload)
        return fake_response(job)
    with make_session(tmp_path, manifest) as cp:
        curve.run_calls(cp, jobs, SyntheticPool(cp.control), "gemma", context_guard=ContextGuard(Tokenizer(32768), 65536), invoke=invoke)
    with make_session(tmp_path, manifest, resume=True) as cp:
        curve.run_calls(cp, jobs, SyntheticPool(cp.control), "gemma", context_guard=ContextGuard(Tokenizer(32768), 65536),
                        invoke=lambda *a, **k: pytest.fail("duplicate inference"))
    assert seen == [jobs[0].payload("gemma")]


def test_board_wave_overflow_preserves_completed_proposals(tmp_path):
    manifest = {"scientific_registration": {}}
    class BoardTokenizer(Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            self.length = 40000 if "synthetic reasoning" in messages[0]["content"] else 100
            return super().apply_chat_template(messages, **kwargs)
    sent = []
    def invoke(job, **kwargs):
        sent.append(job.payload)
        return fake_response(job)
    with pytest.raises(PauseRequested), make_session(tmp_path, manifest) as cp:
        curve.run_curve(cp, [toy()], SPEC, SyntheticPool(cp.control), "gemma", tmp_path,
                        context_guard=ContextGuard(BoardTokenizer(), 65536), invoke=invoke)
    assert len(sent) == 10
    with make_session(tmp_path, manifest, resume=True) as cp:
        result = curve.run_curve(cp, [toy()], SPEC, SyntheticPool(cp.control), "gemma", tmp_path,
                                 context_guard=ContextGuard(Tokenizer(), 65536), invoke=invoke)
    assert len(sent) == 42 and result["completion_tokens"] == 42 * 9000


def test_unexpected_server_context_error_is_saved_but_never_scored(tmp_path):
    manifest = {"scientific_registration": {}}
    jobs = curve.proposer_jobs([toy()], source="arc1", agents=1, reps=1, seed=SPEC["seed"])
    with pytest.raises(PauseRequested), make_session(tmp_path, manifest) as cp:
        curve.run_calls(cp, jobs, SyntheticPool(cp.control), "gemma", context_guard=ContextGuard(Tokenizer(), 65536),
                        invoke=lambda *a, **k: reject())
    cp_root = tmp_path / "runs" / SPEC["name"] / "checkpoints"
    assert len(list((cp_root / "responses").glob("*/*.json"))) == 1
    assert not list((cp_root / "calls").glob("*/*.json"))


def test_import_replays_valid_responses_retries_only_known_rejection_and_keeps_length_out(tmp_path, parent):
    old_root, old = parent
    before = {str(p.relative_to(old_root)): p.read_bytes() for p in old_root.rglob("*.json")}
    units, audit = recovery.inspect_parent(old_root, old)
    assert audit["responses_audited"] == 42 and audit["inherited_responses"] == 41
    assert audit["excluded_context_rejections"] == 1 and audit["unknown_outcomes"] == 0
    root, manifest = destination(tmp_path, parent, audit)
    recovery.import_units(root, manifest, units)
    cp_root = root / "runs" / old["curves"][0]["name"] / "checkpoints"
    assert len(list((cp_root / "responses").glob("*/*.json"))) == 41
    for u in units:
        if not u.excluded:
            assert (cp_root / "responses" / u.response_path.relative_to(u.response_path.parent.parent)).read_bytes() == u.response_path.read_bytes()
    sent = []
    def invoke(job, **kwargs):
        sent.append(job.payload)
        return fake_response(job)
    with make_session(root, manifest, old["curves"][0], resume=True) as cp:
        result = curve.run_curve(cp, [toy()], old["curves"][0], SyntheticPool(cp.control), "gemma", root,
            context_guard=ContextGuard(Tokenizer(), 65536), serving_origin={"condition": "new", "max_model_len": 65536}, invoke=invoke)
    assert len(sent) == 1 and sent[0] == next(u.identity["payload"] for u in units if u.excluded)
    assert result["calls"] == 42 and result["length_outs"] == 1
    assert result["completion_tokens"] == 41 * 9000 + 32768
    assert result["sample_origin_counts"] == {"old": 41, "new": 1}
    assert not result["homogeneous_serving_condition"]
    assert json.loads((root / "rows.jsonl").read_text())["mixed_serving_origins"]
    assert before == {str(p.relative_to(old_root)): p.read_bytes() for p in old_root.rglob("*.json")}


def test_interrupted_import_resumes_before_dispatch_without_duplicate_or_changed_pair(tmp_path, parent):
    old_root, old = parent
    units, audit = recovery.inspect_parent(old_root, old)
    root, manifest = destination(tmp_path, parent, audit)
    def interrupt(unit):
        raise RuntimeError("interrupted import")
    with pytest.raises(RuntimeError):
        recovery.import_units(root, manifest, units, after_pair=interrupt)
    recovery.import_units(root, manifest, units)
    recovery.import_units(root, manifest, units)
    with make_session(root, manifest, old["curves"][0], resume=True) as cp:
        curve.audit_saved_calls(cp)
        assert len(list(cp.values("calls"))) == len(list(cp.values("origins"))) == 41


@pytest.mark.parametrize("defect", ["unknown", "corrupt", "orphan", "changed_identity"])
def test_parent_audit_blocks_before_import_for_any_ambiguous_or_corrupt_member(parent, defect):
    root, manifest = parent
    cp = root / "runs" / manifest["curves"][0]["name"] / "checkpoints"
    response = next((cp / "responses").glob("*/*.json"))
    error = CheckpointError
    if defect == "unknown":
        response.unlink()
        error = UnknownCallOutcome
    elif defect == "corrupt":
        response.write_text("broken")
    elif defect == "orphan":
        (cp / "requests" / response.relative_to(cp / "responses")).unlink()
    else:
        identity = read_checkpoint(cp / "identity.json")
        write_checkpoint(cp / "identity.json", {**identity, "seed": -1}, replace=True)
    with pytest.raises(error):
        recovery.inspect_parent(root, manifest)


def test_parent_active_writer_blocks_readonly_import(parent):
    root, manifest = parent
    with make_session(root, manifest, manifest["curves"][0], resume=True):
        with pytest.raises(CheckpointError, match="active writer"):
            with recovery.parent_locks(root, manifest):
                pytest.fail("concurrent import admitted")


@pytest.mark.parametrize("change", ["completion_tokens", "code", "type", "message"])
def test_only_known_zero_token_context_rejections_can_be_reissued(change):
    response = asdict(reject())
    body = json.loads(response["text"])
    if change == "completion_tokens":
        response[change] = 1
    elif change == "message":
        body["error"][change] = "invalid schema"
    else:
        body["error"][change] = 503 if change == "code" else "OtherError"
    response["text"] = json.dumps(body)
    assert not recovery.context_rejection(response)


def test_vllm_actual_context_message_is_known_but_conflicting_usage_blocks_retry():
    response = asdict(reject())
    body = json.loads(response["text"])
    body["error"]["message"] = (
        "This model's maximum context length is 49152 tokens. However, you requested 32768 output tokens "
        "and your prompt contains at least 16385 input tokens, for a total of at least 49153 tokens. "
        "Please reduce the length of the input prompt or the number of requested output tokens. "
        "(parameter=input_tokens, value=16385)")
    response["text"] = json.dumps(body)
    assert recovery.context_rejection(response)
    body["usage"] = {"completion_tokens": 1}
    response["text"] = json.dumps(body)
    assert not recovery.context_rejection(response)


@pytest.mark.parametrize("failure", [subprocess.CalledProcessError(1, "scontrol"), subprocess.TimeoutExpired("scontrol", 5)])
def test_slurm_transport_failures_are_retryable_and_probe_timeout_is_bounded(monkeypatch, failure):
    def unavailable(*a, **kwargs):
        assert kwargs["timeout"] == 5 and kwargs["stderr"] == subprocess.PIPE
        raise failure
    monkeypatch.setattr(runtime.subprocess, "check_output", unavailable)
    with pytest.raises(runtime.SchedulerUnavailable):
        runtime.check_scheduler_idle()


@pytest.mark.parametrize("state", ["NodeName=cerberos State=DOWN+DRAIN CPUAlloc=1 AllocTRES=cpu=1",
                                    "NodeName=other State=DRAIN CPUAlloc=0 AllocTRES=",
                                    "NodeName=cerberos State=DRAIN CPUAlloc=0", "invalid"])
def test_verified_allocation_or_malformed_slurm_output_is_fail_closed(monkeypatch, state):
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **k: state)
    with pytest.raises(RuntimeError, match="direct launch refused"):
        runtime.check_scheduler_idle()


def test_outage_suspends_all_replicas_but_preserves_inflight_then_reapplies_morning_policy(tmp_path, monkeypatch):
    manifest = {"base_gpu_uuid": "base", "schedule": {"timezone": "America/Santiago", "drain_minutes": 30},
                "replicas": [{"uuid": "base", "port": 1}, {"uuid": "manual", "port": 2}, {"uuid": "night", "port": 3}]}
    ops.write_resources(tmp_path, manifest, add="manual")
    pool = elastic.ReplicaPool(control(), capacity=1)
    pool.replicas = {"base": elastic.Replica("base", 1, base=True, ready=True),
                     "manual": elastic.Replica("manual", 2, ready=True),
                     "night": elastic.Replica("night", 3, ready=True)}
    controller = ops.OperatorController(tmp_path, manifest, pool)
    def unavailable():
        raise runtime.SchedulerUnavailable("temporary connectivity")
    monkeypatch.setattr(elastic, "check_scheduler_idle", unavailable)
    monkeypatch.setattr(controller, "start_replica", lambda *a, **k: pytest.fail("unverified GPU started"))
    morning = datetime(2026, 10, 2, 7, tzinfo=ZoneInfo("America/Santiago"))
    with pool.lease() as inflight:
        controller.tick(morning)
        controller.tick(morning)
        assert inflight.active == 1 and pool.control.stop_reason is None and pool.scheduler_suspended
    admitted = threading.Event()
    def waiting():
        with pool.lease() as replica:
            assert replica.uuid in ("base", "manual")
            admitted.set()
    waiter = threading.Thread(target=waiting, daemon=True)
    waiter.start()
    assert not admitted.wait(0.05)
    monkeypatch.setattr(elastic, "check_scheduler_idle", lambda: "verified idle")
    controller.tick(morning)
    assert admitted.wait(1)
    waiter.join(1)
    assert set(pool.replicas) == {"base", "manual"} and not pool.scheduler_suspended
    events = [json.loads(l)["event"] for l in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events.count("scheduler_unavailable") == 2 and events.count("scheduler_recovered") == 1
    controller.events.close()


def test_stop_during_scheduler_outage_unblocks_waiting_workers(tmp_path, monkeypatch):
    pool = elastic.ReplicaPool(control())
    pool.scheduler_suspended = True
    pool.replicas["base"] = elastic.Replica("base", 1, base=True, ready=True)
    pool.control.request_stop("operator_stop")
    with pytest.raises(PauseRequested, match="operator_stop"):
        with pool.lease():
            pytest.fail("work dispatched after stop")


@pytest.mark.parametrize("temporary", [True, False])
def test_controller_loop_retries_transport_failure_but_drains_verified_allocation(tmp_path, monkeypatch, temporary):
    pool = elastic.ReplicaPool(control())
    pool.replicas["base"] = elastic.Replica("base", 1, base=True, ready=True)
    controller = elastic.Controller(tmp_path, {"schedule": {"timezone": "America/Santiago", "drain_minutes": 30}, "replicas": []}, pool)
    def probe():
        if temporary:
            raise runtime.SchedulerUnavailable("temporary")
        raise RuntimeError("verified external allocation")
    monkeypatch.setattr(elastic, "check_scheduler_idle", probe)
    monkeypatch.setattr(controller.closed, "wait", lambda seconds: controller.closed.set())
    controller.loop()
    assert (pool.control.stop_reason is None) is temporary
    assert (controller.fault is None) is temporary
    assert pool.scheduler_suspended is temporary
    controller.events.close()


def test_execution_readiness_rejects_unknown_outcome_before_any_server_start(tmp_path, parent):
    old_root, old = parent
    units, audit = recovery.inspect_parent(old_root, old)
    root, manifest = destination(tmp_path, parent, audit)
    recovery.import_units(root, manifest, units)
    (root / "recovery_ready.json").write_text(json.dumps({"manifest_sha256": runtime.sha256(root / "manifest.json"), "inference_calls": 0}))
    recovery.verify_ready(root, manifest)
    cp = root / "runs" / old["curves"][0]["name"] / "checkpoints"
    next((cp / "responses").glob("*/*.json")).unlink()
    with pytest.raises(UnknownCallOutcome):
        recovery.verify_ready(root, manifest)
