"""Interruption tests use synthetic responses, temporary storage, and no network."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.evolution.cooperation import static_institution
from evo_blackboard.experiments import cooperation_study as study
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointError, CheckpointSession, PauseRequested, UnknownCallOutcome,
    read_checkpoint, write_checkpoint,
)
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from evo_blackboard.genomes.cooperation import CooperationConfig, SealedProblem
from evo_blackboard.orchestration.cooperation import run_episode
from evo_blackboard.tests.test_cooperation_protocol import ScriptedClient, arc_problem, configuration
from evo_blackboard.tests.test_cooperation_study import fixture_partition, stub_episode


def response():
    return CompletionResponse(text='{"output": [[1]]}', prompt_tokens=23, completion_tokens=11,
        token_count_source="provider", provider_token_usage={"reasoning_tokens": 7})


def test_external_signal_handlers_survive_phase_completion_and_failed_entry(tmp_path):
    control = AllocationControl(CheckpointConfig())
    previous = signal.getsignal(signal.SIGUSR1)
    control.install_handlers()
    try:
        for phase in ("first", "second"):
            with CheckpointSession(tmp_path / phase, fingerprint="fixed", phase=phase,
                                   seed=1, config=control.config, control=control, handle_signals=False) as session:
                session.completed = True
            assert signal.getsignal(signal.SIGUSR1) == control._signal
        with pytest.raises(CheckpointError):
            with CheckpointSession(tmp_path / "first", fingerprint="changed", phase="first",
                                   seed=1, config=control.config, control=control, handle_signals=False, resume=True):
                pass
        assert signal.getsignal(signal.SIGUSR1) == control._signal
        os.kill(os.getpid(), signal.SIGUSR1)
        with pytest.raises(PauseRequested, match="SIGUSR1"):
            control.check()
    finally:
        control.restore_handlers()
    assert signal.getsignal(signal.SIGUSR1) == previous


def test_explicit_unlimited_allocation_still_handles_stop_signals(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    now = [0.0]
    config = CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0)
    control = AllocationControl(config, clock=lambda: now[0])
    now[0] = 10**9
    control.check(required_seconds=10**9)
    control._signal(signal.SIGUSR1, None)
    with pytest.raises(PauseRequested, match="SIGUSR1"):
        control.check()
    assert CheckpointConfig().wall_time_seconds == 172800


def test_unlimited_config_does_not_ignore_an_actual_scheduler_deadline(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_END_TIME", "1100")
    now = [0.0]
    control = AllocationControl(CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0),
                                clock=lambda: now[0], wall_clock=lambda: 1000)
    now[0] = 101
    with pytest.raises(PauseRequested, match="allocation_deadline"):
        control.check()


def session(root, *, resume=False, control=None, phase="calibrate", fingerprint="frozen"):
    return CheckpointSession(root, fingerprint=fingerprint, phase=phase, seed=7,
        config=CheckpointConfig(), resume=resume, control=control, handle_signals=False)


def test_response_replay_preserves_usage_and_never_calls_provider_again(tmp_path):
    request = {"prompt": "public task", "seed": 7}
    with session(tmp_path) as saved:
        first = saved.call("unit", "call", request=request, invoke=response, required_seconds=1)
        assert not first.replayed
    with session(tmp_path, resume=True) as saved:
        replay = saved.call("unit", "call", request=request,
                           invoke=lambda: pytest.fail("duplicate provider request"), required_seconds=1)
        assert replay.replayed and replay.response == first.response and replay.seconds == first.seconds
        assert saved.allocation == 2


def test_same_request_in_different_arms_does_not_share_samples(tmp_path):
    observed = []
    with session(tmp_path) as saved:
        for arm in ("full", "independent"):
            saved.call(arm, "call", request={"prompt": "same"},
                       invoke=lambda: (observed.append(1) or response()), required_seconds=1)
    assert len(observed) == 2


def test_replay_rejects_changed_request_fingerprint_or_seed(tmp_path):
    with session(tmp_path) as saved:
        saved.call("unit", "call", request={"seed": 7}, invoke=response, required_seconds=1)
    with session(tmp_path, resume=True) as saved:
        with pytest.raises(CheckpointError, match="request changed"):
            saved.call("unit", "call", request={"seed": 8}, invoke=response, required_seconds=1)
    with pytest.raises(CheckpointError, match="fingerprint"):
        with session(tmp_path, resume=True, fingerprint="changed"):
            pytest.fail("fingerprint mismatch accepted")


def test_corrupt_response_is_not_replayed(tmp_path):
    with session(tmp_path) as saved:
        saved.call("unit", "call", request={}, invoke=response, required_seconds=1)
    path = next((tmp_path / "responses").glob("*/*.json"))
    envelope = json.loads(path.read_text())
    envelope["payload"]["response"]["completion_tokens"] = 0
    path.write_text(json.dumps(envelope))
    with session(tmp_path, resume=True) as saved:
        with pytest.raises(CheckpointError, match="invalid checkpoint"):
            saved.call("unit", "call", request={}, invoke=lambda: pytest.fail("duplicate call"), required_seconds=1)


def test_atomic_checkpoint_keeps_old_value_if_publication_is_interrupted(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    write_checkpoint(path, {"generation": 1})
    def interrupt(*args):
        raise OSError("synthetic interruption before rename")
    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(OSError):
        write_checkpoint(path, {"generation": 2}, replace=True)
    assert read_checkpoint(path) == {"generation": 1}


def test_local_initialization_failure_does_not_leave_an_unknown_remote_request(tmp_path):
    def unavailable():
        raise FileNotFoundError("synthetic missing local configuration")
    with session(tmp_path) as saved:
        with pytest.raises(FileNotFoundError):
            saved.call("unit", "call", request={}, invoke=lambda: pytest.fail("provider called"),
                       required_seconds=1, prepare=unavailable)
    assert not list((tmp_path / "requests").glob("*/*.json"))
    with session(tmp_path, resume=True) as saved:
        result = saved.call("unit", "call", request={}, invoke=response, required_seconds=1)
        assert not result.replayed


def test_remote_error_details_are_not_exposed_by_checkpoint_diagnostics(tmp_path):
    def failed():
        raise RuntimeError("synthetic-sensitive-detail")
    with session(tmp_path) as saved:
        with pytest.raises(UnknownCallOutcome) as captured:
            saved.call("unit", "call", request={}, invoke=failed, required_seconds=1)
    rendered = "".join(traceback.format_exception(captured.value))
    assert "synthetic-sensitive-detail" not in rendered
    path = next((tmp_path / "request_errors").glob("*/*.json"))
    error = read_checkpoint(path)
    assert error["error_type"] == "RuntimeError"
    assert "synthetic-sensitive-detail" not in path.read_text()


def test_interrupted_trace_repair_never_removes_the_canonical_trace(tmp_path, monkeypatch):
    path = tmp_path / "trace.jsonl"
    original = b'{"complete": true}\n{"torn":'
    path.write_bytes(original)
    with session(tmp_path / "checkpoints", resume=True) as saved:
        with monkeypatch.context() as patch:
            def interrupt(*args):
                raise OSError("interrupted trace replacement")
            patch.setattr(os, "replace", interrupt)
            with pytest.raises(OSError):
                saved.repair_jsonl_tail(path)
        assert path.read_bytes() == original
        saved.repair_jsonl_tail(path)
        assert path.read_bytes() == b'{"complete": true}\n'
        assert all(backup.read_bytes() == original for backup in tmp_path.glob("trace.interrupted_*.jsonl"))


def test_exclusive_study_lock_covers_other_phases_and_is_released(tmp_path):
    with session(tmp_path):
        with pytest.raises(CheckpointError, match="another process"):
            with session(tmp_path, resume=True, phase="evolve"):
                pytest.fail("two simultaneous writers")
    with session(tmp_path, resume=True) as saved:
        assert saved.allocation == 2


def test_runtime_deadline_reserves_full_call_and_resets_for_next_allocation():
    now = [0.0]
    config = CheckpointConfig(wall_time_seconds=100, safety_margin_seconds=10)
    control = AllocationControl(config, clock=lambda: now[0])
    now[0] = 70
    control.check(required_seconds=19)
    with pytest.raises(PauseRequested, match="deadline"):
        control.check(required_seconds=20)
    next_allocation = AllocationControl(config, clock=lambda: now[0])
    next_allocation.check(required_seconds=20)


def test_scheduler_deadline_does_not_reset_when_a_later_phase_starts(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_END_TIME", "1000")
    config = CheckpointConfig(wall_time_seconds=172800, safety_margin_seconds=10)
    later_phase = AllocationControl(config, clock=lambda: 20.0, wall_clock=lambda: 950.0)
    later_phase.check(required_seconds=39)
    with pytest.raises(PauseRequested, match="deadline"):
        later_phase.check(required_seconds=40)
    assert later_phase.scheduler_deadline_unix == 1000


def test_signal_requests_graceful_stop_and_restores_original_handlers():
    original = signal.getsignal(signal.SIGUSR1)
    control = AllocationControl(CheckpointConfig())
    control.install_handlers()
    try:
        os.kill(os.getpid(), signal.SIGUSR1)
        with pytest.raises(PauseRequested, match="SIGUSR1"):
            control.check()
    finally:
        control.restore_handlers()
    assert signal.getsignal(signal.SIGUSR1) == original


@pytest.mark.parametrize("receipt_saved", [False, True])
def test_abrupt_process_exit_preserves_receipts_and_marks_unknown_calls(tmp_path, receipt_saved):
    code = """
import os, sys
from pathlib import Path
from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.experiments.checkpoint import CheckpointSession
from evo_blackboard.genomes.checkpoint import CheckpointConfig
def complete():
    if sys.argv[2] == 'no':
        os._exit(37)
    return CompletionResponse('saved', 20, 10, 'provider', {})
with CheckpointSession(Path(sys.argv[1]), fingerprint='frozen', phase='calibrate',
                       seed=7, config=CheckpointConfig(), handle_signals=False) as store:
    store.call('unit', 'call', request={'seed': 7}, invoke=complete, required_seconds=1)
    os._exit(37)
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path), "yes" if receipt_saved else "no"],
                            timeout=20, check=False, capture_output=True)
    assert result.returncode == 37, result.stderr.decode()
    with session(tmp_path, resume=True) as saved:
        def forbidden():
            pytest.fail("request was silently repeated")
        if receipt_saved:
            replay = saved.call("unit", "call", request={"seed": 7}, invoke=forbidden, required_seconds=1)
            assert replay.replayed and replay.response.text == "saved"
        else:
            with pytest.raises(UnknownCallOutcome, match="outcome unknown"):
                saved.call("unit", "call", request={"seed": 7}, invoke=forbidden, required_seconds=1)


class CountingClient(ScriptedClient):
    def __init__(self, control=None, stop_after=None):
        self.control = control
        self.stop_after = stop_after
        self.count = 0
        self.lock = threading.Lock()

    def complete_response(self, prompt, **kwargs):
        answer = super().complete_response(prompt, **kwargs)
        with self.lock:
            self.count += 1
            if self.count == self.stop_after:
                self.control.request_stop("synthetic allocation end")
        return answer


def test_interrupted_episode_rebuilds_blackboard_without_repeating_saved_calls(tmp_path):
    config = configuration()
    institution = static_institution("fully_connected", workers=2, seed=3)
    baseline_client = CountingClient()
    baseline = run_episode(arc_problem(), institution, config, client=baseline_client, seed=8,
                           trace_path=tmp_path / "baseline.jsonl")
    control = AllocationControl(config.checkpoint)
    first_client = CountingClient(control, stop_after=2)
    path = tmp_path / "resumed.jsonl"
    with pytest.raises(PauseRequested):
        with session(tmp_path / "checkpoint", control=control) as saved:
            run_episode(arc_problem(), institution, config, client=first_client, seed=8,
                        trace_path=path, checkpoint=saved, checkpoint_key="unit")
    second_client = CountingClient()
    with session(tmp_path / "checkpoint", resume=True) as saved:
        resumed = run_episode(arc_problem(), institution, config, client=second_client, seed=8,
                              trace_path=path, checkpoint=saved, checkpoint_key="unit")
    assert resumed.tokens == baseline.tokens and resumed.output == baseline.output
    assert first_client.count + second_client.count == baseline.calls
    assert resumed.metrics["replayed_calls"] == first_client.count
    assert resumed.metrics["coordination_fraction"] is None
    def logical_events(file):
        events = map(json.loads, file.read_text().splitlines())
        return [event["transition"] for event in events if event["event"] == "blackboard"]
    assert logical_events(path) == logical_events(tmp_path / "baseline.jsonl")
    assert list(tmp_path.glob("resumed.interrupted_*.jsonl"))


def test_final_verification_recovers_torn_append_and_completed_unit_is_idempotent(tmp_path, monkeypatch):
    config = configuration()
    institution = static_institution("solo", workers=1, seed=3)
    problem = SealedProblem(public=arc_problem(), answers=[[[4, 3]], [[6, 5]]],
                            source_fingerprint="synthetic", partition="calibration")
    original = study._score_committed
    def interrupted(*args, **kwargs):
        raise PauseRequested("interrupt between episode and external verification")
    monkeypatch.setattr(study, "_score_committed", interrupted)
    client = CountingClient()
    with pytest.raises(PauseRequested):
        with session(tmp_path / "checkpoint") as saved:
            study._episode_row(config, problem, institution, client=client, seed=8,
                directory=tmp_path, label="calibration", replicate=0, checkpoint=saved,
                mode="independent", single_call=True)
    calls = client.count
    trace = next((tmp_path / "traces").glob("*.jsonl"))
    with trace.open("a") as handle:
        handle.write('{"event": "external_final_verification"')
    monkeypatch.setattr(study, "_score_committed", original)
    with session(tmp_path / "checkpoint", resume=True) as saved:
        row = study._episode_row(config, problem, institution, client=client, seed=8,
            directory=tmp_path, label="calibration", replicate=0, checkpoint=saved,
            mode="independent", single_call=True)
        second = study._episode_row(config, problem, institution, client=client, seed=8,
            directory=tmp_path, label="calibration", replicate=0, checkpoint=saved,
            mode="independent", single_call=True)
    assert row == second and row["exact"] and client.count == calls
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert sum(e["event"] == "external_final_verification" for e in events) == 1


def test_operational_time_limit_does_not_change_scientific_fingerprint():
    config = configuration()
    altered = CooperationConfig.model_validate({**config.model_dump(), "checkpoint": {
        "wall_time_seconds": 3600, "safety_margin_seconds": 600}})
    assert study._fingerprint(config) == study._fingerprint(altered)
    assert config.checkpoint.wall_time_seconds == 48 * 3600


@pytest.mark.parametrize("generations", [2, 12])
def test_evolution_resume_preserves_generations_ranks_and_champions(tmp_path, monkeypatch, generations):
    initial = configuration()
    config = configuration(search={**initial.search.model_dump(), "generations": generations})
    monkeypatch.setattr(study, "load_partition", lambda cfg, partition, **k: fixture_partition(partition))
    monkeypatch.setattr(study, "_episode_row", stub_episode)
    baseline_dir, resumed_dir = tmp_path / "baseline", tmp_path / "resumed"
    baseline = study._evolve(config, client=object(), root=tmp_path, directory=baseline_dir,
                             manifest={}, calibration={"selected_level": 0})
    executed = set()
    # Include a pause inside G11 to cover recovery beyond single-digit generations.
    stop_after = (4 * config.search.population * config.search.tasks_per_generation
                  * (generations - 1) + 5)
    control = AllocationControl(config.checkpoint)
    def cached_stub(cfg, problem, institution, *, checkpoint, label, replicate, seed, **kwargs):
        checkpoint.control.check()
        key = study.digest([label, replicate, seed, problem.public.problem_id])
        identity = {"institution": institution.model_dump(), "seed": seed,
                    "problem": problem.model_dump(), "arm": label}
        row = checkpoint.load_value(key, "rows", identity=identity)
        if row is not None:
            return row
        assert key not in executed, "completed unit executed twice"
        executed.add(key)
        row = stub_episode(cfg, problem, institution, label=label, replicate=replicate, seed=seed)
        checkpoint.save_value(key, "rows", row, identity=identity)
        if len(executed) == stop_after:
            checkpoint.control.request_stop("synthetic partial generation")
        return row
    monkeypatch.setattr(study, "_episode_row", cached_stub)
    with pytest.raises(PauseRequested):
        with session(tmp_path / "checkpoint", phase="evolve", control=control) as saved:
            study._evolve(config, client=object(), root=tmp_path, directory=resumed_dir,
                manifest={}, calibration={"selected_level": 0}, checkpoint=saved)
    assert len(list(resumed_dir.glob("generation_*_g0.json"))) == 4
    assert len(list(resumed_dir.glob("generation_*.json"))) == 4 * (generations - 1)
    with session(tmp_path / "checkpoint", phase="evolve", resume=True) as saved:
        resumed = study._evolve(config, client=object(), root=tmp_path, directory=resumed_dir,
            manifest={}, calibration={"selected_level": 0}, checkpoint=saved)
    assert resumed == baseline
    assert len(executed) == (config.search.replicates * (4 * config.search.generations
        * config.search.population * config.search.tasks_per_generation
        + (5 * config.search.population + 6) * config.dataset.validation_count))
    for original in baseline_dir.glob("generation_*.json"):
        assert original.read_bytes() == (resumed_dir / original.name).read_bytes()


def test_later_phase_checks_published_summary_against_durable_checkpoint(tmp_path):
    summary = {"passed": True, "selected_level": 0}
    with session(tmp_path) as saved:
        saved.save_value("phase", "summaries", summary,
                         identity={"fingerprint": "frozen", "phase": "calibrate"})
    with session(tmp_path, phase="evolve") as saved:
        study._check_phase_summary(saved, "calibrate", summary)
        with pytest.raises(CheckpointError, match="differs"):
            study._check_phase_summary(saved, "calibrate", {**summary, "selected_level": 1})


def test_pause_and_resume_phase_publishes_no_duplicate_rows_or_extra_calls(tmp_path, monkeypatch):
    config = configuration()
    monkeypatch.setattr(study, "arc_partition_ids", lambda *a, **k: {})
    monkeypatch.setattr(study, "_fingerprint", lambda *a: "fixed")
    institution = static_institution("solo", workers=1, seed=3)
    problem = SealedProblem(public=arc_problem(), answers=[[[4, 3]], [[6, 5]]],
                            source_fingerprint="synthetic", partition="calibration")
    def calibration(cfg, *, client, directory, checkpoint, **kwargs):
        for index in range(2):
            study._episode_row(cfg, problem, institution, client=client, seed=8 + index,
                directory=directory, label="fixture", replicate=index, checkpoint=checkpoint,
                mode="independent", single_call=True)
        return {"passed": True, "selected_level": 0, "problems": []}
    monkeypatch.setattr(study, "_calibrate", calibration)
    control = AllocationControl(config.checkpoint)
    first = CountingClient(control, stop_after=1)
    with pytest.raises(PauseRequested):
        study.execute_phase(config, "calibrate", root=tmp_path, client=first, control=control)
    progress = read_checkpoint(tmp_path / config.output_dir / "checkpoints/calibrate_progress.json")
    assert progress["status"] == "paused"
    second = CountingClient()
    summary = study.execute_phase(config, "calibrate", root=tmp_path, client=second, resume=True)
    assert first.count + second.count == 2
    assert len((summary.parent / "episodes.jsonl").read_text().splitlines()) == 2
    monkeypatch.setattr(study, "_make_live_client", lambda *a: pytest.fail("client constructed for completed phase"))
    assert study.execute_phase(config, "calibrate", root=tmp_path, resume=True) == summary
    assert len((summary.parent / "episodes.jsonl").read_text().splitlines()) == 2
    trace = next((summary.parent / "traces").glob("*.jsonl"))
    trace.write_bytes(trace.read_bytes() + b'{"unexpected": true}\n')
    with pytest.raises(CheckpointError, match="trace changed"):
        study.execute_phase(config, "calibrate", root=tmp_path, resume=True)


def test_resume_cli_requires_explicit_execution(monkeypatch):
    config = Path(__file__).resolve().parents[1] / "configs/cooperation/arc_luna_v1.toml"
    monkeypatch.setattr(sys, "argv", ["cooperation_study", "--config", str(config), "--resume"])
    with pytest.raises(SystemExit):
        study.main()
