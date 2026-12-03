"""Offline transition gates and ambiguous launch recovery; never use GPUs."""
import fcntl
import errno
import json
from types import SimpleNamespace

import pytest

from evo_blackboard.experiments.checkpoint import atomic_json, write_checkpoint
from scripts.a16_cerberos import chain
from scripts.a16_cerberos.prepare_successor import successor_manifest
from scripts.a16_cerberos.runtime import sha256


def test_port_handoff_waits_for_socket_release_without_launching(tmp_path):
    attempts, sleeps, closed = [], [], []
    def reserve(ports):
        attempts.append(ports)
        if len(attempts) < 3:
            assert not (tmp_path / "chain_state.json").exists()
            raise OSError(errno.EADDRINUSE, "synthetic TIME_WAIT or occupied listener")
        return [SimpleNamespace(close=lambda: closed.append(True))]
    chain.wait_for_base_port(tmp_path, 18210, reserve=reserve, sleep=sleeps.append)
    assert len(attempts) == 3 and sleeps == [15, 15] and closed == [True]
    assert json.loads((tmp_path / "port_handoff.json").read_text())["state"] == "base_port_bindable"


def test_unexpected_port_error_blocks_transition_without_retry(tmp_path):
    def reserve(ports):
        raise OSError(errno.EACCES, "synthetic permission error")
    with pytest.raises(OSError):
        chain.wait_for_base_port(tmp_path, 18210, reserve=reserve,
                                 sleep=lambda *args: pytest.fail("unexpected error retried"))


@pytest.fixture
def predecessor(tmp_path):
    root = tmp_path / "parent"
    root.mkdir()
    curves = [{"name": f"curve10_{name}", "agents": 10, "expected_calls": 2}
              for name in ("arc1", "arc1_mid", "arc2")]
    atomic_json(root / "manifest.json", {"curves": curves})
    atomic_json(root / "status.json", {"fault": None, "stop_reason": None, "replicas": []})
    (root / "events.jsonl").write_text(json.dumps({"event": "registered_curves_completed"}) + "\n")
    for spec in curves:
        out = root / "runs" / spec["name"]
        summary = {"agents": 10, "calls": 2, "expected_calls": 2}
        atomic_json(out / "summary.json", summary)
        write_checkpoint(out / "checkpoints/curve_progress.json",
                         {"stage": "published", "status": "completed", "summary": summary})
        for kind in ("requests", "responses"):
            for slot in range(2):
                atomic_json(out / f"checkpoints/{kind}/aa/{slot}.json", {})
    return {"predecessor_root": str(root), "predecessor_manifest_sha256": sha256(root / "manifest.json")}


def test_wait_for_controller_even_if_publications_already_exist(predecessor):
    from pathlib import Path
    root = Path(predecessor["predecessor_root"])
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with chain.predecessor_gate(predecessor) as publications:
            assert publications is None
    with chain.predecessor_gate(predecessor) as publications:
        assert len(publications) == 3
        with (root / "controller.lock").open("a") as lock:
            with pytest.raises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("problem", ["fault", "pause", "replica", "missing_response", "unpublished", "event", "manifest"])
def test_incomplete_or_failed_predecessor_never_passes(predecessor, problem):
    from pathlib import Path
    root = Path(predecessor["predecessor_root"])
    status = json.loads((root / "status.json").read_text())
    if problem == "fault":
        status["fault"] = "server exited"
    elif problem == "pause":
        status["stop_reason"] = "unknown_call_requires_audit"
    elif problem == "replica":
        status["replicas"] = [{"active_requests": 0}]
    elif problem == "missing_response":
        (root / "runs/curve10_arc2/checkpoints/responses/aa/0.json").unlink()
    elif problem == "unpublished":
        write_checkpoint(root / "runs/curve10_arc2/checkpoints/curve_progress.json",
                         {"stage": "proposals", "status": "running"}, replace=True)
    elif problem == "event":
        (root / "events.jsonl").write_text("")
    else:
        (root / "manifest.json").write_text("{}")
    atomic_json(root / "status.json", status, replace=True)
    with pytest.raises(RuntimeError), chain.predecessor_gate(predecessor):
        pytest.fail("failed predecessor passed")


def test_registration_has_fresh_size_and_no_inherited_screen_or_recovery_metadata(tmp_path):
    old = {"max_model_len": 65536, "server_args": ["--max-model-len", "65536"],
           "decoding": {"temperature": 1., "attempts_per_task": 4}, "recovery": {"anything": 1},
           "curves": [{"name": f"curve10_{name}", "tasks": tasks, "reps": 3, "agents": 10, "seed": 116101 + i}
                      for i, (name, tasks) in enumerate((("arc1", 48), ("arc1_mid", 51), ("arc2", 59)))],
           "scientific_registration": {"recovery": {}}, "previous_responses_reused": 2943}
    new = successor_manifest(old, tmp_path / "new", tmp_path / "old", "hash")
    assert new["attempts"] == 48348
    assert [c["expected_calls"] for c in new["curves"]] == [14688, 15606, 18054]
    assert all(c["agents"] == 25 and c["reps"] == 3 for c in new["curves"])
    assert "recovery" not in new and "recovery" not in new["scientific_registration"]
    assert "attempts_per_task" not in new["decoding"] and new["previous_responses_reused"] == 0
    assert old["decoding"]["attempts_per_task"] == 4


@pytest.mark.parametrize("exit_code", [0, 75, 1])
def test_launch_intent_prevents_automatic_repeat_and_preserves_latest_gpu_policy(tmp_path, monkeypatch, exit_code):
    parent, root = tmp_path / "parent", tmp_path / "next"
    parent.mkdir()
    (root / "logs").mkdir(parents=True)
    atomic_json(parent / "operator_resources_v2.json", {"revision": 7})
    monkeypatch.setattr(chain, "verify_successor", lambda *args: {})
    monkeypatch.setattr(chain.runpy, "run_path", lambda *args: {"read_resources": lambda *args: None})
    plan = {"predecessor_root": str(parent), "controller": "operators/v3/multi_gpu_control.py"}
    sent = []
    def run(command, **kwargs):
        sent.append(command)
        assert json.loads((root / "chain_state.json").read_text())["state"] == "launch_started"
        return SimpleNamespace(returncode=exit_code)
    assert chain.launch_successor(root, plan, [], run=run) == exit_code
    assert json.loads((root / "operator_resources_v2.json").read_text())["revision"] == 7
    state = json.loads((root / "chain_state.json").read_text())
    assert state["state"] == ("completed" if exit_code == 0 else "blocked")
    with pytest.raises(RuntimeError, match="already attempted"):
        chain.launch_successor(root, plan, [], run=run)
    assert len(sent) == 1 and "--resume" not in sent[0]


def test_death_after_launch_intent_cannot_repeat_calls(tmp_path, monkeypatch):
    parent, root = tmp_path / "parent", tmp_path / "next"
    parent.mkdir()
    (root / "logs").mkdir(parents=True)
    atomic_json(parent / "operator_resources_v2.json", {"revision": 1})
    monkeypatch.setattr(chain, "verify_successor", lambda *args: {})
    monkeypatch.setattr(chain.runpy, "run_path", lambda *args: {"read_resources": lambda *args: None})
    plan = {"predecessor_root": str(parent), "controller": "operator.py"}
    def death(*args, **kwargs):
        raise KeyboardInterrupt("synthetic watcher death")
    with pytest.raises(KeyboardInterrupt):
        chain.launch_successor(root, plan, [], run=death)
    with pytest.raises(RuntimeError, match="already attempted"):
        chain.launch_successor(root, plan, [], run=lambda *args, **kw: pytest.fail("duplicate launch"))
