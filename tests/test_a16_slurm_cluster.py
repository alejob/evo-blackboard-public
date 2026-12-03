"""Auxiliary ownership, admission and persistence-aware release; no GPUs/API."""
from datetime import datetime
import getpass
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from evo_blackboard.experiments.checkpoint import AllocationControl
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos import elastic, slurm_cluster as cluster


def manifest():
    return {"replicas": [{"uuid": str(i), "port": 18210+i, "index_at_preparation": i} for i in range(8)],
            "base_gpu_uuid": "0", "schedule": {"timezone": "America/Santiago", "drain_minutes": 30}}


def record():
    return {"job_id": "42", "manifest_sha256": "digest", "generation": "gen", "uuid": "1", "port": 18211, "gpu_index": 1}


def allocation():
    return f"JobId=42 JobState=RUNNING NodeList=cerberos UserId={getpass.getuser()}(1) AllocTRES=cpu=8,gres/gpu=1 GresDetail=gpu(IDX:1)"


@pytest.mark.parametrize("field,value", [("manifest_sha256", "other"), ("generation", "other"),
                                        ("uuid", "foreign"), ("port", 123), ("gpu_index", 7)])
def test_foreign_or_changed_helper_cannot_attach(field, value):
    with pytest.raises(RuntimeError):
        cluster.validate_registration({**record(), field: value}, manifest(), "digest", "gen", allocation())


def test_ownership_and_allocated_gpu_are_checked():
    assert cluster.validate_registration(record(), manifest(), "digest", "gen", allocation())["uuid"] == "1"
    with pytest.raises(RuntimeError):
        cluster.validate_registration(record(), manifest(), "digest", "gen", allocation().replace("IDX:1", "IDX:3"))
    with pytest.raises(RuntimeError):
        cluster.validate_registration(record(), manifest(), "digest", "gen", allocation().replace("RUNNING", "PENDING"))


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "10")
    m = manifest()
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    allocation_control = AllocationControl(CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0))
    pool = elastic.ReplicaPool(allocation_control)
    controller = cluster.ClusterController(tmp_path, {**m, "replicas": [m["replicas"][0]]}, pool)
    controller.generation = "gen"
    controller.digest = "digest"
    yield controller
    controller.events.close()


def test_release_waits_for_response_persistence_lease(controller):
    controller.attach(record(), allocation())
    replica = controller.pool.replicas["1"]
    replica.ready = True
    with controller.pool.lease() as leased:
        assert leased is replica
        controller.stop_replica(replica)
        assert "1" in controller.pool.replicas
        assert not replica.accepting
        assert not (controller.directory / "release_42.json").exists()
    controller.stop_replica(replica)
    assert "1" not in controller.pool.replicas
    assert json.loads((controller.directory / "release_42.json").read_text())["active_requests"] == 0


def test_same_gpu_cannot_be_attached_twice(controller):
    controller.attach(record(), allocation())
    with pytest.raises(RuntimeError, match="same GPU"):
        controller.attach(record(), allocation())


def test_allocation_end_stops_new_admission_and_requests_clean_pause(controller, monkeypatch):
    controller.attach(record(), allocation())
    replica = controller.pool.replicas["1"]
    replica.ready = True
    controller.jobs = {"42": {"slot": 0}}
    (controller.directory / "42.json").write_text(json.dumps({**record(), "state": "draining"}))
    monkeypatch.setattr(controller, "scheduler_ready", lambda: True)
    monkeypatch.setattr(cluster.base.AllocatedController, "tick", lambda *args: None)
    controller.tick(datetime.now(ZoneInfo("America/Santiago")))
    assert not replica.accepting
    assert controller.pool.control.stop_reason == "signal_SIGUSR1"


def test_queued_job_without_registration_never_gets_a_lease(controller, monkeypatch):
    controller.jobs = {"42": {"slot": 0}}
    monkeypatch.setattr(controller, "scheduler_ready", lambda: True)
    monkeypatch.setattr(cluster.base.AllocatedController, "tick", lambda *args: None)
    controller.tick(datetime.now(ZoneInfo("America/Santiago")))
    assert not controller.pool.replicas
