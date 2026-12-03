"""Offline operational overrides: safe drain, live removal, unchanged base."""
from datetime import datetime
import json
from zoneinfo import ZoneInfo

import pytest

from evo_blackboard.experiments.checkpoint import AllocationControl
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos import elastic, operator_control as ops


MANIFEST = {
    "base_gpu_uuid": "base",
    "schedule": {"timezone": "America/Santiago", "drain_minutes": 30},
    "replicas": [{"uuid": "base", "port": 1}, {"uuid": "manual", "port": 2},
                 {"uuid": "night", "port": 3}],
}
EXPIRY = "2026-10-02T07:00:00-03:00"


def now(time):
    return datetime.fromisoformat("2026-10-02T" + time).replace(tzinfo=ZoneInfo("America/Santiago"))


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setattr(elastic, "check_scheduler_idle", lambda: None)
    control = AllocationControl(CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0))
    pool = elastic.ReplicaPool(control, capacity=1)
    pool.replicas["base"] = elastic.Replica("base", 1, base=True, ready=True)
    controller = ops.OperatorController(tmp_path, MANIFEST, pool)

    def fake_start(spec, **kwargs):
        pool.replicas[spec["uuid"]] = elastic.Replica(spec["uuid"], spec["port"], ready=True, **kwargs)

    monkeypatch.setattr(controller, "start_replica", fake_start)
    yield controller
    controller.events.close()


def test_daytime_add_routes_calls_to_both_replicas(controller):
    ops.write_resources(controller.root, MANIFEST, add="manual", until=EXPIRY)
    controller.tick(now("18:00"))  # Expiry is past; use the previous day below.
    assert set(controller.pool.replicas) == {"base"}
    previous_day = datetime.fromisoformat("2026-10-01T18:00:00-03:00")
    controller.tick(previous_day)
    assert set(controller.pool.replicas) == {"base", "manual"}
    with controller.pool.lease() as first:
        with controller.pool.lease() as second:
            assert {first.uuid, second.uuid} == {"base", "manual"}
    status = json.loads((controller.root / "status.json").read_text())
    assert status["operator_revision"] == 1
    assert [r["role"] for r in status["replicas"]] == ["base", "manual"]


@pytest.mark.parametrize("time,accepting,present", [
    ("06:29", True, True), ("06:30", False, True), ("06:59", False, True),
    ("07:00", False, False), ("12:00", False, False),
])
def test_expiry_preserves_original_morning_drain(controller, time, accepting, present):
    ops.write_resources(controller.root, MANIFEST, add="manual", until=EXPIRY)
    replica = elastic.Replica("manual", 2, ready=True)
    controller.pool.replicas["manual"] = replica
    controller.tick(now(time))
    assert replica.accepting is accepting
    assert ("manual" in controller.pool.replicas) is present
    assert controller.pool.replicas["base"].accepting


def test_expired_replica_finishes_lease_before_retirement(controller):
    ops.write_resources(controller.root, MANIFEST, add="manual", until=EXPIRY)
    base = controller.pool.replicas["base"]
    extra = elastic.Replica("manual", 2, ready=True)
    controller.pool.replicas["manual"] = extra
    with controller.pool.lease():
        with controller.pool.lease() as inflight:
            assert inflight is extra
            controller.tick(now("07:00"))
            assert extra.active == 1 and not extra.accepting
            assert extra.ready and "manual" in controller.pool.replicas
        assert extra.active == 0
        controller.tick(now("07:00"))
        assert list(controller.pool.replicas) == ["base"] and base.ready


def test_permanent_manual_survives_morning_while_night_replica_retires(controller):
    ops.write_resources(controller.root, MANIFEST, add="manual")
    controller.pool.replicas["manual"] = elastic.Replica("manual", 2, ready=True)
    controller.pool.replicas["night"] = elastic.Replica("night", 3, ready=True)
    controller.tick(now("07:00"))
    assert set(controller.pool.replicas) == {"base", "manual"}
    assert all(r.accepting for r in controller.pool.replicas.values())


def test_live_removal_drains_and_prevents_nighttime_readdition(controller):
    ops.write_resources(controller.root, MANIFEST, add="manual")
    controller.tick(now("00:00"))
    extra = controller.pool.replicas["manual"]
    extra.active = 1
    ops.write_resources(controller.root, MANIFEST, clear=True)
    controller.tick(now("00:01"))
    assert extra.active == 1 and not extra.accepting and extra.ready
    extra.active = 0
    controller.tick(now("00:02"))
    controller.tick(now("00:03"))
    assert set(controller.pool.replicas) == {"base", "night"}
    assert controller.pool.replicas["base"].ready
    assert ops.read_resources(controller.root, MANIFEST).blocked == {"manual"}
    events = [json.loads(line) for line in (controller.root / "events.jsonl").read_text().splitlines()]
    assert [e["revision"] for e in events if e["event"] == "operator_resources_applied"] == [1, 2]
    assert [e["uuid"] for e in events if e["event"] == "stop_replica"] == ["manual"]


def test_readmission_unblocks_manually_retired_gpu(tmp_path):
    ops.write_resources(tmp_path, MANIFEST, add="manual")
    ops.write_resources(tmp_path, MANIFEST, clear=True)
    ops.write_resources(tmp_path, MANIFEST, add="manual")
    assert ops.read_resources(tmp_path, MANIFEST).blocked == set()
    commands = sorted((tmp_path / "operator_commands").glob("*.json"))
    assert [json.loads(p.read_text())["revision"] for p in commands] == [1, 2, 3]


@pytest.mark.parametrize("kwargs", [
    {"add": "base"}, {"add": "unknown"}, {"add": "manual", "until": "2026-10-02T07:00:00"},
])
def test_invalid_overrides_cannot_publish_a_command(tmp_path, kwargs):
    with pytest.raises(ValueError):
        ops.write_resources(tmp_path, MANIFEST, **kwargs)
    assert not (tmp_path / "operator_resources.json").exists()
    assert not (tmp_path / "operator_commands").exists()


def test_corrupt_live_control_refuses_mutation_before_changing_admission(controller):
    (controller.root / "operator_resources.json").write_text('{"format":"invalid"}')
    with pytest.raises(ValueError):
        controller.tick(now("18:00"))
    assert controller.pool.replicas["base"].accepting


def test_stop_request_prevents_starting_new_replicas(controller):
    ops.write_resources(controller.root, MANIFEST, add="manual")
    controller.pool.control.request_stop("graceful_stop")
    controller.tick(now("00:00"))
    assert list(controller.pool.replicas) == ["base"]
