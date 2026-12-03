"""Multiple manual replicas: offline policy, draining and legacy lineage."""
from datetime import datetime
import json
from zoneinfo import ZoneInfo

import pytest

from evo_blackboard.experiments.checkpoint import AllocationControl
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos import elastic, multi_gpu_control as multi, operator_control as legacy
from scripts.a16_cerberos.runtime import SchedulerUnavailable


MANIFEST = {"base_gpu_uuid": "base", "schedule": {"timezone": "America/Santiago", "drain_minutes": 30},
            "replicas": [{"uuid": uuid, "port": i + 1} for i, uuid in enumerate(("base", "one", "two", "night"))]}


def now(time):
    return datetime.fromisoformat("2026-10-03T" + time).replace(tzinfo=ZoneInfo("America/Santiago"))


@pytest.fixture
def controller(tmp_path, monkeypatch):
    monkeypatch.setattr(elastic, "check_scheduler_idle", lambda: "verified idle")
    allocation = AllocationControl(CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0))
    pool = elastic.ReplicaPool(allocation, capacity=1)
    pool.replicas["base"] = elastic.Replica("base", 1, base=True, ready=True)
    controller = multi.MultiGPUController(tmp_path, MANIFEST, pool)
    def start(spec, **kwargs):
        pool.replicas[spec["uuid"]] = elastic.Replica(spec["uuid"], spec["port"], ready=True, **kwargs)
    monkeypatch.setattr(controller, "start_replica", start)
    yield controller
    controller.events.close()


@pytest.mark.parametrize("clock", ["07:00", "12:00", "23:59"])
def test_three_daytime_gpus_persist_with_correct_roles(controller, clock):
    multi.write_resources(controller.root, MANIFEST, manual_uuids=["one", "two"])
    controller.tick(now(clock))
    assert set(controller.pool.replicas) == {"base", "one", "two"}
    with controller.pool.lease() as a, controller.pool.lease() as b, controller.pool.lease() as c:
        assert {a.uuid, b.uuid, c.uuid} == {"base", "one", "two"}
    status = json.loads((controller.root / "status.json").read_text())
    assert status["manual_extra_uuids"] == ["one", "two"]
    assert sorted(r["role"] for r in status["replicas"]) == ["base", "manual", "manual"]


def test_midnight_expand_morning_drains_only_night_replicas(controller):
    multi.write_resources(controller.root, MANIFEST, manual_uuids=["one", "two"])
    controller.tick(now("00:00"))
    assert set(controller.pool.replicas) == {"base", "one", "two", "night"}
    night = controller.pool.replicas["night"]
    night.active = 1
    controller.tick(now("06:30"))
    assert not night.accepting and all(controller.pool.replicas[u].accepting for u in ("base", "one", "two"))
    controller.tick(now("07:00"))
    assert night.active == 1 and "night" in controller.pool.replicas
    night.active = 0
    controller.tick(now("07:01"))
    assert set(controller.pool.replicas) == {"base", "one", "two"}


def test_retire_one_manual_finishes_admitted_calls_and_blocks_night_readdition(controller):
    multi.write_resources(controller.root, MANIFEST, manual_uuids=["one", "two"])
    controller.tick(now("12:00"))
    target = controller.pool.replicas["two"]
    target.active = 1
    multi.write_resources(controller.root, MANIFEST, retire="two")
    controller.tick(now("12:01"))
    assert not target.accepting and target.active == 1
    target.active = 0
    controller.tick(now("12:02"))
    controller.tick(now("00:00"))
    assert set(controller.pool.replicas) == {"base", "one", "night"}
    assert multi.read_resources(controller.root, MANIFEST).blocked == {"two"}


def test_legacy_resource_commands_remain_immutable_and_resume_with_revision_lineage(tmp_path):
    legacy.write_resources(tmp_path, MANIFEST, add="one")
    previous = (tmp_path / "operator_resources.json").read_bytes()
    assert multi.read_resources(tmp_path, MANIFEST).manual == {"one": None}
    command = multi.write_resources(tmp_path, MANIFEST, manual_uuids=["one", "two"])
    assert command["revision"] == 2
    assert previous == (tmp_path / "operator_resources.json").read_bytes()
    assert multi.read_resources(tmp_path, MANIFEST).manual == {"one": None, "two": None}
    assert [p.name for p in sorted((tmp_path / "operator_commands").glob("*.json"))] == ["000001.json", "000002.json"]


@pytest.mark.parametrize("values", [["base"], ["one", "one"], ["unknown"]])
def test_invalid_roster_rejected_before_any_command_is_published(tmp_path, values):
    with pytest.raises(ValueError):
        multi.write_resources(tmp_path, MANIFEST, manual_uuids=values)
    assert not (tmp_path / "operator_resources_v2.json").exists()
    assert not (tmp_path / "operator_commands").exists()


def test_outage_blocks_three_gpus_and_recovers_current_morning_policy(controller, monkeypatch):
    multi.write_resources(controller.root, MANIFEST, manual_uuids=["one", "two"])
    controller.tick(now("00:00"))
    def unavailable():
        raise SchedulerUnavailable("connectivity")
    monkeypatch.setattr(elastic, "check_scheduler_idle", unavailable)
    controller.tick(now("07:00"))
    assert controller.pool.scheduler_suspended and controller.pool.control.stop_reason is None
    assert controller.fault is None
    monkeypatch.setattr(elastic, "check_scheduler_idle", lambda: "verified idle")
    controller.tick(now("07:00"))
    assert not controller.pool.scheduler_suspended
    assert set(controller.pool.replicas) == {"base", "one", "two"}


def test_replacing_roster_blocks_removed_gpu_without_changing_kept_manuals(tmp_path):
    multi.write_resources(tmp_path, MANIFEST, manual_uuids=["one", "two"])
    multi.write_resources(tmp_path, MANIFEST, manual_uuids=["one"])
    resources = multi.read_resources(tmp_path, MANIFEST)
    assert resources.manual == {"one": None} and resources.blocked == {"two"}


def test_stop_request_prevents_extra_launches(controller):
    multi.write_resources(controller.root, MANIFEST, manual_uuids=["one", "two"])
    controller.pool.control.request_stop("operator_stop")
    controller.tick(now("00:00"))
    assert set(controller.pool.replicas) == {"base"}
