"""Night boundaries and durable release through the real replica policy."""
from datetime import datetime
import json
from zoneinfo import ZoneInfo

from test_a16_slurm_cluster import controller, record, allocation
from scripts.a16_cerberos import elastic, slurm_cluster as cluster


def at(hour, minute=0, day=8):
    return datetime(2026, 10, day, hour, minute, tzinfo=ZoneInfo("America/Santiago"))


def register(controller, role="night_helper"):
    controller.jobs["42"] = {"slot": 2, "role": role, "night_date": "2026-10-08"}
    controller.attach(record(), allocation())
    controller.pool.replicas["1"].ready = True
    (controller.directory / "42.json").write_text(json.dumps({**record(), "state": "ready"}))


def test_midnight_submits_five_once_and_repeats_next_night(controller, monkeypatch):
    (controller.directory / "parent.json").write_text("{}")
    submitted = []
    def submit(slot, role, date):
        submitted.append((slot, role, date))
        controller.jobs[str(slot)] = {"slot": slot, "role": role, "night_date": date}
    monkeypatch.setattr(controller, "submit_helper", submit)
    monkeypatch.setattr(controller, "release_unattached", lambda job: (
        controller.directory / f"release_{job}.json").write_text("{}"))
    controller.night_tick(at(23, day=7))
    assert not submitted
    controller.night_tick(at(0))
    controller.night_tick(at(0, 10))
    assert len(submitted) == 5
    controller.night_tick(at(6, 30))
    assert all((controller.directory / f"release_{j}.json").exists() for j in controller.jobs)
    controller.night_tick(at(0, day=9))
    assert len(submitted) == 10
    assert len({s[0] for s in submitted}) == 10


def test_night_finishes_persistence_lease_after_seven_daytime_keeps_running(controller, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_GPUS", "0")
    register(controller)
    monkeypatch.setattr(controller, "scheduler_ready", lambda: True)
    monkeypatch.setattr(controller, "start_replica", lambda *args, **kwargs: None)
    replica = controller.pool.replicas["1"]
    manual = elastic.Replica("0", 18210, base=True, ready=True)
    controller.pool.replicas["0"] = manual
    # Force the lease onto the night replica.
    manual.accepting = False
    with controller.pool.lease() as leased:
        assert leased is replica
        controller.tick(at(6, 30))
        assert not replica.accepting
        assert manual.accepting
        controller.tick(at(7))
        assert "1" in controller.pool.replicas
        assert not (controller.directory / "release_42.json").exists()
        assert controller.pool.control.stop_reason is None
    controller.tick(at(7, 1))
    assert "1" not in controller.pool.replicas
    assert (controller.directory / "release_42.json").exists()
    controller.tick(at(7, 2))  # Ready registration cannot reattach a retired server.
    assert "1" not in controller.pool.replicas
    assert manual.accepting


def test_late_startup_is_released_before_attachment(controller, monkeypatch):
    controller.jobs["42"] = {"slot": 2, "role": "night_helper", "night_date": "2026-10-08"}
    (controller.directory / "42.json").write_text(json.dumps({**record(), "state": "ready"}))
    monkeypatch.setattr(controller, "scheduler_ready", lambda: True)
    monkeypatch.setattr(cluster, "job_fields", lambda job: {"JobState": "RUNNING"})
    monkeypatch.setattr(cluster.base.AllocatedController, "tick", lambda *args: None)
    controller.tick(at(6, 30))
    assert not controller.pool.replicas
    assert (controller.directory / "release_42.json").exists()


def test_only_owned_pending_night_job_is_cancelled(controller, monkeypatch):
    controller.jobs = {"42": {"slot": 2, "role": "night_helper", "night_date": "2026-10-08"},
                       "43": {"slot": 0, "role": "manual_helper"}}
    monkeypatch.setattr(cluster, "job_fields", lambda job: {"JobState": "PENDING"})
    cancelled = []
    monkeypatch.setattr(cluster.subprocess, "run", lambda args, **kwargs: cancelled.append(args))
    controller.night_tick(at(6, 30))
    controller.night_tick(at(7))
    assert cancelled == [["scancel", "42"]]
    assert not (controller.directory / "release_43.json").exists()
