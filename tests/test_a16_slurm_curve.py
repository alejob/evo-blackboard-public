import pytest
from scripts.a16_cerberos.slurm_curve import allocation_fields, assigned_manifest, audit_requeue


def test_only_owned_running_one_gpu_allocation_passes():
    text = "JobId=17 JobState=RUNNING NodeList=cerberos UserId=owner(100) AllocTRES=cpu=8,gres/gpu=1"
    assert allocation_fields(text, "17", "owner")["JobId"] == "17"
    for bad in (text.replace("owner", "someone"), text.replace("RUNNING", "PENDING"),
                text.replace("gpu=1", "gpu=3"), text.replace("cerberos", "other")):
        with pytest.raises(RuntimeError):
            allocation_fields(bad, "17", "owner")


def test_gpu_assignment_retains_scientific_registration_and_excludes_unallocated_gpus():
    original = {"replicas": [{"index_at_preparation": i, "uuid": str(i), "port": 18210+i} for i in range(8)],
                "base_gpu_uuid": "1", "scientific_registration": {"seed": 42}}
    selected = assigned_manifest(original, "4")
    assert {r["uuid"] for r in selected["replicas"]} == {"4"}
    assert selected["scientific_registration"] == original["scientific_registration"]
    assert len(original["replicas"]) == 8
    for invalid in ("0,0,1", "0,1", "0-2", "99"):
        with pytest.raises(RuntimeError):
            assigned_manifest(original, invalid)


def test_manual_stops_and_unknown_calls_never_requeue(tmp_path):
    m = {"curves": [{"name": "curve25"}]}
    with pytest.raises(RuntimeError):
        audit_requeue(tmp_path, m, "signal_SIGTERM")
    audit_requeue(tmp_path, m, "signal_SIGUSR1")
    p = tmp_path / "runs/curve25/checkpoints/requests/aa/one.json"
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    with pytest.raises(RuntimeError, match="Unpaired"):
        audit_requeue(tmp_path, m, "signal_SIGUSR1")


def test_startup_audit_blocks_before_starting_any_model(tmp_path, monkeypatch):
    import json
    import sys
    from scripts.a16_cerberos import slurm_curve as operator
    m = {"curves": [{"name": "curve25"}], "checkpoint": {"wall_time_seconds": None, "safety_margin_seconds": 0},
         "schedule": {"timezone": "America/Santiago", "drain_minutes": 30}, "replicas": [], "active_requests_per_replica": 8}
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    p = tmp_path / "runs/curve25/checkpoints/requests/aa/one.json"
    p.parent.mkdir(parents=True)
    p.write_text("{}")
    monkeypatch.setenv("SLURM_JOB_ID", "17")
    monkeypatch.setenv("SLURM_JOB_GPUS", "0")
    monkeypatch.setattr(sys, "argv", ["operator", "--root", str(tmp_path)])
    monkeypatch.setattr(operator, "verify_files", lambda *a, **kw: None)
    monkeypatch.setattr(operator, "allocation_guard", lambda: "owned")
    monkeypatch.setattr(operator, "assigned_manifest", lambda frozen, indices: frozen)
    monkeypatch.setattr(operator.elastic, "check_scheduler_idle", operator.elastic.check_scheduler_idle)
    monkeypatch.setattr(operator.AllocatedController, "start", lambda *a: pytest.fail("model started before audit"))
    with pytest.raises(RuntimeError, match="Unpaired"):
        operator.main()
    assert json.loads((tmp_path / "startup_blocked.json").read_text())["gpu_models_loaded"] == 0
    assert json.loads((tmp_path / "status.json").read_text())["fault"]
