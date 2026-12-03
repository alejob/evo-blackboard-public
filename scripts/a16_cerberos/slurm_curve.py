"""Run the frozen curves within owned Slurm GPUs and resume clean allocations."""
from __future__ import annotations

import argparse
from copy import deepcopy
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT if (MODULE_ROOT / "evo_blackboard").is_dir()
                       else MODULE_ROOT / "source"))
from evo_blackboard.experiments.checkpoint import AllocationControl, PauseRequested, atomic_json, content_hash, read_checkpoint
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos import elastic
from scripts.a16_cerberos.curve import run_registered_curves
from scripts.a16_cerberos.runtime import SchedulerUnavailable, sha256, verify_files


def allocation_fields(text: str, job_id: str, username: str) -> dict:
    fields = dict(re.findall(r"(\w+)=([^\s]*)", text))
    if (fields.get("JobId") != job_id or fields.get("JobState") != "RUNNING"
            or fields.get("NodeList") != "cerberos"
            or fields.get("UserId", "").split("(")[0] != username):
        raise RuntimeError("Slurm allocation is not a running owned Cerberos job")
    if not re.search(r"(?:^|,)gres/gpu=1(?:,|$)", fields.get("AllocTRES", "")):
        raise RuntimeError("This operator requires exactly one allocated GPU under the current QoS")
    return fields


def allocation_guard() -> str:
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or not job_id.isdigit():
        raise RuntimeError("An owned Slurm allocation is required")
    try:
        text = subprocess.check_output(["scontrol", "show", "job", job_id, "-o"],
                                       text=True, stderr=subprocess.PIPE, timeout=5)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise SchedulerUnavailable(f"Slurm allocation probe unavailable: {type(exc).__name__}") from None
    allocation_fields(text, job_id, getpass.getuser())
    return text.strip()


def assigned_manifest(frozen: dict, indices: str) -> dict:
    if not re.fullmatch(r"\d+", indices):
        raise RuntimeError("Expected one explicit physical SLURM_JOB_GPUS index")
    ids = [int(i) for i in indices.split(",")]
    if len(set(ids)) != 1:
        raise RuntimeError("Duplicate allocated GPU indices")
    selected = [r for r in frozen["replicas"] if r["index_at_preparation"] in ids]
    if len(selected) != 1:
        raise RuntimeError("Allocated GPUs do not match the registered hardware inventory")
    selected.sort(key=lambda r: (r["uuid"] != frozen["base_gpu_uuid"], r["port"]))
    m = deepcopy(frozen)
    m.update(replicas=selected, base_gpu_uuid=selected[0]["uuid"],
             gpu_uuids=[r["uuid"] for r in selected], ports=[r["port"] for r in selected],
             endpoints=[f"http://127.0.0.1:{r['port']}/v1/chat/completions" for r in selected])
    return m


def audit_requeue(root: Path, manifest: dict, reason: str | None) -> None:
    if reason not in ("signal_SIGUSR1", "allocation_deadline"):
        raise RuntimeError("Only clean allocation-expiry pauses may requeue automatically")
    audit_saved_outcomes(root, manifest)


def audit_saved_outcomes(root: Path, manifest: dict) -> None:
    """Read-only gate before loading any model or submitting helpers."""
    for spec in manifest["curves"]:
        cp = root / "runs" / spec["name"] / "checkpoints"
        requests = {str(p.relative_to(cp / "requests")) for p in (cp / "requests").glob("*/*.json")}
        responses = {str(p.relative_to(cp / "responses")) for p in (cp / "responses").glob("*/*.json")}
        if requests != responses:
            raise RuntimeError("Unpaired outcomes block automatic Slurm continuation")
        for name in responses:
            response = read_checkpoint(cp / "responses" / name)
            request = read_checkpoint(cp / "requests" / name)
            if request["request_hash"] != content_hash(request["request"]) or response["request_hash"] != request["request_hash"]:
                raise RuntimeError("Saved response does not match its request")


class AllocatedController(elastic.Controller):
    """The owned GPU is permanent for this allocation; no foreign GPUs."""
    def start(self) -> None:
        allocation_guard()
        for spec in self.manifest["replicas"]:
            self.start_replica(spec, base=True)
        self.publish_status(__import__("datetime").datetime.now(self.zone))
        self.thread.start()

    def publish_status(self, now) -> None:
        super().publish_status(now)
        path = self.root / "status.json"
        status = json.loads(path.read_text())
        status.update(slurm_job_id=os.environ["SLURM_JOB_ID"], execution="slurm_allocated",
                      allocated_gpu_indices=os.environ["SLURM_JOB_GPUS"],
                      night_expansion="separate_allocations_required; direct_expansion_disabled")
        atomic_json(path, status, replace=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    frozen = json.loads((root / "manifest.json").read_text())
    verify_files(root, frozen, full_weights=True)
    allocation = allocation_guard()
    manifest = assigned_manifest(frozen, os.environ.get("SLURM_JOB_GPUS", ""))
    job_id = os.environ["SLURM_JOB_ID"]
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    atomic_json(root / f"slurm_allocation_{job_id}_{restart}.json", {
        "source_host": "cerberos", "artifact_root": str(root), "job_id": job_id,
        "allocation": allocation, "assigned_replicas": manifest["replicas"],
        "manifest_sha256": sha256(root / "manifest.json"), "operator_sha256": sha256(Path(__file__)),
        "started_unix": time.time(), "scientific_registration_unchanged": True,
        "night_expansion": "requires_separate_slurm_allocations",
        "signal_reserve_seconds": 7200})
    # Replace only the operational gate, requiring ownership instead of DRAIN.
    elastic.check_scheduler_idle = allocation_guard
    paused = False
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        control = AllocationControl(CheckpointConfig(**manifest["checkpoint"]))
        control.install_handlers()
        pool = elastic.ReplicaPool(control, manifest["active_requests_per_replica"])
        controller = AllocatedController(root, manifest, pool)
        try:
            try:
                audit_saved_outcomes(root, frozen)
            except BaseException as exc:
                atomic_json(root / "startup_blocked.json", {"source_host": "cerberos",
                    "artifact_root": str(root), "job_id": job_id, "reason": type(exc).__name__,
                    "detail": str(exc), "unix_seconds": time.time(), "gpu_models_loaded": 0}, replace=True)
                controller.fault = exc
                control.request_stop("startup_checkpoint_audit_failed")
                raise
            controller.start()
            resume = any((root / "runs" / spec["name"] / "checkpoints/identity.json").exists()
                         for spec in manifest["curves"])
            run_registered_curves(root, manifest, pool, controller, resume=resume)
            if controller.fault:
                raise controller.fault
            controller.event("registered_curves_completed")
        except PauseRequested:
            paused = True
        finally:
            controller.close()
            control.restore_handlers()
    if paused:
        audit_requeue(root, manifest, control.stop_reason)
        atomic_json(root / f"slurm_requeue_{job_id}_{restart}.json", {
            "reason": control.stop_reason, "responses_persisted": True, "unix_seconds": time.time()})
        subprocess.run(["scontrol", "requeue", job_id], check=True)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
