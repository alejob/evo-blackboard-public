"""Three daytime Slurm replicas, expanding to eight from midnight to 07:00."""
from __future__ import annotations

import argparse
from datetime import datetime
import errno
import getpass
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slurm_curve as base
from evo_blackboard.experiments.checkpoint import AllocationControl, atomic_json
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos import elastic
from scripts.a16_cerberos.runtime import reserve_ports, sha256, verify_files


def wait_port(port: int, check=lambda: None) -> None:
    while True:
        check()
        try:
            sockets = reserve_ports([port])
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            time.sleep(5)
        else:
            for sock in sockets:
                sock.close()
            return


def job_fields(job_id: str) -> dict:
    text = subprocess.check_output(["scontrol", "show", "job", job_id, "-o"],
                                  text=True, stderr=subprocess.PIPE, timeout=5)
    fields = dict(re.findall(r"(\w+)=([^\s]*)", text))
    if fields.get("JobId") != job_id or fields.get("UserId", "").split("(")[0] != getpass.getuser():
        raise RuntimeError("Auxiliary job ownership mismatch")
    return fields


def validate_registration(record: dict, frozen: dict, digest: str, generation: str, allocation: str) -> dict:
    base.allocation_fields(allocation, record["job_id"], getpass.getuser())
    if record.get("manifest_sha256") != digest or record.get("generation") != generation:
        raise RuntimeError("Auxiliary registration belongs to a different study or allocation")
    candidates = [r for r in frozen["replicas"]
                  if r["uuid"] == record.get("uuid") and r["port"] == record.get("port")
                  and r["index_at_preparation"] == record.get("gpu_index")]
    if len(candidates) != 1:
        raise RuntimeError("Auxiliary GPU/port is outside the registered inventory")
    fields = dict(re.findall(r"(\w+)=([^\s]*)", allocation))
    detail = fields.get("GresDetail", "")
    # SLURM_JOB_GPUS is captured by the owner inside its allocation; Slurm's
    # detailed GPU indices, when reported, provide an additional independent check.
    indices = re.search(r"IDX:([0-9,-]+)", detail)
    if indices and indices[1].isdigit() and int(indices[1]) != record["gpu_index"]:
        raise RuntimeError("Auxiliary allocation GPU differs from its registration")
    return candidates[0]


class ClusterController(base.AllocatedController):
    def __init__(self, root, manifest, pool):
        super().__init__(root, manifest, pool)
        self.frozen = json.loads((root / "manifest.json").read_text())
        self.digest = sha256(root / "manifest.json")
        self.generation = f"{os.environ['SLURM_JOB_ID']}_{os.environ.get('SLURM_RESTART_COUNT','0')}_{time.time_ns()}"
        self.directory = root / "slurm_helpers" / self.generation
        self.directory.mkdir(parents=True)
        self.jobs: dict[str, dict] = {}
        self.external: dict[str, dict] = {}
        self.accept_helpers = True
        self.night_enabled = True
        self.night_retry_at: dict[str, float] = {}
        self.submission_sequence = 2

    def start(self) -> None:
        for spec in self.manifest["replicas"]:
            wait_port(spec["port"], self.pool.control.check)
        super().start()
        parent = {"generation": self.generation, "controller_pid": os.getpid(),
                  "parent_job_id": os.environ["SLURM_JOB_ID"], "manifest_sha256": self.digest}
        atomic_json(self.directory / "parent.json", parent)
        for slot in range(2):
            self.pool.control.check()
            self.submit_helper(slot, "manual_helper")

    def submit_helper(self, slot: int, role: str, night_date: str | None = None) -> None:
        comment = f"gemma25_aux_{self.generation}_{slot}"
        intent = {"slot": slot, "role": role, "night_date": night_date,
                  "comment": comment, "unix_seconds": time.time()}
        atomic_json(self.directory / f"submission_intent_{slot}.json", intent)
        try:
            result = subprocess.run(["sbatch", "--parsable", "--comment=" + comment,
                str(Path(__file__).with_name("helper.sbatch")), str(self.root), self.generation,
                str(slot)], text=True, capture_output=True, timeout=15)
        except subprocess.TimeoutExpired as exc:
            # Submission could have succeeded: never retry an ambiguous intent.
            raise RuntimeError("Ambiguous helper submission timeout; review required") from exc
        if result.returncode:
            self.event("helper_submission_failed", **intent, stderr=result.stderr)
            atomic_json(self.directory / f"submission_failure_{slot}.json", {**intent, "stderr": result.stderr})
            return
        job = result.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError("Ambiguous auxiliary submission; review required")
        self.jobs[job] = {**intent, "job_id": job}
        atomic_json(self.directory / f"submitted_{slot}.json", {**intent, "job_id": job})
        self.event("helper_submitted", **intent, job_id=job)

    def release_unattached(self, job: str) -> None:
        atomic_json(self.directory / f"release_{job}.json", {
            "job_id": job, "active_requests": 0, "unix_seconds": time.time()}, replace=True)
        try:
            fields = job_fields(job)
            if fields.get("JobState") == "PENDING":
                subprocess.run(["scancel", job], check=True, timeout=5)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass

    def night_tick(self, now: datetime) -> None:
        policy = elastic.schedule(now, drain_minutes=self.manifest["schedule"]["drain_minutes"])
        night_date = now.date().isoformat()
        for job, item in list(self.jobs.items()):
            if item.get("role") != "night_helper":
                continue
            if (self.directory / f"release_{job}.json").exists():
                continue
            attached = any(r["job_id"] == job for r in self.external.values())
            if not attached and (not policy["admit_extras"] or item["night_date"] != night_date):
                self.release_unattached(job)
        if (not self.night_enabled or not policy["admit_extras"] or not self.accept_helpers
                or self.pool.control.stop_reason is not None or not (self.directory / "parent.json").exists()):
            return
        active = [j for j, item in self.jobs.items() if item.get("role") == "night_helper"
                  and not (self.directory / f"release_{j}.json").exists()]
        if len(active) >= 5 or now.timestamp() < self.night_retry_at.get(night_date, 0):
            return
        self.night_retry_at[night_date] = now.timestamp() + 300
        for _ in range(5 - len(active)):
            self.pool.control.check()
            slot = self.submission_sequence
            self.submission_sequence += 1
            self.submit_helper(slot, "night_helper", night_date)

    def attach(self, record: dict, allocation: str) -> None:
        spec = validate_registration(record, self.frozen, self.digest, self.generation, allocation)
        if spec["uuid"] in self.pool.replicas:
            raise RuntimeError("Two jobs claim the same GPU")
        role = self.jobs.get(record["job_id"], {}).get("role", "manual_helper")
        record = {**record, "role": role}
        replica = elastic.Replica(spec["uuid"], spec["port"], base=role != "night_helper")
        with self.pool.condition:
            self.external[replica.uuid] = record
            self.pool.replicas[replica.uuid] = replica
        self.event("auxiliary_attached", job_id=record["job_id"], uuid=replica.uuid, port=replica.port)

    def tick(self, now) -> None:
        if not self.scheduler_ready():
            self.publish_status(now)
            return
        # Read submissions from disk: the controller thread may race with start's
        # two sbatch calls, but never sees a partial atomic receipt.
        for path in self.directory.glob("submitted_*.json"):
            item = json.loads(path.read_text())
            self.jobs.setdefault(item["job_id"], item)
        self.night_tick(now)
        for job in list(self.jobs):
            if (self.directory / f"release_{job}.json").exists():
                continue
            path = self.directory / f"{job}.json"
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            existing = record.get("uuid") in self.external
            state = record.get("state")
            if state == "draining" and existing:
                self.pool.set_accepting(self.pool.replicas[record["uuid"]], False)
                self.pool.control.request_stop("signal_SIGUSR1")
            elif state == "ready" and not existing and self.accept_helpers and self.pool.control.stop_reason is None:
                try:
                    text = subprocess.check_output(["scontrol", "show", "job", job, "-o"],
                        text=True, stderr=subprocess.PIPE, timeout=5)
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                    raise base.SchedulerUnavailable("Auxiliary allocation probe timed out") from exc
                self.attach(record, text)
            elif state in ("failed", "stopped") and existing:
                raise RuntimeError("An attached Slurm helper stopped unexpectedly")
        super().tick(now)
        if self.pool.control.stop_reason is not None:
            for replica in list(self.pool.replicas.values()):
                self.pool.set_accepting(replica, False)

    def stop_replica(self, replica) -> None:
        record = self.external.get(replica.uuid)
        if record is None:
            super().stop_replica(replica)
            return
        self.pool.set_accepting(replica, False)
        if replica.active:
            return
        atomic_json(self.directory / f"release_{record['job_id']}.json",
                    {"job_id": record["job_id"], "active_requests": 0, "unix_seconds": time.time()}, replace=True)
        super().stop_replica(replica)
        self.external.pop(replica.uuid, None)

    def close(self) -> None:
        self.accept_helpers = False
        super().close()
        # Handle jobs that were queued or still starting and never attached.
        for job in self.jobs:
            self.release_unattached(job)

    def publish_status(self, now) -> None:
        super().publish_status(now)
        path = self.root / "status.json"
        status = json.loads(path.read_text())
        status.update(execution="slurm_allocated_cluster", helper_generation=self.generation,
                      helper_jobs=[j for j in self.jobs if not (self.directory / f"release_{j}.json").exists()],
                      requested_total_gpus=8 if self.night_enabled and elastic.schedule(now)["admit_extras"] else 3,
                      night_expansion="enabled_via_owned_slurm_jobs" if self.night_enabled else "disabled",
                      night_policy={"daytime_gpus": 3, "maximum_gpus": 8, "expand": "00:00",
                                    "drain": "06:30", "retire": "07:00", "repeat_daily": True,
                                    "inflight_policy": "finish_and_persist_before_retiring"})
        for replica in status["replicas"]:
            record = self.external.get(replica["uuid"])
            replica["slurm_job_id"] = record["job_id"] if record else os.environ["SLURM_JOB_ID"]
            replica["role"] = record["role"] if record else "primary"
        atomic_json(path, status, replace=True)


def helper(root: Path, generation: str, slot: int) -> int:
    frozen = json.loads((root / "manifest.json").read_text())
    verify_files(root, frozen, full_weights=True)
    base.allocation_guard()
    manifest = base.assigned_manifest(frozen, os.environ.get("SLURM_JOB_GPUS", ""))
    spec = manifest["replicas"][0]
    job = os.environ["SLURM_JOB_ID"]
    directory = root / "slurm_helpers" / generation
    parent = json.loads((directory / "parent.json").read_text())
    release = directory / f"release_{job}.json"
    work = directory / f"server_{job}"
    for name in ("logs", "metrics"):
        (work / name).mkdir(parents=True, exist_ok=True)
    (work / ".venv").symlink_to((root / ".venv").resolve(), target_is_directory=True)
    control = AllocationControl(CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0))
    control.install_handlers()
    pool = elastic.ReplicaPool(control)
    elastic.check_scheduler_idle = base.allocation_guard
    controller = elastic.Controller(work, manifest, pool)
    record = {"job_id": job, "parent_job_id": parent["parent_job_id"], "generation": generation,
              "slot": slot, "uuid": spec["uuid"], "port": spec["port"],
              "gpu_index": spec["index_at_preparation"], "manifest_sha256": sha256(root / "manifest.json"),
              "source_host": "cerberos", "artifact_root": str(root), "state": "starting"}
    path = directory / f"{job}.json"
    atomic_json(path, record)
    def publish(state):
        atomic_json(path, {**record, "state": state, "updated_unix": time.time()}, replace=True)
    try:
        if release.exists() or not Path(f"/proc/{parent['controller_pid']}").exists():
            publish("stopped")
            return 0
        wait_port(spec["port"], control.check)
        controller.start_replica(spec, base=True)
        replica = pool.replicas[spec["uuid"]]
        ready = False
        while not release.exists():
            if replica.process.poll() is not None:
                raise RuntimeError("Auxiliary vLLM engine exited")
            if control.stop_reason:
                publish("draining")
            elif not ready:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{spec['port']}/health", timeout=3) as response:
                        ready = response.status == 200
                except OSError:
                    pass
                if ready:
                    publish("ready")
            if not Path(f"/proc/{parent['controller_pid']}").exists():
                # The writer died: block recovery of unknown calls. Release the
                # server only once all actual generation has ceased.
                if ready:
                    metrics = urllib.request.urlopen(f"http://127.0.0.1:{spec['port']}/metrics", timeout=5).read().decode()
                    active = sum(float(l.rsplit(" ", 1)[1]) for l in metrics.splitlines()
                                 if l.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{")))
                    if active:
                        time.sleep(5)
                        continue
                break
            time.sleep(5)
        publish("stopping")
    except BaseException as exc:
        publish("failed")
        raise
    finally:
        controller.close()
        control.restore_handlers()
    publish("stopped")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--helper", action="store_true")
    parser.add_argument("--generation")
    parser.add_argument("--slot", type=int)
    args = parser.parse_args()
    if args.helper:
        return helper(args.root.resolve(), args.generation, args.slot)
    base.AllocatedController = ClusterController
    sys.argv = [sys.argv[0], "--root", str(args.root)]
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
