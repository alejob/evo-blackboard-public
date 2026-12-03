"""One permanent replica plus idle nighttime GPUs; retire only owned processes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evo_blackboard.experiments.checkpoint import AllocationControl, PauseRequested, atomic_json
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos.runtime import SchedulerUnavailable, check_scheduler_idle, reserve_ports, server_command, verify_files
from scripts.a16_cerberos.throughput import ThroughputRecorder


def schedule(now: datetime, *, drain_minutes: int = 30) -> dict:
    """The timezone-aware server clock drives a daily midnight-to-07:00 window."""
    minute = now.hour * 60 + now.minute
    return {"night": minute < 7 * 60, "admit_extras": minute < 7 * 60 - drain_minutes,
            "retire_extras": minute >= 7 * 60}


@dataclass
class Replica:
    uuid: str
    port: int
    base: bool = False
    ready: bool = False
    accepting: bool = True
    active: int = 0
    process: subprocess.Popen | None = None
    log: object | None = None
    throughput: ThroughputRecorder | None = None

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/chat/completions"


class ReplicaPool:
    """Admission leases cover response persistence as well as HTTP execution."""
    def __init__(self, control: AllocationControl, capacity: int = 8):
        self.control, self.capacity = control, capacity
        self.replicas: dict[str, Replica] = {}
        self.condition = threading.Condition()
        self.scheduler_suspended = False

    @contextmanager
    def lease(self):
        with self.condition:
            while True:
                self.control.check()
                free = [r for r in self.replicas.values() if not self.scheduler_suspended
                        and r.ready and r.accepting and r.active < self.capacity]
                if free:
                    replica = min(free, key=lambda r: (r.active, r.port))
                    replica.active += 1
                    break
                self.condition.wait(1)
        try:
            yield replica
        finally:
            with self.condition:
                replica.active -= 1
                self.condition.notify_all()

    def set_accepting(self, replica: Replica, value: bool) -> None:
        with self.condition:
            replica.accepting = value
            self.condition.notify_all()


class Controller:
    def __init__(self, root: Path, manifest: dict, pool: ReplicaPool):
        self.root, self.manifest, self.pool = root, manifest, pool
        self.zone = ZoneInfo(manifest["schedule"]["timezone"])
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.loop, name="daily-gpu-controller", daemon=True)
        self.events = (root / "events.jsonl").open("a", buffering=1)
        self.fault: BaseException | None = None
        self.current_phase: str | None = None
        self.scheduler_error: str | None = None
        self.scheduler_failures = 0
        self.scheduler_last_verified: str | None = None

    def suspend_scheduler(self, exc: SchedulerUnavailable) -> None:
        with self.pool.condition:
            self.pool.scheduler_suspended = True
            self.pool.condition.notify_all()
        self.scheduler_error = str(exc)
        self.scheduler_failures += 1
        self.event("scheduler_unavailable", error=str(exc), consecutive_failures=self.scheduler_failures,
                   action="suspend_new_admission_and_retry", inflight_policy="finish_and_persist")

    def scheduler_ready(self) -> bool:
        # Policy flags cannot bypass this separate gate, including during expansion.
        try:
            check_scheduler_idle()
        except SchedulerUnavailable as exc:
            self.suspend_scheduler(exc)
            return False
        if self.scheduler_error:
            self.event("scheduler_recovered", consecutive_failures=self.scheduler_failures)
        self.scheduler_error = None
        self.scheduler_failures = 0
        self.scheduler_last_verified = datetime.now(self.zone).isoformat()
        return True

    def resume_scheduler_admission(self) -> None:
        # Reapply the current day/night/manual policy before reopening the gate.
        with self.pool.condition:
            self.pool.scheduler_suspended = False
            self.pool.condition.notify_all()

    def event(self, event: str, **fields) -> None:
        self.events.write(json.dumps({"event": event, "unix_seconds": time.time(),
            "server_time": datetime.now(self.zone).isoformat(), **fields}) + "\n")
        self.events.flush()
        os.fsync(self.events.fileno())

    def gpu_info(self) -> dict:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                                       "--format=csv,noheader,nounits"], text=True)
        result = {}
        for line in out.splitlines():
            index, uuid, used, utilization = [v.strip() for v in line.split(",")]
            result[uuid] = {"index": int(index), "used_mib": int(used), "utilization": int(utilization)}
        return result

    def start_replica(self, spec: dict, *, base: bool = False) -> None:
        check_scheduler_idle()
        info = self.gpu_info().get(spec["uuid"])
        if not info or info["used_mib"] > 100 or info["utilization"] != 0:
            if base:
                raise RuntimeError("The registered daytime GPU is occupied; launch refused")
            self.event("skip_occupied_gpu", uuid=spec["uuid"], observed=info)
            return
        try:
            sockets = reserve_ports([spec["port"]])
        except OSError:
            if base:
                raise
            self.event("skip_occupied_port", uuid=spec["uuid"], port=spec["port"])
            return
        for sock in sockets:
            sock.close()
        stamp = time.time_ns()
        log = (self.root / "logs" / f"server_{spec['port']}_{stamp}.log").open("x")
        env = os.environ | {"CUDA_VISIBLE_DEVICES": spec["uuid"], "OMP_NUM_THREADS": "8",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}
        env["PATH"] = str(self.root / ".venv/bin") + os.pathsep + env.get("PATH", "")
        proc = subprocess.Popen(server_command(self.root, self.manifest, spec["port"]),
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        replica = Replica(spec["uuid"], spec["port"], base=base, process=proc, log=log)
        with self.pool.condition:
            self.pool.replicas[replica.uuid] = replica
        self.event("start_replica", uuid=replica.uuid, port=replica.port, pid=proc.pid,
                   base=base, observed_idle=info, log=str(log.name))

    def stop_replica(self, replica: Replica) -> None:
        # Synchronize with lease admission, then retain the lock until retirement.
        with self.pool.condition:
            replica.accepting = False
            if replica.active:
                return
            replica.ready = False
        if replica.throughput:
            replica.throughput.stop()
            replica.throughput = None
        proc = replica.process
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # There are no admitted calls; kill only this invocation's group.
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if replica.log:
            replica.log.close()
            replica.log = None
        with self.pool.condition:
            self.pool.replicas.pop(replica.uuid, None)
        self.event("stop_replica", uuid=replica.uuid, port=replica.port, base=replica.base,
                   active_requests=0)

    def tick(self, now: datetime) -> None:
        if not self.scheduler_ready():
            self.publish_status(now)
            return
        policy = schedule(now, drain_minutes=self.manifest["schedule"]["drain_minutes"])
        with self.pool.condition:
            replicas = list(self.pool.replicas.values())
        for replica in replicas:
            proc = replica.process
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"Owned server exited: port={replica.port}, code={proc.returncode}")
            self.pool.set_accepting(replica, replica.base or policy["admit_extras"])
            if not replica.ready:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{replica.port}/health", timeout=2) as response:
                        healthy = response.status == 200
                except OSError:
                    healthy = False
                if healthy:
                    replica.throughput = ThroughputRecorder(
                        self.root / "metrics" / f"throughput_{replica.port}_{time.time_ns()}.csv", [replica.port])
                    replica.throughput.start()
                    with self.pool.condition:
                        replica.ready = True
                        self.pool.condition.notify_all()
                    self.event("replica_ready", uuid=replica.uuid, port=replica.port, base=replica.base)
            if not replica.base and policy["retire_extras"]:
                self.stop_replica(replica)
        if policy["admit_extras"] and self.pool.control.stop_reason is None:
            for spec in self.manifest["replicas"]:
                if spec["uuid"] not in self.pool.replicas:
                    self.start_replica(spec)
        self.resume_scheduler_admission()
        self.publish_status(now)

    def publish_status(self, now: datetime) -> None:
        today_midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
        next_midnight = today_midnight + timedelta(days=1)
        next_morning = now.replace(hour=7, minute=0, second=0, microsecond=0)
        if next_morning <= now:
            next_morning += timedelta(days=1)
        with self.pool.condition:
            replicas = [{"uuid": r.uuid, "port": r.port, "base": r.base, "ready": r.ready,
                         "accepting": r.accepting, "active_requests": r.active,
                         "pid": r.process.pid if r.process else None} for r in self.pool.replicas.values()]
        atomic_json(self.root / "status.json", {"controller_pid": os.getpid(),
            "source_host": socket.gethostname(), "artifact_root": str(self.root),
            "server_time": now.isoformat(), "timezone": str(self.zone),
            "next_night_expansion": next_midnight.isoformat(), "next_extra_retirement": next_morning.isoformat(),
            "schedule": self.manifest["schedule"], "current_phase": self.current_phase,
            "replicas": replicas, "stop_reason": self.pool.control.stop_reason,
            "scheduler_suspended": self.pool.scheduler_suspended,
            "scheduler_error": self.scheduler_error, "scheduler_consecutive_failures": self.scheduler_failures,
            "scheduler_last_verified": self.scheduler_last_verified,
            "fault": str(self.fault) if self.fault else None}, replace=True)

    def loop(self) -> None:
        try:
            while not self.closed.is_set():
                try:
                    self.tick(datetime.now(self.zone))
                except SchedulerUnavailable as exc:
                    # A second probe can fail while starting an extra replica.
                    self.suspend_scheduler(exc)
                    self.publish_status(datetime.now(self.zone))
                self.closed.wait(15)
        except BaseException as exc:
            self.fault = exc
            self.pool.control.request_stop("replica_controller_fault")
            self.event("controller_fault", error=str(exc))
            self.publish_status(datetime.now(self.zone))

    def start(self) -> None:
        base = next(s for s in self.manifest["replicas"] if s["uuid"] == self.manifest["base_gpu_uuid"])
        while True:
            self.pool.control.check()
            if self.scheduler_ready():
                try:
                    self.start_replica(base, base=True)
                    break
                except SchedulerUnavailable as exc:
                    self.suspend_scheduler(exc)
            self.publish_status(datetime.now(self.zone))
            for _ in range(15):
                self.pool.control.check()
                self.closed.wait(1)
        self.publish_status(datetime.now(self.zone))
        self.thread.start()

    def close(self) -> None:
        self.closed.set()
        if self.thread.ident is not None:
            self.thread.join()
        for replica in list(self.pool.replicas.values()):
            if replica.active:
                raise RuntimeError("Refusing to tear down an owned server with unpersisted responses")
            self.stop_replica(replica)
        self.publish_status(datetime.now(self.zone))
        self.events.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    verify_files(root, manifest, full_weights=args.execute)
    if args.execute and manifest.get("recovery"):
        from scripts.a16_cerberos.recovery import verify_ready
        verify_ready(root, manifest)
    if not args.execute:
        print(json.dumps({"mode": "PREPARED ONLY", "registration": manifest}, indent=2))
        return 0
    lock = (root / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    control = AllocationControl(CheckpointConfig(**manifest["checkpoint"]))
    control.install_handlers()
    pool = ReplicaPool(control, manifest["active_requests_per_replica"])
    controller = Controller(root, manifest, pool)
    try:
        controller.start()
        from scripts.a16_cerberos.curve import run_registered_curves
        run_registered_curves(root, manifest, pool, controller, resume=args.resume)
        if controller.fault:
            raise controller.fault
        controller.event("registered_curves_completed")
        return 0
    except PauseRequested as exc:
        print(f"Durable pause: {exc}; explicit --resume preserves all saved calls", flush=True)
        return 75
    finally:
        if controller.pool.replicas:
            controller.close()
        control.restore_handlers()
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
