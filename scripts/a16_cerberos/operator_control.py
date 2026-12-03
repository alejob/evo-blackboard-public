"""Live operator resource overrides, outside the immutable scientific snapshot."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import fcntl
import json
from pathlib import Path
import sys
import time
import urllib.request

# Local: scripts/a16_cerberos. Remote: <deployment>/operators/v1.
MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT if (MODULE_ROOT / "evo_blackboard").is_dir() else MODULE_ROOT / "source"))
from evo_blackboard.experiments.checkpoint import atomic_json
from scripts.a16_cerberos import elastic
from scripts.a16_cerberos.throughput import ThroughputRecorder


@dataclass(frozen=True)
class Resources:
    revision: int
    manual_uuid: str | None
    until: datetime | None
    blocked: frozenset[str]
    reason: str

    def effective_manual(self, now: datetime) -> str | None:
        return self.manual_uuid if self.until is None or now < self.until else None

    def admit_manual(self, now: datetime, drain_minutes: int) -> bool:
        return self.effective_manual(now) is not None and (
            self.until is None or now < self.until - timedelta(minutes=drain_minutes))


def read_resources(root: Path, manifest: dict) -> Resources:
    path = root / "operator_resources.json"
    if not path.exists():
        return Resources(0, None, None, frozenset(), "original schedule")
    data = json.loads(path.read_text())
    if data.get("format") != "operator_resources_v1" or type(data.get("revision")) is not int or data["revision"] < 1:
        raise ValueError("Invalid operator resource format/revision")
    allowed = {r["uuid"] for r in manifest["replicas"]} - {manifest["base_gpu_uuid"]}
    manual = data.get("manual_extra_uuid")
    blocked_list = data.get("blocked_uuids", [])
    if not isinstance(blocked_list, list) or not all(isinstance(x, str) for x in blocked_list):
        raise ValueError("Invalid blocked GPU list")
    blocked = frozenset(blocked_list)
    if (manual is not None and manual not in allowed) or not blocked <= allowed or manual in blocked:
        raise ValueError("Operator override must select registered extra GPUs; the base GPU cannot be retired")
    until = datetime.fromisoformat(data["manual_extra_until"]) if data.get("manual_extra_until") else None
    if until is not None and until.tzinfo is None:
        raise ValueError("Operator expiry requires an explicit timezone")
    return Resources(data["revision"], manual, until, blocked, str(data.get("reason", "operator request")))


def write_resources(root: Path, manifest: dict, *, add: str | None = None,
                    clear: bool = False, until: str | None = None) -> dict:
    with (root / "operator_resources.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read_resources(root, manifest)
        blocked = set(old.blocked)
        manual = old.manual_uuid
        if clear:
            if manual:
                blocked.add(manual)  # Do not immediately re-add it through nighttime scaling.
            manual = None
        if add:
            if manual and manual != add:
                blocked.add(manual)
            manual = add
            blocked.discard(add)
        data = {"format": "operator_resources_v1", "revision": old.revision + 1,
                "manual_extra_uuid": manual, "manual_extra_until": until if add else None,
                "blocked_uuids": sorted(blocked), "updated_unix": time.time(),
                "reason": "user requested a second GPU" if add else "user requested retiring the manual GPU"}
        # Validate before publishing either the immutable command or live pointer.
        allowed = {r["uuid"] for r in manifest["replicas"]} - {manifest["base_gpu_uuid"]}
        if manual is not None and manual not in allowed:
            raise ValueError("Manual GPU must be a registered extra GPU")
        if until:
            expiry = datetime.fromisoformat(until)
            if expiry.tzinfo is None:
                raise ValueError("Operator expiry requires an explicit timezone")
        atomic_json(root / "operator_commands" / f"{data['revision']:06d}.json", data)
        atomic_json(root / "operator_resources.json", data, replace=True)
        return data


class OperatorController(elastic.Controller):
    """Preserve original admission/ownership; add one explicit daytime override."""
    def __init__(self, root, manifest, pool):
        super().__init__(root, manifest, pool)
        self.applied_revision = 0

    def tick(self, now: datetime) -> None:
        if not self.scheduler_ready():
            self.publish_status(now)
            return
        resources = read_resources(self.root, self.manifest)
        manual = resources.effective_manual(now)
        admit_manual = resources.admit_manual(now, self.manifest["schedule"]["drain_minutes"])
        if resources.revision != self.applied_revision:
            self.event("operator_resources_applied", revision=resources.revision,
                       manual_extra_uuid=manual, until=resources.until.isoformat() if resources.until else None,
                       blocked_uuids=sorted(resources.blocked), reason=resources.reason)
            self.applied_revision = resources.revision
        policy = elastic.schedule(now, drain_minutes=self.manifest["schedule"]["drain_minutes"])
        with self.pool.condition:
            replicas = list(self.pool.replicas.values())
        for replica in replicas:
            if replica.process is not None and replica.process.poll() is not None:
                raise RuntimeError(f"Owned server exited: port={replica.port}, code={replica.process.returncode}")
            manual_replica = replica.uuid == manual
            accepting = replica.base or (replica.uuid not in resources.blocked and
                                        ((manual_replica and admit_manual) or policy["admit_extras"]))
            self.pool.set_accepting(replica, accepting)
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
                    self.event("replica_ready", uuid=replica.uuid, port=replica.port, base=replica.base,
                               manual=manual_replica)
            retire = not replica.base and (replica.uuid in resources.blocked or
                                          (not manual_replica and policy["retire_extras"]))
            if retire:
                self.stop_replica(replica)
        if self.pool.control.stop_reason is None:
            for spec in self.manifest["replicas"]:
                desired = (spec["uuid"] == manual and admit_manual) or policy["admit_extras"]
                if desired and spec["uuid"] not in resources.blocked and spec["uuid"] not in self.pool.replicas:
                    self.start_replica(spec)
        self.resume_scheduler_admission()
        self.publish_status(now)

    def publish_status(self, now: datetime) -> None:
        super().publish_status(now)
        resources = read_resources(self.root, self.manifest)
        path = self.root / "status.json"
        status = json.loads(path.read_text())
        manual = resources.effective_manual(now)
        status.update(operator_revision=resources.revision, manual_extra_uuid=manual,
                      manual_extra_until=resources.until.isoformat() if resources.until else None,
                      blocked_uuids=sorted(resources.blocked))
        for replica in status["replicas"]:
            replica["role"] = "base" if replica["base"] else "manual" if replica["uuid"] == manual else "night"
        atomic_json(path, status, replace=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--set-manual-gpu")
    action.add_argument("--clear-manual", action="store_true")
    parser.add_argument("--until", default=None, help="Timezone-aware expiry; omit to keep until explicitly removed")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if args.set_manual_gpu or args.clear_manual:
        if args.execute or args.resume:
            parser.error("Resource commands do not launch or resume work")
        print(json.dumps(write_resources(root, manifest, add=args.set_manual_gpu,
                                        clear=args.clear_manual, until=args.until), indent=2))
        return 0
    if args.until:
        parser.error("--until requires --set-manual-gpu")
    elastic.Controller = OperatorController
    sys.argv = [sys.argv[0], "--root", str(root)] + (["--execute"] if args.execute else []) + (["--resume"] if args.resume else [])
    return elastic.main()


if __name__ == "__main__":
    raise SystemExit(main())
