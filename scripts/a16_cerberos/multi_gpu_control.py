"""Multiple manual replicas; deploy outside the immutable scientific snapshot."""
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
from scripts.a16_cerberos import operator_control as legacy


@dataclass(frozen=True)
class Resources:
    revision: int
    manual: dict[str, datetime | None]
    blocked: frozenset[str]
    reason: str

    def effective_manual(self, now: datetime) -> frozenset[str]:
        return frozenset(uuid for uuid, until in self.manual.items() if until is None or now < until)

    def admit_manual(self, now: datetime, drain_minutes: int) -> frozenset[str]:
        return frozenset(uuid for uuid, until in self.manual.items()
                         if until is None or now < until - timedelta(minutes=drain_minutes))


def read_resources(root: Path, manifest: dict) -> Resources:
    path = root / "operator_resources_v2.json"
    if not path.exists():
        old = legacy.read_resources(root, manifest)
        return Resources(old.revision, {old.manual_uuid: old.until} if old.manual_uuid else {}, old.blocked, old.reason)
    data = json.loads(path.read_text())
    if data.get("format") != "operator_resources_v2" or type(data.get("revision")) is not int or data["revision"] < 1:
        raise ValueError("Invalid operator resource format/revision")
    allowed = {r["uuid"] for r in manifest["replicas"]} - {manifest["base_gpu_uuid"]}
    blocked_list = data.get("blocked_uuids", [])
    if not isinstance(blocked_list, list) or not all(isinstance(x, str) for x in blocked_list):
        raise ValueError("Invalid blocked GPU list")
    blocked = frozenset(blocked_list)
    extras = data.get("manual_extras")
    if not isinstance(extras, list):
        raise ValueError("Manual extras require an explicit list")
    manual = {}
    for item in extras:
        uuid = item["uuid"]
        if uuid not in allowed or uuid in blocked or uuid in manual:
            raise ValueError("Manual GPUs must be distinct registered extras, outside the blocked set")
        until = datetime.fromisoformat(item["until"]) if item.get("until") else None
        if until is not None and until.tzinfo is None:
            raise ValueError("Operator expiry requires an explicit timezone")
        manual[uuid] = until
    if not blocked <= allowed:
        raise ValueError("Blocked set must contain only registered extras")
    return Resources(data["revision"], manual, blocked, str(data.get("reason", "operator request")))


def write_resources(root: Path, manifest: dict, *, manual_uuids: list[str] | None = None,
                    retire: str | None = None) -> dict:
    with (root / "operator_resources.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read_resources(root, manifest)
        blocked = set(old.blocked)
        manual = dict(old.manual)
        allowed = {r["uuid"] for r in manifest["replicas"]} - {manifest["base_gpu_uuid"]}
        if manual_uuids is not None:
            if len(manual_uuids) != len(set(manual_uuids)) or not set(manual_uuids) <= allowed:
                raise ValueError("Manual GPUs must be distinct registered extras")
            blocked.update(set(manual) - set(manual_uuids))
            blocked.difference_update(manual_uuids)
            manual = {uuid: None for uuid in manual_uuids}
        if retire:
            if retire not in allowed:
                raise ValueError("Only a registered extra GPU can be retired")
            manual.pop(retire, None)
            blocked.add(retire)
        data = {"format": "operator_resources_v2", "revision": old.revision + 1,
                "manual_extras": [{"uuid": uuid, "until": until.isoformat() if until else None}
                                  for uuid, until in sorted(manual.items())],
                "blocked_uuids": sorted(blocked), "updated_unix": time.time(),
                "reason": "user requested manual GPU roster" if manual_uuids is not None else "user requested retiring a GPU"}
        atomic_json(root / "operator_commands" / f"{data['revision']:06d}.json", data)
        atomic_json(root / "operator_resources_v2.json", data, replace=True)
        return data


class MultiGPUController(elastic.Controller):
    """Keep all requested manual replicas; retain shared scheduler/admission gates."""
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
                       manual_extra_uuids=sorted(manual),
                       blocked_uuids=sorted(resources.blocked), reason=resources.reason)
            self.applied_revision = resources.revision
        policy = elastic.schedule(now, drain_minutes=self.manifest["schedule"]["drain_minutes"])
        with self.pool.condition:
            replicas = list(self.pool.replicas.values())
        for replica in replicas:
            if replica.process is not None and replica.process.poll() is not None:
                raise RuntimeError(f"Owned server exited: port={replica.port}, code={replica.process.returncode}")
            manual_replica = replica.uuid in manual
            accepting = replica.base or (replica.uuid not in resources.blocked and
                                        ((replica.uuid in admit_manual) or policy["admit_extras"]))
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
                desired = spec["uuid"] in admit_manual or policy["admit_extras"]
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
        status.update(operator_revision=resources.revision, manual_extra_uuids=sorted(manual),
                      manual_extra_expiries={uuid: until.isoformat() if until else None for uuid, until in resources.manual.items()},
                      operator_resources_path=str(self.root / "operator_resources_v2.json"),
                      blocked_uuids=sorted(resources.blocked))
        for replica in status["replicas"]:
            replica["role"] = "base" if replica["base"] else "manual" if replica["uuid"] in manual else "night"
        atomic_json(path, status, replace=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--set-manual-gpus", nargs="+")
    action.add_argument("--retire-gpu")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if args.set_manual_gpus or args.retire_gpu:
        if args.execute or args.resume:
            parser.error("Resource commands do not launch or resume work")
        print(json.dumps(write_resources(root, manifest, manual_uuids=args.set_manual_gpus,
                                        retire=args.retire_gpu), indent=2))
        return 0
    elastic.Controller = MultiGPUController
    sys.argv = [sys.argv[0], "--root", str(root)] + (["--execute"] if args.execute else []) + (["--resume"] if args.resume else [])
    return elastic.main()


if __name__ == "__main__":
    raise SystemExit(main())
