"""Start a frozen successor only after successful, fully released predecessor."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import fcntl
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT if (MODULE_ROOT / "evo_blackboard").is_dir()
                       else MODULE_ROOT / "source"))
from evo_blackboard.experiments.checkpoint import atomic_json, read_checkpoint
from scripts.a16_cerberos.runtime import reserve_ports, sha256, verify_files


def wait_for_base_port(root: Path, port: int, *, reserve=reserve_ports, sleep=time.sleep) -> None:
    """A released process can leave a socket temporarily unbindable; never kill it."""
    while True:
        try:
            sockets = reserve([port])
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            atomic_json(root / "port_handoff.json", {"state": "waiting_for_base_port", "port": port,
                "unix_seconds": time.time(), "action": "wait_without_launch_or_process_kill"}, replace=True)
            sleep(15)
        else:
            for sock in sockets:
                sock.close()
            atomic_json(root / "port_handoff.json", {"state": "base_port_bindable", "port": port,
                                                       "unix_seconds": time.time()}, replace=True)
            return


@contextmanager
def predecessor_gate(plan: dict):
    """Retain the predecessor controller lock through successor execution."""
    parent = Path(plan["predecessor_root"])
    if sha256(parent / "manifest.json") != plan["predecessor_manifest_sha256"]:
        raise RuntimeError("Predecessor scientific registration changed")
    status = json.loads((parent / "status.json").read_text())
    if status.get("fault") or status.get("stop_reason"):
        raise RuntimeError("Predecessor paused or failed; automatic transition refused")
    with (parent / "controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        # Read again under the lock, after the old controller released it.
        status = json.loads((parent / "status.json").read_text())
        if status.get("fault") or status.get("stop_reason") or status.get("replicas"):
            raise RuntimeError("Predecessor did not finish cleanly and release its replicas")
        manifest = json.loads((parent / "manifest.json").read_text())
        publications = []
        for spec in manifest["curves"]:
            out = parent / "runs" / spec["name"]
            progress = read_checkpoint(out / "checkpoints/curve_progress.json")
            if progress.get("stage") != "published" or progress.get("status") not in ("running", "completed"):
                raise RuntimeError("Predecessor stopped before publishing every curve")
            summary_path = out / "summary.json"
            summary = json.loads(summary_path.read_text())
            if (summary.get("calls") != spec["expected_calls"] or
                    summary.get("expected_calls") != spec["expected_calls"] or
                    summary.get("agents") != spec["agents"] or
                    progress.get("summary") != summary):
                raise RuntimeError("Predecessor publication is incomplete or inconsistent")
            requests = {str(p.relative_to(out / "checkpoints/requests"))
                        for p in (out / "checkpoints/requests").glob("*/*.json")}
            responses = {str(p.relative_to(out / "checkpoints/responses"))
                         for p in (out / "checkpoints/responses").glob("*/*.json")}
            if requests != responses or len(responses) != spec["expected_calls"]:
                raise RuntimeError("Unpaired or missing predecessor responses")
            publications.append({"curve": spec["name"], "calls": len(responses),
                                 "summary_sha256": sha256(summary_path)})
        # A published last curve alone does not certify controller success.
        completed = any(json.loads(line).get("event") == "registered_curves_completed"
                        for line in (parent / "events.jsonl").read_text().splitlines())
        if not completed:
            raise RuntimeError("Predecessor lacks its successful completion event")
        yield publications


def verify_successor(root: Path, plan: dict) -> dict:
    if str(root) != plan["successor_root"]:
        raise RuntimeError("Wrong successor root")
    if sha256(root / "manifest.json") != plan["successor_manifest_sha256"]:
        raise RuntimeError("Successor scientific registration changed")
    for name, digest in plan["operator_sha256"].items():
        if sha256(root / name) != digest:
            raise RuntimeError("Transition/operator code changed")
    manifest = json.loads((root / "manifest.json").read_text())
    verify_files(root, manifest, full_weights=False)
    return manifest


def launch_successor(root: Path, plan: dict, publications: list, *, run=subprocess.run) -> int:
    """Write intent before dispatch: an interrupted launch is never auto-repeated."""
    state_path = root / "chain_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["state"] not in ("waiting",):
            raise RuntimeError("Transition already attempted; explicit audit required")
    parent = Path(plan["predecessor_root"])
    manifest = verify_successor(root, plan)
    if manifest.get("replicas"):
        base = next(r for r in manifest["replicas"] if r["uuid"] == manifest["base_gpu_uuid"])
        wait_for_base_port(root, base["port"])
        verify_successor(root, plan)
    read_resources = runpy.run_path(str(root / plan["controller"]))["read_resources"]
    read_resources(parent, manifest)  # Validate the latest user GPU policy.
    policy = json.loads((parent / "operator_resources_v2.json").read_text())
    atomic_json(root / "operator_resources_v2.json", policy, replace=True)
    command = [str(root / ".venv/bin/python"), str(root / plan["controller"]),
               "--root", str(root), "--execute"]
    state = {"state": "launch_started", "unix_seconds": time.time(),
             "source_host": "cerberos", "artifact_root": str(root),
             "predecessor_publications": publications, "command": command,
             "operator_resources_sha256": sha256(root / "operator_resources_v2.json")}
    atomic_json(state_path, state, replace=True)
    with (root / "logs/successor_controller.log").open("a") as log:
        result = run(command, stdout=log, stderr=subprocess.STDOUT, cwd=root / "source")
    state.update(state="completed" if result.returncode == 0 else "blocked",
                 exit_code=result.returncode, finished_unix=time.time())
    atomic_json(state_path, state, replace=True)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--arm", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    plan = json.loads((root / "chain_plan.json").read_text())
    verify_successor(root, plan)
    if not args.arm:
        with predecessor_gate(plan) as publication:
            print(json.dumps({"mode": "PREPARED ONLY", "gate": "ready" if publication else "waiting",
                              "plan": plan}, indent=2))
        return 0
    with (root / "chain.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "chain_state.json"
        if path.exists() and json.loads(path.read_text())["state"] != "waiting":
            raise RuntimeError("Prior transition attempt must be reviewed before restarting")
        try:
            while True:
                with predecessor_gate(plan) as publications:
                    if publications is not None:
                        return launch_successor(root, plan, publications)
                atomic_json(path, {"state": "waiting", "watcher_pid": os.getpid(),
                    "unix_seconds": time.time(), "source_host": "cerberos", "artifact_root": str(root),
                    "predecessor_root": plan["predecessor_root"], "inference_calls": 0}, replace=True)
                time.sleep(30)
        except Exception as exc:
            previous = json.loads(path.read_text()) if path.exists() else {}
            atomic_json(path, {**previous, "state": "blocked", "error": str(exc),
                               "updated_unix": time.time()}, replace=True)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
