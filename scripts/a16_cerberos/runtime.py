"""Direct Cerberos launch. Default action is an offline plan, never inference."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def startup_deadline(timeout: float | None, started: float) -> float:
    return started + timeout if timeout is not None else float("inf")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_files(root: Path, manifest: dict, *, full_weights: bool) -> None:
    for name, digest in manifest["source_sha256"].items():
        if sha256(root / "source" / name) != digest:
            raise RuntimeError(f"Frozen source/data changed: {name}")
    for name, digest in manifest["runtime_sha256"].items():
        if sha256(root / name) != digest:
            raise RuntimeError(f"Frozen runtime receipt changed: {name}")
    receipt = json.loads((root / "weights_receipt.json").read_text())
    assert receipt["revision"] == manifest["revision"]
    for item in receipt["files"]:
        path = Path(manifest["model_path"]) / item["path"]
        if path.stat().st_size != item["bytes"]:
            raise RuntimeError(f"Model size changed: {path}")
        if full_weights and sha256(path) != item["sha256"]:
            raise RuntimeError(f"Model checksum changed: {path}")
    if full_weights:
        installed = subprocess.check_output([str(root / ".venv/bin/python"), "-m", "pip", "freeze"], text=True)
        if installed != (root / "requirements.lock.txt").read_text():
            raise RuntimeError("Installed dependencies changed since preparation")


def server_command(root: Path, manifest: dict, port: int) -> list[str]:
    return [str(root / ".venv/bin/vllm"), "serve", manifest["model_path"],
            "--served-model-name", manifest["served_model"], "--host", "127.0.0.1",
            "--port", str(port), *manifest["server_args"]]


def available_gpus(manifest: dict) -> list[dict]:
    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    by_uuid = {}
    for line in output.splitlines():
        index, uuid, memory, utilization = [part.strip() for part in line.split(",")]
        by_uuid[uuid] = {"index": int(index), "uuid": uuid, "used_mib": int(memory),
                         "utilization": int(utilization)}
    selected = [by_uuid[uuid] for uuid in manifest["gpu_uuids"]]
    for gpu in selected:
        if gpu["used_mib"] > 100 or gpu["utilization"] != 0:
            raise RuntimeError(f"Selected GPU is occupied: {gpu}. Launch refused.")
    return selected


def reserve_ports(ports: list[int]) -> list[socket.socket]:
    sockets = []
    try:
        for port in ports:
            sock = socket.socket()
            sockets.append(sock)
            sock.bind(("127.0.0.1", port))
        return sockets
    except BaseException:
        for sock in sockets:
            sock.close()
        raise


class SchedulerUnavailable(RuntimeError):
    """No verified scheduler state: suspend admission until a successful probe."""


def check_scheduler_idle() -> str:
    try:
        state = subprocess.check_output(["scontrol", "show", "node", "cerberos", "-o"],
                                        text=True, stderr=subprocess.PIPE, timeout=5)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise SchedulerUnavailable(f"Slurm query unavailable ({type(exc).__name__})") from None
    fields = dict(re.findall(r"(\w+)=([^\s]*)", state))
    if (fields.get("NodeName") != "cerberos" or "DRAIN" not in fields.get("State", "")
            or fields.get("CPUAlloc") != "0" or "AllocTRES" not in fields or fields["AllocTRES"]):
        raise RuntimeError("Slurm state changed or resources allocated; direct launch refused")
    return state.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/tperezacle/a16_vllm_gemma4_bf16"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    root = args.root.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    verify_files(root, manifest, full_weights=args.execute)
    commands = [server_command(root, manifest, port) for port in manifest["ports"]]
    if not args.execute:
        print(json.dumps({"mode": "PREPARED ONLY; no GPU server or model calls started",
                          "root": str(root), "attempts": 160, "client_concurrency": 64,
                          "gpu_uuids": manifest["gpu_uuids"], "commands": commands,
                          "output": manifest["output_path"]}, indent=2))
        return 0
    output = Path(manifest["output_path"])
    if output.exists() and not args.resume:
        raise RuntimeError("Output exists; resume explicitly, never overwrite or repeat calls")
    if args.resume and not (output / "checkpoints/identity.json").exists():
        raise RuntimeError("No durable study to resume")
    writer = (root / "launch.lock").open("a")
    fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scheduler_state = check_scheduler_idle()
    selected = available_gpus(manifest)
    ports = reserve_ports(manifest["ports"])
    output.mkdir(parents=True, exist_ok=True)
    allocation = time.time_ns()
    (output / f"launch_{allocation}.json").write_text(json.dumps({
        "manifest": manifest, "selected_gpus": selected, "host": socket.gethostname(),
        "scheduler_state": scheduler_state, "started_unix": time.time(), "resume": args.resume}, indent=2))
    servers, logs = [], []
    throughput = None
    child = None
    stopped = False

    def stop(signum, _frame):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            # The durable runner drains in-flight calls before GPU teardown.
            child.send_signal(signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, stop)
    try:
        for sock in ports:
            sock.close()
        for uuid, port, command in zip(manifest["gpu_uuids"], manifest["ports"], commands):
            log = (output / f"server_{port}_{allocation}.log").open("w")
            logs.append(log)
            env = os.environ | {"CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "8",
                                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                "VLLM_NO_USAGE_STATS": "1"}
            servers.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True))
        deadline = startup_deadline(manifest.get("startup_timeout_seconds", 1800), time.monotonic())
        while True:
            if stopped:
                return 75
            if any(process.poll() is not None for process in servers):
                raise RuntimeError("A server exited during startup; inspect its preserved log")
            ready = []
            for port in manifest["ports"]:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                        ready.append(response.status == 200)
                except OSError:
                    ready.append(False)
            if all(ready):
                break
            if time.monotonic() > deadline:
                raise RuntimeError("Server readiness exceeded configured deadline")
            time.sleep(2)
        if manifest.get("record_throughput", False):
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from scripts.a16_cerberos.throughput import ThroughputRecorder
            throughput = ThroughputRecorder(output / f"throughput_{allocation}.csv", manifest["ports"])
            throughput.start()
        command = [str(root / ".venv/bin/python"), str(root / "source/scripts/a16_cerberos/screen.py"),
                   "--manifest", str(manifest_path), "--out", str(output), "--execute"]
        if args.resume:
            command.append("--resume")
        log = (output / f"screen_{allocation}.log").open("w")
        logs.append(log)
        if stopped:
            return 75
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        if stopped:
            child.send_signal(signal.SIGTERM)
        result = child.wait()
        if result == 0:
            subprocess.run([str(root / ".venv/bin/python"),
                            str(root / "source/scripts/a16/analyze_screen.py"),
                            "--runs", f"cerberos_bf16={output}", "--out", str(output / "analysis.json")],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        return result
    finally:
        if throughput is not None:
            throughput.stop()
        # Only process groups created by this invocation are terminated.
        for process in servers:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in servers:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for log in logs:
            log.close()
        writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
