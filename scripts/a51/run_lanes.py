"""A51 step 2 inside one owned Cerberos allocation (registration: docs/exploratory_a51_owned_hardware_2026-11-05.md).

Starts one vLLM server per allocated GPU from the prepared root's manifest (scripts/a51/prepare.py: the October
condition, unchanged), waits until each answers /health, runs scripts/a51/race.py against them from the registered
checkout, and stops the servers. Output goes to <root>/runs/<stage>_<job>/, with a receipt.

    run_lanes.py --root <root> smoke <problems>            two GPUs: the race at load 1 on the first problems, salt "a51smoke"
    run_lanes.py --root <root> race <load> <problems> [--part i/k]   two GPUs: the board's server, then the conversation's
    run_lanes.py --root <root> conversation <problems>     one GPU; reads every race-at-load-1 run's rows under <root>/runs

A stopped run is continued by submitting the same command again: problems already finished in earlier runs of the same
stage and load are left out (race.py --skip-done). Refuses a checkout with uncommitted changes and a GPU in use. On
SIGUSR1 or SIGTERM (Slurm's warning, or scancel) it writes the run's STOP file: no new pool starts, the pools in flight
finish, then the servers stop. --fake-servers replaces vLLM with scripts/a51/fake_vllm.py and skips the Slurm and GPU
checks (offline tests only)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def gpus() -> list[dict]:
    """The allocated GPUs, by Slurm's indices, each with its UUID; refuses one in use."""
    ids = [int(x) for x in os.environ.get("SLURM_JOB_GPUS", "").split(",") if x.strip().isdigit()]
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    seen = {int(i): (u.strip(), int(m), int(g)) for i, u, m, g in (line.split(",") for line in out.splitlines() if line.strip())}
    chosen = []
    for i in ids:
        uuid, mem, util = seen[i]
        if mem > 100 or util != 0:
            raise RuntimeError(f"GPU {i} is in use ({mem} MiB, {util}%): launch refused")
        chosen.append({"index": i, "uuid": uuid})
    return chosen


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL); process.wait()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--fake-servers", action="store_true")
    ap.add_argument("--fake-speed", type=float, default=2000.0)
    ap.add_argument("--part", default="1/1")
    ap.add_argument("stage", choices=["smoke", "race", "conversation"])
    ap.add_argument("numbers", nargs="+", type=int, help="race: <load> <problems>; conversation: <problems>")
    a = ap.parse_args(argv)
    root = a.root.resolve(); manifest = json.loads((root / "manifest.json").read_text())
    load, problems = (a.numbers[0], a.numbers[1]) if a.stage == "race" else (1 if a.stage == "smoke" else None, a.numbers[-1])
    lanes = 1 if a.stage == "conversation" else 2
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty and not a.fake_servers:
        raise RuntimeError("The checkout has uncommitted changes; run from the registered commit")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    job = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
    tag = {"race": f"race_L{load}", "smoke": "smoke", "conversation": "conversation"}[a.stage]
    out = root / "runs" / f"{tag}_{job}"
    earlier = sorted(p for p in (root / "runs").glob(f"{tag}_*/rows_partial.jsonl") if p.parent != out) if a.stage != "smoke" else []
    ports = manifest["lane_ports"][:lanes]
    devices = [{"index": i, "uuid": None} for i in range(lanes)] if a.fake_servers else gpus()
    if len(devices) != lanes:
        raise RuntimeError(f"{a.stage} needs {lanes} allocated GPU(s), found {len(devices)}")
    receipt = {"stage": a.stage, "load": load, "problems": problems, "part": a.part, "job": job, "commit": commit, "dirty": bool(dirty),
               "gpus": devices, "ports": ports, "continues": [str(p) for p in earlier], "out": str(out), "started_unix": time.time(),
               "fake_servers": a.fake_servers}
    servers: list[subprocess.Popen] = []; logs = []
    stopping = {"flag": False}

    def on_signal(signum, frame):  # noqa: ARG001
        stopping["flag"] = True
        if out.exists():
            (out / "STOP").write_text(f"signal {signum}")
    signal.signal(signal.SIGUSR1, on_signal); signal.signal(signal.SIGTERM, on_signal)
    try:
        for device, port in zip(devices, ports):
            log = (root / "logs" / f"server_{tag}_{job}_{port}.log").open("a"); logs.append(log)
            if a.fake_servers:
                cmd = [sys.executable, str(ROOT / "scripts/a51/fake_vllm.py"), "--port", str(port), "--speed", str(a.fake_speed),
                       "--served-model-name", manifest["served_model"]]
                env = os.environ.copy()
            else:
                from scripts.a16_cerberos.runtime import server_command, verify_files
                verify_files(root, manifest, full_weights=False)
                cmd = server_command(root, manifest, port)
                env = os.environ | {"CUDA_VISIBLE_DEVICES": device["uuid"], "OMP_NUM_THREADS": "8", "HF_HUB_OFFLINE": "1",
                                    "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
                                    "PATH": str(root / ".venv/bin") + os.pathsep + os.environ.get("PATH", "")}
            servers.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        while not all(healthy(p) for p in ports):
            if any(s.poll() is not None for s in servers):
                raise RuntimeError("A server exited during startup")
            if stopping["flag"]:
                raise RuntimeError("Stopped before the servers were ready")
            time.sleep(1)
        receipt["servers_ready_unix"] = time.time()
        endpoint = lambda port: f"http://127.0.0.1:{port}/v1/chat/completions"  # noqa: E731
        cmd = [sys.executable, "-u", str(ROOT / "scripts/a51/race.py"), "--stage", "conversation" if a.stage == "conversation" else "race",
               "--problems", str(problems), "--part", a.part, "--model", manifest["served_model"], "--out", str(out)]
        if a.stage != "conversation":
            cmd += ["--load", str(load), "--board-endpoint", endpoint(ports[0]), "--conversation-endpoint", endpoint(ports[1])]
            cmd += ["--salt", "a51smoke"] if a.stage == "smoke" else []
        else:
            race1 = sorted((root / "runs").glob("race_L1_*/rows_partial.jsonl"))
            if not race1:
                raise RuntimeError("The conversation stage needs the race at load 1 first")
            cmd += ["--conversation-endpoint", endpoint(ports[0]), "--rounds-from", *map(str, race1)]
        if earlier:
            cmd += ["--skip-done", *map(str, earlier)]
        with (root / "logs" / f"{tag}_{job}.log").open("a") as race_log:
            race = subprocess.Popen(cmd, cwd=ROOT, stdout=race_log, stderr=subprocess.STDOUT)
            while race.poll() is None:
                if stopping["flag"] and out.exists() and not (out / "STOP").exists():
                    (out / "STOP").write_text("signal")
                time.sleep(1)
        receipt.update(exit_code=race.returncode, summary=(out / "summary.json").exists())
        return race.returncode
    finally:
        for s in servers:
            stop(s)
        for log in logs:
            log.close()
        receipt["ended_unix"] = time.time()
        (root / "runs").mkdir(exist_ok=True)
        (root / "runs" / f"{tag}_{job}_receipt.json").write_text(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
