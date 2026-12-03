"""Hold the anomalous GPU 0 in an owned allocation without running GPU work."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "source"))
    from evo_blackboard.experiments.checkpoint import AllocationControl, atomic_json
    from evo_blackboard.genomes.checkpoint import CheckpointConfig
    if os.environ.get("SLURM_JOB_GPUS") != "0":
        raise RuntimeError("Guard must own only the audited anomalous GPU 0")
    job = os.environ["SLURM_JOB_ID"]
    sample = subprocess.check_output(["nvidia-smi", "-i", "0",
        "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
    if sample != "0, 100":
        raise RuntimeError("GPU anomaly changed; review required before quarantine")
    control = AllocationControl(CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=1800))
    control.install_handlers()
    started = time.monotonic()
    receipt = {"source_host": "cerberos", "artifact_root": str(root), "job_id": job,
        "gpu_index": 0, "purpose": "exclude anomalous GPU from study allocations; no inference",
        "gpu_observation": sample, "unix_seconds": time.time()}
    atomic_json(root / f"gpu0_guard_{job}_{os.environ.get('SLURM_RESTART_COUNT', '0')}.json", receipt)
    try:
        while True:
            launch = root / "launch_retry_receipt_20261012.json"
            if launch.exists():
                primary = json.loads(launch.read_text())["stdout"].split(";")[0]
                if not primary.isdigit():
                    raise RuntimeError("Invalid primary job receipt")
                state = subprocess.run(["scontrol", "show", "job", primary, "-o"],
                    text=True, capture_output=True, timeout=5)
                if state.returncode and "Invalid job id" in state.stderr:
                    return 0
                if state.returncode:
                    raise RuntimeError("Cannot verify study job while guarding GPU")
                if any(f"JobState={s}" in state.stdout for s in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT")):
                    return 0
            elif time.monotonic() - started > 300:
                return 0
            if control.stop_reason in ("signal_SIGTERM", "signal_SIGINT"):
                return 0
            if control.stop_reason == "signal_SIGUSR1":
                subprocess.run(["scontrol", "requeue", job], check=True, timeout=5)
                return 75
            time.sleep(10)
    finally:
        control.restore_handlers()


if __name__ == "__main__":
    raise SystemExit(main())
