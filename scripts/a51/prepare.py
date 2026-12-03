"""A51, CPU only and no model call: prepare a fresh artifact root on Cerberos for both steps, from the October benchmark's
root (registration: docs/exploratory_a51_owned_hardware_2026-11-05.md).

The new root keeps the October condition exactly: the same weights, vLLM build, server flags (max-num-seqs 64, context
86,016, prefix caching, the gemma4 reasoning parser, xgrammar outside the reasoning), served name, frozen source, the
40-task ARC-AGI-1 screen pool and proposer prompts. Only the measurement changes.

  Step 1 (slowdown.sbatch, one GPU): October's durable benchmark engine, unchanged (scripts/cerberos/durable_bench.py
         and run_durable_bench.py), at 1, 5 and 10 requests in flight, 120 s warmup and 600 s measurement each, seed
         151001 (October used 136001, so no request repeats).
  Step 2 (lanes.sbatch, two GPUs, or one for the conversation stage): scripts/a51/run_lanes.py starts one vLLM server per
         GPU from this root's manifest and runs scripts/a51/race.py from a checkout of the registered commit.

    python scripts/a51/prepare.py --parent /home/tperezacle/gemma31b_single_gpu_bench_20261019_v1 \\
        --root /home/tperezacle/gemma31b_a51_<date>_v1 --overlay <checkout>/scripts --checkout <checkout>
    sbatch <root>/slowdown.sbatch
    sbatch <root>/lanes.sbatch race 1 <problems>        (after the sizing addendum; see the registration)"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

CONDITION = "gemma31b_a51_owned_hardware_v1"
BENCHMARK = {"seed": 151001, "levels": [1, 5, 10], "warmup_seconds": 120, "window_seconds": 600, "sample_seconds": 15}
BENCH_PORT, LANE_PORTS = 18411, [18421, 18422]
CHECKPOINT = {"wall_time_seconds": 21600, "safety_margin_seconds": 1800}
OVERLAY = ("cerberos/bench.py", "cerberos/vllm_metrics.py", "cerberos/durable_bench.py", "cerberos/run_durable_bench.py",
           "a51/prepare.py")

SLOWDOWN = """#!/bin/bash
#SBATCH --partition=cerberos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@1800
#SBATCH --open-mode=append
#SBATCH --job-name=a51_slowdown
#SBATCH --output=ROOT/logs/slowdown_%j.log
set -euo pipefail
cd ROOT/source
exec ROOT/.venv/bin/python ROOT/source/scripts/cerberos/run_durable_bench.py --root ROOT --execute
"""
LANES = """#!/bin/bash
#SBATCH --partition=cerberos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=192G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@3600
#SBATCH --open-mode=append
#SBATCH --job-name=a51_lanes
#SBATCH --output=ROOT/logs/lanes_%j.log
# usage: sbatch lanes.sbatch race <load> <problems>   |   sbatch --gres=gpu:1 lanes.sbatch conversation <problems>
set -euo pipefail
cd CHECKOUT
exec ROOT/.venv/bin/python CHECKOUT/scripts/a51/run_lanes.py --root ROOT "$@"
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--parent", required=True, type=Path, help="the October benchmark's artifact root")
    parser.add_argument("--root", required=True, type=Path, help="a new, empty artifact root")
    parser.add_argument("--overlay", required=True, type=Path, help="the checkout's scripts/ folder")
    parser.add_argument("--checkout", required=True, type=Path, help="a checkout of the registered commit (step 2 runs from it)")
    args = parser.parse_args(argv)
    parent, root = args.parent.resolve(), args.root.resolve()
    if root.exists() or root == parent:
        raise RuntimeError("A51 requires a fresh, independent root")
    sys.path.insert(0, str(parent / "source"))
    from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
    from evo_blackboard.experiments.checkpoint import atomic_json, content_hash
    from scripts.a16_cerberos.runtime import sha256, verify_files
    old = json.loads((parent / "manifest.json").read_text())
    verify_files(parent, old, full_weights=False)
    root.mkdir()
    for name in ("logs", "metrics", "runs"):
        (root / name).mkdir()
    for name in old["source_sha256"]:
        target = root / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / "source" / name, target)
    (root / ".venv").symlink_to((parent / ".venv").resolve(), target_is_directory=True)
    for name in set(old["runtime_sha256"]) | {"requirements.lock.txt", "weights_receipt.json"}:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / name, target)
    manifest = {k: deepcopy(old[k]) for k in ("revision", "model_path", "served_model", "server_args", "max_model_len", "replicas",
                                              "source_sha256", "runtime_sha256")}
    for name in OVERLAY:
        target = root / "source/scripts" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.overlay / name, target)
        manifest["source_sha256"][str(target.relative_to(root / "source"))] = sha256(target)
    if manifest["server_args"][manifest["server_args"].index("--max-num-seqs") + 1] != "64":
        raise RuntimeError("The parent is not the October benchmark condition (max-num-seqs 64)")
    manifest.update(condition=CONDITION, benchmark_port=BENCH_PORT, lane_ports=LANE_PORTS, benchmark=dict(BENCHMARK),
                    checkpoint=dict(CHECKPOINT), transport_timeout_seconds=None, transport_retries=0,
                    checkout=str(args.checkout.resolve()),
                    scientific_scope="hardware speed of the board against one conversation on owned GPUs; registration "
                                     "docs/exploratory_a51_owned_hardware_2026-11-05.md",
                    parent_artifact_root=str(parent), parent_manifest_sha256=sha256(parent / "manifest.json"))
    ids = json.loads((root / "source/scripts/a16/screen_pool.json").read_text())["arc1"]
    tasks = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=root / "source/data/arc_agi_1")}
    if len(ids) != 40 or len(set(ids)) != 40:
        raise RuntimeError("Expected the registered 40-task screen")
    manifest["task_fingerprints"] = {i: content_hash(tasks[i].model_dump()) for i in ids}
    manifest["scientific_registration"] = {k: manifest[k] for k in ("condition", "revision", "served_model", "server_args", "max_model_len",
                                                                   "benchmark", "task_fingerprints", "source_sha256", "transport_retries")}
    atomic_json(root / "manifest.json", manifest)
    verify_files(root, manifest, full_weights=False)
    (root / "slowdown.sbatch").write_text(SLOWDOWN.replace("ROOT", str(root)))
    (root / "lanes.sbatch").write_text(LANES.replace("ROOT", str(root)).replace("CHECKOUT", str(args.checkout.resolve())))
    atomic_json(root / "preparation.json", {"artifact_root": str(root), "manifest_sha256": sha256(root / "manifest.json"),
                                            "inference_calls": 0, "frozen_tasks": 40, "measurement_seconds": 3 * BENCHMARK["window_seconds"],
                                            "resume_command": f"{root}/.venv/bin/python {root}/source/scripts/cerberos/run_durable_bench.py "
                                                              f"--root {root} --execute --resume"})
    print(json.dumps({"artifact_root": str(root), "inference_calls": 0, "ready_for_offline_tests": True}))


if __name__ == "__main__":
    main()
