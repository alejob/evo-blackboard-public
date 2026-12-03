"""Prepare fresh N-agent curves from the frozen predecessor; no model calls."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
import sys

MODULE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_ROOT if (MODULE_ROOT / "evo_blackboard").is_dir()
                       else MODULE_ROOT / "source"))
from evo_blackboard.experiments.checkpoint import atomic_json, read_checkpoint
from evo_blackboard.experiments.local_settings import validate_local_settings
from scripts.a12.curve_n import arms_for
from scripts.a16_cerberos.context import ContextGuard
from scripts.a16_cerberos.curve import board_jobs, proposer_jobs
from scripts.a16_cerberos.recovery import tasks_for
from scripts.a16_cerberos.runtime import sha256, verify_files


def successor_manifest(old: dict, root: Path, parent: Path, parent_hash: str,
                       agents: int = 25, max_model_len: int = 65536) -> dict:
    if agents != 25 or max_model_len < old["max_model_len"]:
        raise ValueError("Only the authorized 25-agent successor with full context is supported")
    m = deepcopy(old)
    for key in ("recovery", "previous_interrupted_study"):
        m.pop(key, None)
    curves = []
    per_pool = agents + sum(s.n_deliberators for s in arms_for(agents).values()) + agents - math.ceil(agents / 2)
    for spec in old["curves"]:
        c = deepcopy(spec)
        c.update(name=spec["name"].replace("curve10_", "curve25_"), agents=agents,
                 expected_calls=spec["tasks"] * spec["reps"] * per_pool)
        curves.append(c)
    m.update(condition="a16_cerberos_bf16_curve25_v1", curves=curves,
             attempts=sum(c["expected_calls"] for c in curves),
             output_path=str(root / "runs"), previous_responses_reused=0,
             max_model_len=max_model_len,
             predecessor={"artifact_root": str(parent), "manifest_sha256": parent_hash,
                          "policy": "start_only_after_successful_publication_and_replica_release"})
    m["decoding"].pop("attempts_per_task", None)  # This was inherited screen metadata.
    m["decoding"]["repetitions_per_task"] = 3
    m["server_args"][m["server_args"].index("--max-model-len") + 1] = str(max_model_len)
    registration = deepcopy(old["scientific_registration"])
    registration.pop("recovery", None)
    registration.update(condition=m["condition"], curves=curves, decoding=m["decoding"],
                        server_args=m["server_args"], predecessor=m["predecessor"],
                        context_preflight_policy="exact_tokenizer_all_calls_before_each_wave; preserve_32768_output")
    m["scientific_registration"] = registration
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--operators", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--capacity-only", action="store_true")
    args = parser.parse_args()
    root, parent = args.root.resolve(), args.parent.resolve()
    if root == parent or (root / "manifest.json").exists():
        raise RuntimeError("Successor must be a fresh, separate deployment")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    old = json.loads((parent / "manifest.json").read_text())
    verify_files(parent, old, full_weights=False)
    root.mkdir(parents=True, exist_ok=True)
    for name in old["source_sha256"]:
        target = root / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256(target) != old["source_sha256"][name]:
            raise RuntimeError("Existing successor source differs")
        if not target.exists():
            shutil.copyfile(parent / "source" / name, target)
    for name in old["runtime_sha256"]:
        shutil.copyfile(parent / name, root / name)
    if not (root / ".venv").exists():
        (root / ".venv").symlink_to((parent / ".venv").resolve(), target_is_directory=True)
    for name in ("runs", "logs", "metrics", "operators/v3"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for name in ("multi_gpu_control.py", "chain.py", "prepare_successor.py"):
        shutil.copyfile(args.operators / name, root / "operators/v3" / name)
    m = successor_manifest(old, root, parent, sha256(parent / "manifest.json"),
                           max_model_len=args.max_model_len)
    # New deployment utilities are registered separately; all worker prompts,
    # curve code and datasets retain their predecessor bytes.
    for name in ("multi_gpu_control.py", "chain.py", "prepare_successor.py"):
        target = root / "source/scripts/a16_cerberos" / name
        shutil.copyfile(args.operators / name, target)
        m["source_sha256"][str(target.relative_to(root / "source"))] = sha256(target)
    config = json.loads((Path(m["model_path"]) / "config.json").read_text())
    if m["max_model_len"] > config["text_config"]["max_position_embeddings"]:
        raise RuntimeError("Requested context exceeds model capacity")
    from transformers import AutoTokenizer
    guard = ContextGuard(AutoTokenizer.from_pretrained(m["model_path"], local_files_only=True),
                         m["max_model_len"])
    reports = {}
    for old_spec, spec in zip(old["curves"], m["curves"]):
        tasks = tasks_for(parent, old_spec)
        jobs = proposer_jobs(tasks, source=spec["source"], agents=25, reps=3, seed=spec["seed"])
        actual = {}
        for path in (parent / "runs" / old_spec["name"] / "checkpoints/calls").glob("*/*.json"):
            row = read_checkpoint(path)["value"]
            if row["phase"] == "propose":
                actual[(row["problem_id"], row["rep"], row["slot"])] = row
        preview = {}
        for task in tasks:
            for rep in range(3):
                available = [actual[(task.problem_id, rep, slot)] for slot in range(10)
                             if (task.problem_id, rep, slot) in actual]
                if len(available) != 10:
                    raise RuntimeError("All predecessor proposals must exist for capacity preview")
                # Deliberately repeat the largest posted responses; no fabricated
                # proposal is used in actual inference or scientific scoring.
                largest = max(available, key=lambda row: len(json.dumps(
                    {k: row.get(k) for k in ("grid", "rationale", "confidence")})))
                for slot in range(25):
                    preview[(task.problem_id, rep, slot)] = largest
        boards = board_jobs(tasks, preview, source=spec["source"], agents=25, reps=3, seed=spec["seed"])
        report = guard.check(jobs + boards, m["served_model"])
        report["board_preview"] = "largest_saved_10_agent_proposal_repeated; diagnostic_only"
        report["actual_board_preflight"] = "required_after_fresh_25_agent_proposals_before_dispatch"
        reports[spec["name"]] = report
    atomic_json(root / "capacity_preview.json", reports, replace=True)
    if args.capacity_only:
        print(json.dumps({name: {"max_prompt_tokens": rep["max_prompt_tokens"],
                                "required_with_full_output": rep["max_prompt_tokens"] + 32768}
                          for name, rep in reports.items()}, indent=2))
        return
    if any(rep["overflows"] for rep in reports.values()):
        atomic_json(root / "capacity_failure.json", reports, replace=True)
        raise RuntimeError("25-agent capacity preview exceeds context; no manifest frozen or work armed")
    # Confirm the current manual policy without admitting or changing GPUs.
    policy = json.loads((parent / "operator_resources_v2.json").read_text())
    atomic_json(root / "operator_resources_v2.json", policy, replace=True)
    atomic_json(root / "manifest.json", m)
    verify_files(root, m, full_weights=False)
    settings = validate_local_settings(model=m["served_model"], endpoint=m["endpoints"][0],
        temperature=1.0, extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        serving_manifest=root / "manifest.json")
    operator_hashes = {str(p.relative_to(root)): sha256(p) for p in (root / "operators/v3").glob("*.py")}
    plan = {"format": "successor_v1", "predecessor_root": str(parent),
            "predecessor_manifest_sha256": sha256(parent / "manifest.json"),
            "successor_root": str(root), "successor_manifest_sha256": sha256(root / "manifest.json"),
            "controller": "operators/v3/multi_gpu_control.py", "operator_sha256": operator_hashes}
    atomic_json(root / "chain_plan.json", plan)
    preflight = {"mode": "PREPARED ONLY", "source_host": "cerberos", "artifact_root": str(root),
                 "real_inference_calls": 0, "gpu_model_loads": 0, "expected_calls": m["attempts"],
                 "curves": [{k: c[k] for k in ("name", "tasks", "agents", "reps", "seed", "expected_calls")}
                            for c in m["curves"]], "settings": settings, "context_reports": reports,
                 "manifest_sha256": plan["successor_manifest_sha256"]}
    atomic_json(root / "preflight.json", preflight)
    print(json.dumps({**preflight, "context_reports": {name: {k: v for k, v in rep.items() if k != "overflows"}
                                                      for name, rep in reports.items()}}, indent=2))


if __name__ == "__main__":
    main()
