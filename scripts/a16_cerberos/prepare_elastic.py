"""Freeze a separate curve10 deployment and download only its registered inputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.checkpoint import atomic_json, content_hash
from evo_blackboard.experiments.local_settings import validate_local_settings
from scripts.a16_cerberos.curve import proposer_jobs
from scripts.a12.curve_n import arms_for
from scripts.a16_cerberos.runtime import sha256, verify_files

ARC1_REVISION = "399030444e0ab0cc8b4e199870fb20b863846f34"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--arc2-revision", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    assert ROOT == root / "source"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if (root / "manifest.json").exists():
        raise RuntimeError("Deployment already frozen; do not replace its scientific registration")
    manifest = json.loads((args.base / "manifest.json").read_text())
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True)
    indexed = {int(line.split(",")[0]): line.split(",")[1].strip() for line in raw.splitlines()}
    base_uuid = indexed[1]
    order = [1] + [i for i in sorted(indexed) if i != 1]
    replicas = [{"uuid": indexed[i], "index_at_preparation": i, "port": 18110 + n}
                for n, i in enumerate(order)]
    curves = [{"name": "curve10_" + name, "source": source, "agents": 10, "reps": 3,
               "seed": 116101 + n, "split": f"scripts/a10/curve_{name}.json",
               "data_root": "data/arc_agi_2" if source == "arc2" else "data/arc_agi_1"}
              for n, (name, source) in enumerate((("arc1", "arc1"), ("arc1_mid", "arc1"), ("arc2", "arc2")))]
    downloads = {}
    for spec in curves:
        ids = json.loads((ROOT / spec["split"]).read_text())["evolution_pool"]
        spec["tasks"] = len(ids)
        calls_per_pool = spec["agents"] + sum(s.n_deliberators for s in arms_for(spec["agents"]).values())
        calls_per_pool += spec["agents"] - math.ceil(spec["agents"] / 2)
        spec["expected_calls"] = len(ids) * spec["reps"] * calls_per_pool
        revision = args.arc2_revision if spec["source"] == "arc2" else ARC1_REVISION
        repo = "arcprize/ARC-AGI-2" if spec["source"] == "arc2" else "fchollet/ARC-AGI"
        for pid in ids:
            path = ROOT / spec["data_root"] / "evaluation" / (pid.rsplit("_", 1)[0] + ".json")
            downloads[path] = f"https://raw.githubusercontent.com/{repo}/{revision}/data/evaluation/{path.name}"
    def download(item):
        path, url = item
        with urllib.request.urlopen(url, timeout=60) as response:
            contents = response.read()
        json.loads(contents)
        if path.exists() and path.read_bytes() != contents:
            raise RuntimeError(f"Pinned task differs from the completed deployment: {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(download, downloads.items()))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True)
    prompt_max, task_count = 0, 0
    for spec in curves:
        by = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / spec["data_root"])}
        ids = json.loads((ROOT / spec["split"]).read_text())["evolution_pool"]
        tasks = [by[pid] for pid in ids]
        assert len(tasks) == spec["tasks"] and len(ids) == len(set(ids))
        task_count += len(tasks)
        spec["task_fingerprints"] = {t.problem_id: content_hash(t.model_dump()) for t in tasks}
        for job in proposer_jobs(tasks, source=spec["source"], agents=10, reps=1, seed=spec["seed"])[::10]:
            tokens = tokenizer.apply_chat_template(job.payload(manifest["served_model"])["messages"],
                tokenize=True, add_generation_prompt=True, enable_thinking=True, return_dict=False)
            prompt_max = max(prompt_max, len(tokens))
    assert task_count == 158
    assert prompt_max + 32768 <= manifest["max_model_len"]
    manifest.update({"condition": "a16_cerberos_bf16_elastic_curve_v1", "replicas": replicas,
        "base_gpu_uuid": base_uuid, "gpu_uuids": [r["uuid"] for r in replicas],
        "ports": [r["port"] for r in replicas],
        "endpoints": [f"http://127.0.0.1:{r['port']}/v1/chat/completions" for r in replicas],
        "output_path": str(root / "runs"), "curves": curves,
        "schedule": {"timezone": "America/Santiago", "expand": "00:00", "drain": "06:30",
                     "retire": "07:00", "drain_minutes": 30, "repeat_daily": True,
                     "inflight_policy": "finish_and_persist_before_retiring"},
        "attempts": sum(c["expected_calls"] for c in curves), "client_concurrency": 64,
        "active_requests_per_replica": 8, "request_timeout_seconds": None,
        "startup_timeout_seconds": None, "checkpoint": {"wall_time_seconds": None, "safety_margin_seconds": 0},
        "previous_responses_reused": 0,
        "dataset_revisions": {"arc1": ARC1_REVISION, "arc2": args.arc2_revision},
        "source_sha256": {}, "runtime_sha256": {}})
    manifest["scientific_registration"] = {k: manifest[k] for k in
        ("condition", "model_repo", "revision", "served_model", "vllm_version", "server_args",
         "decoding", "curves", "client_concurrency", "active_requests_per_replica", "schedule", "dataset_revisions")}
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and not any(p in ("__pycache__", ".pytest_cache") for p in path.parts):
            manifest["source_sha256"][str(path.relative_to(ROOT))] = sha256(path)
    for name in ("weights_receipt.json", "requirements.lock.txt"):
        manifest["runtime_sha256"][name] = sha256(root / name)
    verify_files(root, manifest, full_weights=False)
    # Reuse the strict settings check against the new frozen manifest too.
    atomic_json(root / "manifest.json", manifest)
    evidence = validate_local_settings(model=manifest["served_model"], endpoint=manifest["endpoints"][0],
        temperature=1.0, extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        serving_manifest=root / "manifest.json")
    preflight = {"mode": "PREPARED ONLY", "source_host": "cerberos", "artifact_root": str(root),
        "settings": evidence, "tasks": task_count, "expected_calls": manifest["attempts"],
        "max_proposer_prompt_tokens": prompt_max, "source_files": len(manifest["source_sha256"]),
        "schedule": manifest["schedule"], "base_gpu_uuid": base_uuid,
        "gpu_model_loads": 0, "real_inference_calls": 0}
    atomic_json(root / "preflight.json", preflight)
    print(json.dumps(preflight, indent=2))


if __name__ == "__main__":
    main()
