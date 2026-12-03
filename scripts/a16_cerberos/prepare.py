"""Freeze a prepared Cerberos deployment using CPU-only checks; never serve a model."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a16_cerberos.runtime import sha256, server_command, verify_files
from scripts.a16_cerberos.screen import make_jobs
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks

REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"
ARC_REVISION = "399030444e0ab0cc8b4e199870fb20b863846f34"
GPU_UUIDS = ["GPU-0e020cc2-0349-03c6-a8a0-c5adc618d119",
            "GPU-1c09d521-7a5a-1730-bb9a-b4b49ce8e127",
            "GPU-1cb8d4f9-cc0a-93b6-e81f-c40c8e422def",
            "GPU-dee0b096-9800-8746-23ff-a35d87f51f3e",
            "GPU-111ed888-86b2-a405-7188-2b07ab139466",
            "GPU-c5fa1451-329b-d326-e70b-1626265b3e80"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--unlimited", action="store_true",
                        help="Explicitly authorized absence of HTTP/startup/allocation cutoffs")
    args = parser.parse_args()
    root = args.root.resolve()
    if (root / "manifest.json").exists():
        raise RuntimeError("Manifest already frozen; do not silently replace a condition")
    assert ROOT == root / "source", "Run from the staged snapshot"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    pool = json.loads((ROOT / "scripts/a16/screen_pool.json").read_text())
    data = ROOT / "data/arc_agi_1/evaluation"
    data.mkdir(parents=True, exist_ok=True)

    def download(pid):
        path = data / f"{pid.rsplit('_', 1)[0]}.json"
        url = f"https://raw.githubusercontent.com/fchollet/ARC-AGI/{ARC_REVISION}/data/evaluation/{path.name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            contents = response.read()
        json.loads(contents)
        if path.exists() and path.read_bytes() != contents:
            raise RuntimeError(f"Pinned task differs: {pid}")
        path.write_bytes(contents)

    with ThreadPoolExecutor(max_workers=4) as pool_executor:
        list(pool_executor.map(download, pool["arc1"]))
    by = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    tasks = [by[pid] for pid in pool["arc1"]]
    assert len(tasks) == len(set(pool["arc1"])) == 40
    receipt = json.loads((root / "weights_receipt.json").read_text())
    assert receipt["revision"] == REVISION and receipt["dtype_counts"] == {"BF16": 1188}
    assert importlib.metadata.version("vllm") == "0.30.0"
    ports = list(range(18010, 18016))
    manifest = {
        "condition": "a16_cerberos_vllm_bf16_durable_v1", "host": "cerberos",
        "model_repo": "google/gemma-4-31B-it", "revision": REVISION,
        "model_path": receipt["remote_path"], "served_model": "google/gemma-4-31b-it",
        "vllm_version": "0.30.0", "arc_revision": ARC_REVISION,
        "gpu_uuids": GPU_UUIDS, "ports": ports,
        "endpoints": [f"http://127.0.0.1:{p}/v1/chat/completions" for p in ports],
        "output_path": str(root / "runs/a16_screen_bf16_v1"),
        "client_concurrency": 64, "attempts": 160, "max_model_len": 49152,
        "server_args": ["--dtype", "bfloat16", "--max-model-len", "49152",
                        "--max-num-seqs", "8", "--max-num-batched-tokens", "8192",
                        "--gpu-memory-utilization", "0.90", "--tensor-parallel-size", "1",
                        "--enable-prefix-caching", "--reasoning-parser", "gemma4",
                        "--structured-outputs-config", '{"backend":"xgrammar","enable_in_reasoning":false}',
                        "--generation-config", "vllm", "--seed", "116001",
                        "--limit-mm-per-prompt", '{"image":0,"audio":0,"video":0}'],
        "decoding": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 32768,
                     "enable_thinking": True, "base_seed": 116001, "attempts_per_task": 4},
        "source_sha256": {}, "runtime_sha256": {},
    }
    if args.unlimited:
        manifest.update({
            "condition": "a16_cerberos_vllm_bf16_unlimited_v2",
            "output_path": str(root / "runs/a16_screen_bf16_unlimited_v2"),
            "request_timeout_seconds": None, "startup_timeout_seconds": None,
            "checkpoint": {"wall_time_seconds": None, "safety_margin_seconds": 0},
            "record_throughput": True,
            "server_environment": {"PATH_prepend": str(root / ".venv/bin"),
                "OMP_NUM_THREADS": "8", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"},
            "previous_interrupted_study": "/home/tperezacle/a16_vllm_gemma4_bf16/runs/a16_screen_bf16_v1",
            "previous_responses_reused": 0,
        })
    # Parse/validate all chosen vLLM flags, without invoking its server command.
    from vllm.entrypoints.launchers.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.reasoning import ReasoningParserManager
    from vllm.model_executor.models.registry import ModelRegistry
    cmd = server_command(root, manifest, ports[0])
    cli = make_arg_parser(FlexibleArgumentParser())
    parsed = cli.parse_args(["--model", manifest["model_path"], *cmd[3:]])
    validate_parsed_serve_args(parsed)
    ReasoningParserManager.get_reasoning_parser("gemma4")
    assert "Gemma4ForConditionalGeneration" in ModelRegistry.get_supported_archs()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True)
    jobs = make_jobs(tasks, manifest["endpoints"], manifest["served_model"])
    prompt_lengths = {}
    for job in jobs[::4]:
        rendered = tokenizer.apply_chat_template(job.payload["messages"], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=True)
        assert "<|think|>" in rendered
        tokens = tokenizer.apply_chat_template(job.payload["messages"], tokenize=True,
                                               add_generation_prompt=True, enable_thinking=True,
                                               return_dict=False)
        assert isinstance(tokens, list) and all(isinstance(token, int) for token in tokens)
        prompt_lengths[job.task.problem_id] = len(tokens)
    assert max(prompt_lengths.values()) + 32768 <= manifest["max_model_len"]
    import xgrammar
    grammar_compiler = xgrammar.GrammarCompiler(xgrammar.TokenizerInfo.from_huggingface(tokenizer))
    for job in jobs[::4]:
        schema = job.payload["response_format"]["json_schema"]["schema"]
        grammar_compiler.compile_json_schema(json.dumps(schema))
    import torch
    arch_flags = torch._C._cuda_getArchFlags()
    assert "sm_120" in arch_flags, "Blackwell compute capability missing from installed wheel"
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and ".pytest_cache" not in path.parts:
            manifest["source_sha256"][str(path.relative_to(ROOT))] = sha256(path)
    for name in ("weights_receipt.json", "requirements.lock.txt"):
        manifest["runtime_sha256"][name] = sha256(root / name)
    versions = {name: importlib.metadata.version(name) for name in
                ("vllm", "torch", "transformers", "pydantic", "xgrammar", "pytest")}
    manifest["package_versions"] = versions
    verify_files(root, manifest, full_weights=False)
    preflight = {"mode": "offline_only", "source_host": "cerberos", "remote_root": str(root),
                 "versions": versions, "attempts": len(jobs), "tasks": len(tasks),
                 "prompt_tokens_max": max(prompt_lengths.values()), "prompt_tokens": prompt_lengths,
                 "thinking_template_verified": True, "reasoning_parser": "gemma4",
                 "model_architecture_registered": True, "server_cli_validated": True,
                 "json_schemas_cpu_compiled": 40, "torch_cuda_arch_flags": arch_flags,
                 "gpu_model_loads": 0, "real_inference_calls": 0}
    preflight["time_limits_disabled"] = args.unlimited
    (root / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(preflight, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
