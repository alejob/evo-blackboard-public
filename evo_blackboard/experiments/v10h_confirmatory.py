"""Preflight and explicitly launch the frozen V10H confirmatory replicas.

Omitting ``--run`` is side-effect free: it validates the ten declarative
configs and the locked V10G-V2 implementation hashes without contacting
Ollama. Live execution is deliberately opt-in.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from evo_blackboard.experiments.two_agent_graph_coloring import (
    LoadedTwoAgentConfig,
    load_two_agent_config,
    run_two_agent_graph_coloring,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIRECTORY = (
    REPOSITORY_ROOT / "evo_blackboard" / "configs" / "diagnostics"
)
REMOTE_STUDY_ROOT = Path(
    "/home/tperezacle/evo_blackboard_zopi_quality_v1/runs/"
    "v10h_confirmatory_v1"
)
REPLICATE_SEEDS = tuple(range(2026082401, 2026082411))

# These hashes lock the implementation that produced the final V10G V2
# behavior. A mismatch requires a newly named protocol; it must never be
# waved through after inspecting confirmatory outcomes.
LOCKED_IMPLEMENTATION_SHA256 = {
    "evo_blackboard/orchestration/synchronous.py": (
        "6bb31b7c7bbadcb835a7a1dabbc5d71fd892646892ebe96f9f8c3f629ca52527"
    ),
    "evo_blackboard/genomes/contracts.py": (
        "9ef8c137b733cf92cc240abceb936d550f0af64b48ed5116e1a5363e3e9d58b7"
    ),
    "evo_blackboard/benchmarks/graph_coloring.py": (
        "d2167fc8c0c0b6c61d201fe5b08e54a2de49af02f01b91db7d40dbed16a2b176"
    ),
    "evo_blackboard/benchmarks/prompting.py": (
        "b6aad30923d09f67b0c58b49106f6f93f8cc19c19c4905c47495af0ed4ea4fc5"
    ),
    "evo_blackboard/benchmarks/prompts/graph_coloring_two_agent_audit_v1_13.txt": (
        "a6dcab7cf8cdfc69d2759df0e4abfa48b02c9a477989d29690c3ba77746680bf"
    ),
    "evo_blackboard/experiments/two_agent_graph_coloring.py": (
        "e6405accf9c698a4d810d72bcf44193b651d6e438a9a4f666f1a5db68a7266ab"
    ),
    "evo_blackboard/configs/prompts/v10g_minimal_causal_frontier_input_v1.txt": (
        "d50101fb50a5b6c2aa9392235aa864559406cd6949ff1578c7679ad664a2a5c4"
    ),
}


def config_path(replica: int, seed: int) -> Path:
    return CONFIG_DIRECTORY / (
        "graph_coloring_5_agent_audit_ollama_zopi_v10h_confirmatory_"
        f"v10g_v2_rep{replica:02d}_seed{seed}.toml"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_implementation_lock() -> None:
    mismatches: list[str] = []
    for relative_path, expected_hash in LOCKED_IMPLEMENTATION_SHA256.items():
        path = REPOSITORY_ROOT / relative_path
        actual_hash = _sha256(path) if path.is_file() else "missing"
        if actual_hash != expected_hash:
            mismatches.append(
                f"{relative_path}: expected {expected_hash}, got {actual_hash}"
            )
    if mismatches:
        raise ValueError(
            "V10H implementation lock mismatch; create a newly named protocol "
            "instead of modifying this study:\n" + "\n".join(mismatches)
        )


def _require(name: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(f"V10H {name} must be {expected!r}, got {actual!r}")


def _validate_replica(
    bundle: LoadedTwoAgentConfig,
    *,
    replica: int,
    seed: int,
) -> None:
    config = bundle.config
    expected_output = REMOTE_STUDY_ROOT / f"rep{replica:02d}_seed{seed}"
    _require("seed", config.seed, seed)
    _require("split seed", config.benchmark.split_seed, seed)
    _require("worker seed", config.worker.seed, seed)
    _require("execution seed", config.execution.seed, seed)
    _require("baseline seed", config.baseline.seed, seed)
    _require("output directory", config.output_dir, str(expected_output))
    _require("worker count", config.worker_count, 5)
    _require("topology", config.connectivity.topology, "fully_connected")
    _require(
        "frontier initiator",
        config.connectivity.initiator_node_id,
        "worker_001",
    )
    _require("stop policy", config.continue_after_verified, False)
    _require(
        "context policy",
        config.context_policy,
        "causal_frontier_minimal_hybrid_v10g_v1",
    )
    _require("same-round retries", config.no_change_retry_limit, 2)
    _require("exhaustion stages", config.same_parent_stall_exhaustion_limit, 4)
    _require("stall termination", config.terminate_on_stalled_parents, False)
    _require(
        "restart distance",
        config.restart_equal_conflict_min_hamming_distance,
        5,
    )
    _require("partition", config.benchmark.partition, "held_out")
    _require("problems per replica", config.benchmark.problem_count, 1)
    generator = config.benchmark.graph_generator
    _require("generator version", generator.version, "two_agent_audit_v1")
    _require("minimum nodes", generator.min_nodes, 20)
    _require("maximum nodes", generator.max_nodes, 20)
    _require("color count", generator.color_count, 3)
    _require(
        "cross-color probability",
        generator.cross_color_edge_probability,
        0.28,
    )
    _require("chromatic clique", generator.ensure_chromatic_clique, True)
    _require(
        "problem token ceiling",
        generator.problem_token_budget,
        150_000_000,
    )
    _require("problem step ceiling", generator.problem_max_steps, 300)
    worker = config.worker
    _require("backend", worker.backend, "ollama")
    _require("model", worker.model_tag, "gemma3:4b")
    _require("temperature", worker.temperature, 0.0)
    _require("top_p", worker.top_p, 1.0)
    _require("provider concurrency", worker.concurrency_limit, 5)
    _require("endpoint", worker.endpoint, "http://127.0.0.1:11500/api/generate")
    _require("timeout", worker.timeout, 600)
    _require("num_predict", worker.num_predict, 2048)
    _require("num_ctx", worker.num_ctx, 131_072)
    _require("provider attempts", worker.max_call_attempts, 3)
    _require("retry backoff", worker.retry_backoff_seconds, 2.0)
    _require(
        "structured output policy",
        worker.structured_output_policy,
        "graph_coloring_v10g_minimal_hybrid_v1",
    )
    execution = config.execution
    _require("execution protocol", execution.protocol, "causal_frontier_rounds")
    _require("maximum rounds", execution.max_rounds, 300)
    _require("token ceiling", execution.max_tokens, 150_000_000)
    _require("transitive visibility", execution.transitive_visibility, True)
    _require(
        "budget estimator",
        execution.budget_prompt_estimator,
        "conservative_bytes_v1",
    )
    _require("genome concurrency", execution.genome_concurrency_limit, 5)
    _require("worker concurrency", execution.worker_concurrency_limit, 5)
    _require(
        "baseline type",
        config.baseline.baseline_type,
        "solo_token_matched",
    )
    _require("baseline ceiling", config.baseline.token_budget, 150_000_000)
    _require("baseline comparable", config.baseline.comparable, True)
    _require(
        "baseline matching",
        config.baseline.matching_strategy,
        "concrete_consumed_target",
    )


def validate_protocol(
    *,
    check_implementation_lock: bool = True,
) -> list[LoadedTwoAgentConfig]:
    """Return all replicas only after the complete frozen protocol validates."""

    if check_implementation_lock:
        _validate_implementation_lock()
    bundles: list[LoadedTwoAgentConfig] = []
    for replica, seed in enumerate(REPLICATE_SEEDS, start=1):
        bundle = load_two_agent_config(config_path(replica, seed))
        _validate_replica(bundle, replica=replica, seed=seed)
        bundles.append(bundle)
    prompt_hashes = {bundle.input_prompt_hash for bundle in bundles}
    if len(prompt_hashes) != 1:
        raise ValueError("V10H replicas do not share one frozen input prompt")
    return bundles


def _run_all(
    bundles: list[LoadedTwoAgentConfig],
    *,
    resume: bool,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for bundle in bundles:
        output_dir = Path(bundle.config.output_dir)
        summary_path = output_dir / "summary.json"
        if output_dir.exists():
            if resume and summary_path.is_file():
                summaries.append(
                    json.loads(summary_path.read_text(encoding="utf-8"))
                )
                continue
            raise FileExistsError(
                f"refusing to overwrite V10H output directory: {output_dir}"
            )
        summaries.append(
            run_two_agent_graph_coloring(bundle, completion_mode="configured")
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate or explicitly run frozen V10H confirmatory replicas."
        )
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help=(
            "Contact configured Ollama and run all replicas; omission is "
            "preflight only."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="With --run, skip replicas that already contain summary.json.",
    )
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("--resume requires --run")
    bundles = validate_protocol()
    if not args.run:
        print(
            json.dumps(
                {
                    "status": "validated_not_run",
                    "study": "v10h_confirmatory_v1",
                    "replicate_count": len(bundles),
                    "seeds": list(REPLICATE_SEEDS),
                    "implementation_lock": "matched",
                    "provider_contacted": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    summaries = _run_all(bundles, resume=args.resume)
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
