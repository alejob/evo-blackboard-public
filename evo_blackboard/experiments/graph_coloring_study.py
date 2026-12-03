from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.11+ is required by the project
    tomllib = None  # type: ignore[assignment]

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evo_blackboard.agents.local_model import (
    DEFAULT_PROMPT_VERSION,
    prompt_content_hash,
    redact_url,
)
from evo_blackboard.benchmarks.graph_coloring import (
    GRAPH_COLORING_TASK_PROMPT_VERSION,
    generate_graph_coloring_split,
)
from evo_blackboard.benchmarks.prompting import benchmark_task_prompt_content_hash
from evo_blackboard.experiments.smoke import load_experiment_config, run_evolution_smoke
from evo_blackboard.genomes.contracts import CompletionMode, ExperimentConfig
from evo_blackboard.metrics.comparison import aggregate_study_comparisons


DEFAULT_STUDY_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "studies"
    / "graph_coloring_topology_study.toml"
)
DEFAULT_OLLAMA_STUDY_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "studies"
    / "graph_coloring_topology_study_ollama.toml"
)

_SENSITIVE_ENV_NAME_PATTERN = re.compile(
    r"(?:^|_)(?:API_?KEY|TOKEN|PASSWORD|PASSWD|SECRET|CREDENTIALS?)(?:$|_)",
    flags=re.IGNORECASE,
)
_BEARER_CREDENTIAL_PATTERN = re.compile(
    r"\bBearer\s+[A-Za-z0-9._~+/=-]+",
    flags=re.IGNORECASE,
)
_NAMED_CREDENTIAL_PATTERN = re.compile(
    r"(?P<prefix>\b(?:api[_-]?key|access[_-]?token|authorization|password|"
    r"passwd|secret|credentials?)\b[\"']?\s*[:=]\s*)"
    r"(?P<value>\"[^\"]*\"|'[^']*'|[^\s,;]+)",
    flags=re.IGNORECASE,
)
_CLI_CREDENTIAL_PATTERN = re.compile(
    r"(?P<prefix>--(?:api-key|access-token|token|password|secret)\s+)\S+",
    flags=re.IGNORECASE,
)
_URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", flags=re.IGNORECASE)
_MAX_FAILURE_MESSAGE_CHARACTERS = 8_192
_MAX_FAILURE_TRACEBACK_CHARACTERS = 65_536


class StudyAnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_endpoint: Literal["paired_exact_verified_accuracy_difference"] = (
        "paired_exact_verified_accuracy_difference"
    )
    confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)
    bootstrap_samples: int = Field(default=10_000, ge=100)
    bootstrap_seed: int = Field(strict=True)
    minimum_meaningful_accuracy_difference: float = Field(
        default=0.05,
        gt=0.0,
        lt=1.0,
    )
    decision_rule: Literal[
        "ci_lower_above_zero_and_point_estimate_meets_minimum_effect"
    ] = "ci_lower_above_zero_and_point_estimate_meets_minimum_effect"


class GraphColoringStudyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    study_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    provider_condition_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.:-]*$")
    design_tier: Literal["pilot", "confirmatory"] = "confirmatory"
    experiment_config: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    replicate_seeds: list[int] = Field(min_length=1)
    replicate_concurrency_limit: int = Field(default=1, strict=True, ge=1)
    analysis: StudyAnalysisConfig

    @model_validator(mode="after")
    def validate_replicates(self) -> "GraphColoringStudyConfig":
        if any(type(seed) is not int for seed in self.replicate_seeds):
            raise ValueError("every replicate seed must be an integer")
        if len(set(self.replicate_seeds)) != len(self.replicate_seeds):
            raise ValueError("replicate_seeds must be unique")
        if self.replicate_concurrency_limit > len(self.replicate_seeds):
            raise ValueError(
                "replicate_concurrency_limit cannot exceed the replicate count"
            )
        if self.design_tier == "confirmatory" and len(self.replicate_seeds) < 5:
            raise ValueError("a confirmatory study requires at least five independent replicate seeds")
        return self


@dataclass(frozen=True)
class LoadedGraphColoringStudy:
    study_path: Path
    study: GraphColoringStudyConfig
    experiment_path: Path
    experiment: ExperimentConfig
    fingerprint: str


def load_graph_coloring_study(path: str | Path) -> LoadedGraphColoringStudy:
    study_path = Path(path).resolve()
    if tomllib is None:  # pragma: no cover - guarded by the project Python requirement
        raise RuntimeError("graph-coloring study configs require Python 3.11 or newer")
    raw = tomllib.loads(study_path.read_text(encoding="utf-8"))
    study = GraphColoringStudyConfig.model_validate(raw)
    experiment_path = Path(study.experiment_config)
    if not experiment_path.is_absolute():
        experiment_path = (study_path.parent / experiment_path).resolve()
    experiment = load_experiment_config(experiment_path)
    _validate_experiment_design(study, experiment)
    canonical = json.dumps(
        {
            "study": study.model_dump(mode="json"),
            "experiment": experiment.model_dump(mode="json"),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    fingerprint = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return LoadedGraphColoringStudy(
        study_path=study_path,
        study=study,
        experiment_path=experiment_path,
        experiment=experiment,
        fingerprint=fingerprint,
    )


def _validate_experiment_design(
    study: GraphColoringStudyConfig,
    experiment: ExperimentConfig,
) -> None:
    if experiment.experiment_type != "graph_coloring_evolution":
        raise ValueError("the graph-coloring study accepts only graph_coloring_evolution templates")
    if experiment.benchmark.family != "graph_coloring":
        raise ValueError("the study benchmark family must be graph_coloring")
    generator = experiment.benchmark.graph_generator
    if generator is None:
        raise ValueError("a serious graph-coloring study requires benchmark.graph_generator")
    if not generator.ensure_chromatic_clique:
        raise ValueError("the study generator must guarantee the configured chromatic lower bound")
    if generator.problem_token_budget != experiment.execution.max_tokens:
        raise ValueError(
            "graph problem_token_budget must equal execution.max_tokens so the declared cap is authoritative"
        )
    if generator.problem_max_steps != experiment.execution.max_rounds:
        raise ValueError(
            "graph problem_max_steps must equal execution.max_rounds for an unambiguous protocol"
        )
    if experiment.execution.max_rounds < 2:
        raise ValueError("topology cannot affect prior-round visibility when max_rounds is less than two")
    if not experiment.execution.transitive_visibility:
        raise ValueError("the serious study must enforce directed-path visibility")
    if not experiment.ga.fixed_node_count or experiment.ga.min_nodes != experiment.ga.max_nodes:
        raise ValueError("the primary study must fix worker count and evolve directed edges only")
    if experiment.ga.min_nodes < 2:
        raise ValueError("the evolved topology condition requires at least two workers")
    if experiment.execution.genome_concurrency_limit is None:
        raise ValueError(
            "the serious study must explicitly declare execution.genome_concurrency_limit"
        )
    if experiment.execution.genome_concurrency_limit > experiment.ga.population_size:
        raise ValueError(
            "genome_concurrency_limit cannot exceed the configured study population"
        )
    if experiment.execution.worker_concurrency_limit > experiment.ga.max_nodes:
        raise ValueError(
            "worker_concurrency_limit cannot exceed the fixed workers per topology"
        )
    if experiment.ga.selection_mode != "rank_survivor":
        raise ValueError("the serious study uses the blind rank/survivor constructor condition")
    expected_provider_prefix = (
        "openrouter." if experiment.worker.backend == "api" else "ollama."
    )
    if not study.provider_condition_id.startswith(expected_provider_prefix):
        raise ValueError(
            "provider_condition_id must identify the configured OpenRouter or Ollama backend"
        )
    if experiment.baseline is None or not experiment.baseline.comparable:
        raise ValueError("the serious study requires a comparable token-matched solo baseline")
    if study.design_tier == "confirmatory":
        if experiment.baseline.matching_strategy != "equal_predeclared_ceiling":
            raise ValueError("confirmatory arms must use the same predeclared token ceiling")
        if experiment.execution.budget_prompt_estimator != "conservative_bytes_v1":
            raise ValueError("confirmatory runs require conservative prompt budget gating")
        if experiment.benchmark.evolution_count < 10:
            raise ValueError("a confirmatory study requires at least ten evolution instances")
        if experiment.benchmark.held_out_count < 20:
            raise ValueError("a confirmatory study requires at least twenty held-out instances")
        if experiment.ga.population_size < 4:
            raise ValueError("a confirmatory study requires a population of at least four topologies")
        if int(experiment.ga.max_generations or 0) < 3:
            raise ValueError("a confirmatory study requires at least three topology generations")


def build_study_plan(bundle: LoadedGraphColoringStudy) -> dict[str, Any]:
    # Revalidate copied/programmatically constructed bundles, not only files
    # returned directly by load_graph_coloring_study().
    _validate_experiment_design(bundle.study, bundle.experiment)
    experiment = bundle.experiment
    generator = experiment.benchmark.graph_generator
    assert generator is not None
    per_problem_budget = min(generator.problem_token_budget, experiment.execution.max_tokens)
    generation_count = int(experiment.ga.max_generations or 0)
    replicate_count = len(bundle.study.replicate_seeds)
    evolution_evaluations_per_replicate = (
        experiment.ga.population_size
        * generation_count
        * experiment.benchmark.evolution_count
    )
    held_out_pairs_per_replicate = experiment.benchmark.held_out_count

    split_manifests: list[dict[str, Any]] = []
    all_generator_seeds: set[int] = set()
    all_fingerprints: set[str] = set()
    for replicate_index, seed in enumerate(bundle.study.replicate_seeds):
        evolution, held_out = generate_graph_coloring_split(
            seed=seed,
            evolution_count=experiment.benchmark.evolution_count,
            held_out_count=experiment.benchmark.held_out_count,
            generation_config=generator,
        )
        problems = evolution + held_out
        generator_seeds = {problem.generator_seed for problem in problems}
        fingerprints = {problem.instance_fingerprint for problem in problems}
        if len(generator_seeds) != len(problems):
            raise ValueError(f"replicate {replicate_index} contains duplicate generator seeds")
        if len(fingerprints) != len(problems):
            raise ValueError(f"replicate {replicate_index} contains duplicate graph fingerprints")
        if all_generator_seeds & generator_seeds:
            raise ValueError("generator seed ranges overlap across study replicates")
        if all_fingerprints & fingerprints:
            raise ValueError("graph fingerprints overlap across study replicates")
        all_generator_seeds.update(generator_seeds)
        all_fingerprints.update(fingerprints)
        split_manifests.append(
            {
                "replicate_index": replicate_index,
                "seed": seed,
                "evolution": [_problem_manifest(problem) for problem in evolution],
                "held_out": [_problem_manifest(problem) for problem in held_out],
            }
        )

    evolution_evaluations = replicate_count * evolution_evaluations_per_replicate
    held_out_collective_evaluations = replicate_count * held_out_pairs_per_replicate
    held_out_no_communication_evaluations = held_out_collective_evaluations
    held_out_solo_evaluations = held_out_collective_evaluations
    maximum_tokens = per_problem_budget * (
        evolution_evaluations
        + held_out_collective_evaluations
        + held_out_no_communication_evaluations
        + held_out_solo_evaluations
    )
    collective_problem_evaluations = (
        evolution_evaluations
        + held_out_collective_evaluations
        + held_out_no_communication_evaluations
    )
    maximum_collective_worker_calls = (
        collective_problem_evaluations
        * experiment.ga.min_nodes
        * experiment.execution.max_rounds
    )
    constructor_policy = {
        "constructor_visibility": [
            "genome_ids",
            "rank_order",
            "survivor_labels",
            "parent_eligible_labels",
            "seed",
        ],
        "elite_fraction": "floor(population_size/2), minimum one",
        "recombination_probability": 0.35,
        "mutation_operator_distribution": {
            "add_edge": "uniform",
            "remove_edge": "uniform",
            "rewire_edge": "uniform",
        },
        "node_add_remove_operators": "disabled by fixed-N constructor mode",
        "latency_used_for_selection": False,
    }
    quality_objective = experiment.ga.quality_efficiency_objective
    quality_only_objective = experiment.ga.quality_only_objective
    if quality_objective is not None:
        selection_policy = {
            **constructor_policy,
            "version": quality_objective.version,
            "objective": quality_objective.model_dump(mode="json"),
            "capability_ranking_order": [
                "false_positive_rate ascending (hard zero gate)",
                "exact_success_rate descending",
                "minimum_semantic_score tier descending",
                "lower_tail_semantic_score tier descending",
                "mean_semantic_score tier descending",
                "parse_failure_rate ascending",
                "verification_success_rate descending",
                "genome_id ascending",
            ],
            "capability_phase_uses_cost": False,
            "efficiency_ranking_order": [
                "capability_retention feasibility first",
                "actual_token_cost ascending",
                "coordination_event_count ascending",
                "capability quality vector descending",
                "genome_id ascending",
            ],
            "phase_transition": (
                "same genome must clear the capability gate in consecutive "
                "evolution generations; held-out remains sealed"
            ),
            "confirmation_evidence_scope": (
                "same frozen evolution suite and provider seed; a stability "
                "re-evaluation, not independent statistical replication"
            ),
            "protected_archives": [
                "historical_quality_champion",
                "capability_reference",
                "quality_retaining_deployment_champion",
            ],
            "legacy_scalar_role": "diagnostic_only_not_selector",
        }
    elif quality_only_objective is not None:
        selection_policy = {
            **constructor_policy,
            "version": quality_only_objective.version,
            "objective": quality_only_objective.model_dump(mode="json"),
            "ranking_order": [
                "global well_colored_node_fraction descending",
                "genome_id ascending as deterministic identity tie-break",
            ],
            "selected_result_definition": (
                "for each graph, use the attempted coloring with the largest "
                "fraction of nodes incident to no monochromatic edge; aggregate "
                "conflict-free nodes over all evolution graphs"
            ),
            "excluded_from_ranking": [
                "exact_success_rate",
                "partial_edge_satisfaction_score",
                "parse_failure_rate",
                "false_positive_rate",
                "actual_token_cost",
                "coordination_event_count",
                "latency",
            ],
            "protected_archives": [
                "historical_well_colored_node_fraction_champion",
            ],
            "legacy_scalar_role": "diagnostic_only_not_selector",
        }
    else:
        selection_policy = {
            **constructor_policy,
            "version": "exact_lexicographic_rank_survivor_v1",
            "ranking_order": [
                "exact_success_rate descending",
                "partial_semantic_score descending",
                "actual_token_cost ascending",
                "coordination_event_count ascending",
                "genome_id ascending",
            ],
        }
    return {
        "study_id": bundle.study.study_id,
        "provider_condition_id": bundle.study.provider_condition_id,
        "design_tier": bundle.study.design_tier,
        "study_fingerprint": bundle.fingerprint,
        "implementation_fingerprint": _implementation_fingerprint(),
        "experiment_config_path": str(bundle.experiment_path),
        "output_dir": bundle.study.output_dir,
        "replicate_seeds": list(bundle.study.replicate_seeds),
        "replicate_concurrency_limit": bundle.study.replicate_concurrency_limit,
        "fixed_worker_count": experiment.ga.min_nodes,
        "provider_condition": {
            "condition_id": bundle.study.provider_condition_id,
            "backend": experiment.worker.backend,
            "provider_name": (
                "openrouter" if experiment.worker.backend == "api" else "ollama"
            ),
            "model_tag": experiment.worker.model_tag,
            "endpoint": redact_url(experiment.worker.endpoint),
            "timeout": experiment.worker.timeout,
            "num_predict": experiment.worker.num_predict,
            "num_ctx": experiment.worker.num_ctx,
            "retry_policy_version": "bounded_worker_call_retry_v1",
            "max_call_attempts": experiment.worker.max_call_attempts,
            "retry_backoff_seconds": experiment.worker.retry_backoff_seconds,
            "global_request_concurrency_limit": (
                experiment.worker.concurrency_limit
            ),
            "pooling_policy": "never_pool_across_provider_condition_id",
        },
        "evolved_genomic_fields": ["visibility_graph.directed_edges"],
        "frozen_fields": [
            "worker_model",
            "context_window",
            "serving_parallelism",
            "temperature",
            "top_p",
            "prompt_content",
            "parser",
            "verifier",
            "schedule",
            "permissions",
            "evidence_policy",
            "aggregation_rule",
            "worker_count",
            "concurrency_limits",
            "retry_policy",
        ],
        "primary_comparison": "evolved_fixed_N_topology_vs_same_model_solo",
        "topology_attribution_comparison": (
            "evolved_fixed_N_topology_vs_fixed_N_no_communication"
        ),
        "primary_endpoint": bundle.study.analysis.primary_endpoint,
        "secondary_endpoints": [
            "actual_provider_tokens",
            "held_out_execution_time_ms",
            "partial_edge_satisfaction_score",
            "well_colored_node_fraction",
            "fixed_N_no_communication_accuracy_difference",
            "evolution_search_tokens",
            "evolution_search_wall_time_ms",
        ],
        "analysis": bundle.study.analysis.model_dump(mode="json"),
        "selection_policy": selection_policy,
        "compute_matching_policy": {
            "version": "equal_predeclared_ceiling_stop_on_certification_v1",
            "ceiling_tokens_per_problem": per_problem_budget,
            "actual_usage_reported": True,
            "prompt_budget_estimator": experiment.execution.budget_prompt_estimator,
        },
        "concurrency_policy": {
            "version": "bounded_nested_parallelism_v1",
            "genome_concurrency_limit": (
                experiment.execution.genome_concurrency_limit
            ),
            "same_round_worker_concurrency_limit": (
                experiment.execution.worker_concurrency_limit
            ),
            "global_request_concurrency_limit": experiment.worker.concurrency_limit,
            "global_request_concurrency_scope": "per_replicate",
            "replicate_concurrency_limit": (
                bundle.study.replicate_concurrency_limit
            ),
            "study_request_concurrency_upper_bound": (
                bundle.study.replicate_concurrency_limit
                * experiment.worker.concurrency_limit
            ),
            "solo_held_out_problem_concurrency_limit": min(
                experiment.benchmark.held_out_count,
                experiment.worker.concurrency_limit,
            ),
            "global_scope": "experiment_outbound_model_calls",
            "serial_disable_value": 1,
            "fixed_across_genomes_and_held_out_collective_arms": True,
        },
        "prompt_parity_policy": {
            "system_prompt": "identical version and content hash",
            "task_renderer": "identical graph prompt renderer and alias mapping",
            "first_call_node_metadata": "worker_001 in both conditions",
            "solo_followup_protocol": "solo_self_correction_v1",
            "exact_rendered_prompt_equality_after_first_call": False,
        },
        "prompt_version": DEFAULT_PROMPT_VERSION,
        "prompt_content_hash": prompt_content_hash(DEFAULT_PROMPT_VERSION),
        "graph_task_prompt_version": GRAPH_COLORING_TASK_PROMPT_VERSION,
        "graph_task_prompt_content_hash": benchmark_task_prompt_content_hash(
            GRAPH_COLORING_TASK_PROMPT_VERSION
        ),
        "benchmark_generator": generator.model_dump(mode="json"),
        "split_manifests": split_manifests,
        "workload_upper_bound": {
            "evolution_problem_evaluations": evolution_evaluations,
            "evolved_held_out_problem_evaluations": held_out_collective_evaluations,
            "fixed_n_no_communication_problem_evaluations": (
                held_out_no_communication_evaluations
            ),
            "solo_held_out_problem_evaluations": held_out_solo_evaluations,
            "maximum_collective_worker_calls": maximum_collective_worker_calls,
            "per_problem_token_ceiling": per_problem_budget,
            "maximum_total_tokens": maximum_tokens,
            "note": "Token count is a conservative ceiling, not a cost forecast; verified runs stop early.",
        },
        "execution_semantics": {
            "held_out_pairing": "same graph and equal predeclared token ceiling",
            "held_out_arm_order": (
                "evolved topology, fixed-N no communication, then solo model"
            ),
            "within_topology_worker_calls": (
                "concurrent from a common round-start snapshot, bounded by the "
                "same-round worker limit, with a barrier before ordered commits"
            ),
            "solo_held_out_problem_calls": (
                "different held-out problems run concurrently up to the global request cap; "
                "self-correction attempts remain sequential within each problem and results "
                "are committed in deterministic held-out problem order"
            ),
            "per_replicate_request_cap": experiment.worker.concurrency_limit,
            "parallel_replicate_cap": bundle.study.replicate_concurrency_limit,
            "study_request_cap_upper_bound": (
                bundle.study.replicate_concurrency_limit
                * experiment.worker.concurrency_limit
            ),
            "time_role": "secondary outcome; never an evolution selector input",
            "held_out_seal": (
                "preflight materializes deterministic graphs only to commit content fingerprints; "
                "held-out task objects are never passed to evolution and are rematerialized for "
                "execution only after champion freeze"
            ),
        },
        "claim_scope": (
            "The mandatory primary contrast estimates evolved-collective versus solo-model performance. "
            "The paired fixed-N no-communication arm isolates the benefit of communication edges from "
            "worker count and repeated sampling; comparison with additional non-evolved static edge "
            "patterns would still be required to isolate optimization quality from communication itself. "
            "Results belong only to this provider_condition_id and must not be pooled with another provider condition."
        ),
    }


def _problem_manifest(problem: Any) -> dict[str, Any]:
    return {
        "problem_id": problem.problem_id,
        "split_label": problem.split_label,
        "generator_seed": problem.generator_seed,
        "instance_fingerprint": problem.instance_fingerprint,
        "node_count": len(problem.nodes),
        "edge_count": len(problem.edges),
        "color_count": problem.color_count,
        "token_budget": problem.token_budget,
        "max_steps": problem.max_steps,
    }


def compact_study_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Return a terminal-sized view while retaining the full frozen-plan identity."""

    compact = {key: value for key, value in plan.items() if key != "split_manifests"}
    compact["split_manifest_summary"] = [
        {
            "replicate_index": replicate["replicate_index"],
            "seed": replicate["seed"],
            "evolution_problem_count": len(replicate["evolution"]),
            "held_out_problem_count": len(replicate["held_out"]),
            "evolution_generator_seed_range": [
                replicate["evolution"][0]["generator_seed"],
                replicate["evolution"][-1]["generator_seed"],
            ],
            "held_out_generator_seed_range": [
                replicate["held_out"][0]["generator_seed"],
                replicate["held_out"][-1]["generator_seed"],
            ],
        }
        for replicate in plan.get("split_manifests", [])
    ]
    compact["full_split_manifest_note"] = (
        "Pass --full-manifest to print every locked problem ID and fingerprint."
    )
    return compact


def run_graph_coloring_study(
    bundle: LoadedGraphColoringStudy,
    *,
    completion_mode: Literal["configured", "fake"] = "configured",
    completion_fn: Any | None = None,
    resume: bool = False,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    plan = build_study_plan(bundle)
    root = Path(output_dir) if output_dir is not None else Path(bundle.study.output_dir)
    manifest_path = root / "study_manifest.json"
    summary_path = root / "study_summary.json"
    resolved_mode: CompletionMode = (
        "fake"
        if completion_mode == "fake"
        else ("live_api" if bundle.experiment.worker.backend == "api" else "live_ollama")
    )
    _prepare_output_root(
        root,
        manifest_path,
        bundle.fingerprint,
        implementation_fingerprint=str(plan["implementation_fingerprint"]),
        completion_mode=resolved_mode,
        resume=resume,
    )
    manifest = {
        **plan,
        "code_revision": _code_revision(),
        "python_version": sys.version.split()[0],
        "completion_mode": resolved_mode,
    }
    if not manifest_path.exists():
        _write_json_atomic(manifest_path, manifest)

    def execute_replicate(
        replicate_index: int,
        seed: int,
    ) -> tuple[int, dict[str, Any]]:
        replicate_dir = root / f"replicate_{replicate_index + 1:03d}_seed_{seed}"
        replicate_summary_path = replicate_dir / "summary.json"
        if replicate_summary_path.exists():
            if not resume:
                raise FileExistsError(f"replicate summary already exists: {replicate_summary_path}")
            summary = json.loads(replicate_summary_path.read_text(encoding="utf-8"))
            context = summary.get("study_context", {})
            if (
                context.get("study_fingerprint") != bundle.fingerprint
                or context.get("replicate_seed") != seed
                or context.get("provider_condition_id")
                != bundle.study.provider_condition_id
            ):
                raise ValueError(f"resume metadata mismatch in {replicate_summary_path}")
        else:
            if replicate_dir.exists() and any(replicate_dir.iterdir()):
                if not resume:
                    raise FileExistsError(
                        "partial replicate directory cannot be overwritten safely: "
                        f"{replicate_dir}"
                    )
                _quarantine_partial_replicate(
                    replicate_dir,
                    root=root,
                    study_fingerprint=bundle.fingerprint,
                    replicate_index=replicate_index,
                    seed=seed,
                )
            replicate_dir.mkdir(parents=True, exist_ok=True)
            experiment = _experiment_for_replicate(bundle.experiment, seed, replicate_dir)
            try:
                summary = run_evolution_smoke(
                    family="graph_coloring",
                    selection_mode=experiment.ga.selection_mode,
                    seed=seed,
                    completion_fn=completion_fn,
                    completion_mode=resolved_mode,
                    output_dir=str(replicate_dir),
                    worker_config=experiment.worker,
                    ga_config=experiment.ga.model_dump(mode="json"),
                    execution_config=experiment.execution.model_dump(mode="json"),
                    benchmark_config=experiment.benchmark.model_dump(mode="json"),
                    baseline_config=(
                        experiment.baseline.model_dump(mode="json")
                        if experiment.baseline is not None
                        else None
                    ),
                    fail_on_worker_error=True,
                    require_provider_token_counts=resolved_mode != "fake",
                    evaluate_no_communication_control=True,
                    summary_path=replicate_summary_path,
                )
            except Exception as exc:
                failure_path = (
                    root / f"failure_replicate_{replicate_index + 1:03d}.json"
                )
                api_key_env = bundle.experiment.worker.api_key_env
                diagnostic = _safe_exception_diagnostic(
                    exc,
                    additional_sensitive_env_names=(
                        (api_key_env,) if api_key_env else ()
                    ),
                )
                _write_json_atomic(
                    failure_path,
                    {
                        "failure_schema_version": "replicate_failure_v2",
                        "study_id": bundle.study.study_id,
                        "provider_condition_id": bundle.study.provider_condition_id,
                        "study_fingerprint": bundle.fingerprint,
                        "replicate_index": replicate_index,
                        "replicate_seed": seed,
                        "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                        "failure_log_path": str(failure_path),
                        **diagnostic,
                    },
                )
                print(
                    "EVO_REPLICATE_FAILURE "
                    + json.dumps(
                        {
                            "study_id": bundle.study.study_id,
                            "replicate_index": replicate_index,
                            "replicate_seed": seed,
                            "error_type": diagnostic["error_type"],
                            "message": diagnostic["message"],
                            "failure_log_path": str(failure_path),
                        },
                        sort_keys=True,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                raise
            summary["study_context"] = {
                "study_id": bundle.study.study_id,
                "provider_condition_id": bundle.study.provider_condition_id,
                "study_fingerprint": bundle.fingerprint,
                "replicate_index": replicate_index,
                "replicate_seed": seed,
                "design_tier": bundle.study.design_tier,
            }
            _write_json_atomic(replicate_summary_path, summary)
        return replicate_index, summary

    replicate_summaries_by_index: list[dict[str, Any] | None] = [
        None
    ] * len(bundle.study.replicate_seeds)
    replicate_limit = min(
        bundle.study.replicate_concurrency_limit,
        len(bundle.study.replicate_seeds),
    )

    def record_completed(
        replicate_index: int,
        summary: dict[str, Any],
    ) -> None:
        replicate_summaries_by_index[replicate_index] = summary
        completed = [
            item for item in replicate_summaries_by_index if item is not None
        ]
        _write_json_atomic(
            summary_path,
            _study_summary(bundle, manifest_path, completed),
        )

    if replicate_limit == 1:
        for replicate_index, seed in enumerate(bundle.study.replicate_seeds):
            completed_index, summary = execute_replicate(replicate_index, seed)
            record_completed(completed_index, summary)
    else:
        with ThreadPoolExecutor(
            max_workers=replicate_limit,
            thread_name_prefix="graph_coloring_replicate",
        ) as executor:
            futures = {
                executor.submit(execute_replicate, replicate_index, seed): (
                    replicate_index,
                    seed,
                )
                for replicate_index, seed in enumerate(
                    bundle.study.replicate_seeds
                )
            }
            for future in as_completed(futures):
                completed_index, summary = future.result()
                record_completed(completed_index, summary)

    replicate_summaries = [
        item for item in replicate_summaries_by_index if item is not None
    ]
    return _study_summary(bundle, manifest_path, replicate_summaries)


def _experiment_for_replicate(
    template: ExperimentConfig,
    seed: int,
    output_dir: Path,
) -> ExperimentConfig:
    payload = template.model_dump(mode="json")
    payload["seed"] = seed
    payload["output_dir"] = str(output_dir)
    payload["benchmark"]["split_seed"] = seed
    payload["worker"]["seed"] = seed
    payload["ga"]["seed"] = seed
    payload["execution"]["seed"] = seed
    if payload.get("baseline") is not None:
        payload["baseline"]["seed"] = seed
    return ExperimentConfig.model_validate(payload)


def _prepare_output_root(
    root: Path,
    manifest_path: Path,
    fingerprint: str,
    *,
    implementation_fingerprint: str,
    completion_mode: CompletionMode,
    resume: bool,
) -> None:
    if root.exists() and any(root.iterdir()):
        if not resume:
            raise FileExistsError(
                f"study output directory is not empty; choose a new directory or pass resume: {root}"
            )
        if not manifest_path.is_file():
            raise FileNotFoundError("resume requires the original study_manifest.json")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("study_fingerprint") != fingerprint:
            raise ValueError("resume study fingerprint does not match the existing manifest")
        if existing.get("implementation_fingerprint") != implementation_fingerprint:
            raise ValueError("resume implementation fingerprint does not match the existing manifest")
        if existing.get("completion_mode") != completion_mode:
            raise ValueError("resume completion mode does not match the existing manifest")
    else:
        root.mkdir(parents=True, exist_ok=True)


def _quarantine_partial_replicate(
    replicate_dir: Path,
    *,
    root: Path,
    study_fingerprint: str,
    replicate_index: int,
    seed: int,
) -> Path:
    failed_root = root / "failed_attempts"
    failed_root.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while True:
        target = failed_root / f"{replicate_dir.name}_attempt_{attempt:03d}"
        if not target.exists():
            break
        attempt += 1
    replicate_dir.replace(target)
    _write_json_atomic(
        target / "restart_record.json",
        {
            "study_fingerprint": study_fingerprint,
            "replicate_index": replicate_index,
            "replicate_seed": seed,
            "restart_attempt": attempt,
            "reason": "partial replicate quarantined before full locked-replicate restart",
        },
    )
    return target


def _study_summary(
    bundle: LoadedGraphColoringStudy,
    manifest_path: Path,
    replicate_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    mismatched_provider_conditions = [
        summary.get("study_context", {}).get("provider_condition_id")
        for summary in replicate_summaries
        if summary.get("study_context", {}).get("provider_condition_id")
        != bundle.study.provider_condition_id
    ]
    if mismatched_provider_conditions:
        raise ValueError(
            "replicate summaries from different provider conditions cannot be pooled"
        )
    comparisons = [
        summary["condition_comparison"]
        for summary in replicate_summaries
        if isinstance(summary.get("condition_comparison"), dict)
    ]
    aggregate = aggregate_study_comparisons(
        comparisons,
        bootstrap_seed=bundle.study.analysis.bootstrap_seed,
        bootstrap_samples=bundle.study.analysis.bootstrap_samples,
        confidence_level=bundle.study.analysis.confidence_level,
    )
    return {
        "study_id": bundle.study.study_id,
        "provider_condition_id": bundle.study.provider_condition_id,
        "study_fingerprint": bundle.fingerprint,
        "study_manifest_path": str(manifest_path),
        "completion_status": (
            "completed"
            if len(replicate_summaries) == len(bundle.study.replicate_seeds)
            else "in_progress"
        ),
        "completed_replicates": len(replicate_summaries),
        "planned_replicates": len(bundle.study.replicate_seeds),
        "replicates": [
            {
                "replicate_index": int(
                    summary.get("study_context", {}).get(
                        "replicate_index",
                        index,
                    )
                ),
                "seed": int(summary["seed"]),
                "summary_path": summary.get("summary_path"),
                "champion_genome_id": summary.get("champion_genome", {}).get("genome_id"),
                "phase_metrics": summary.get("phase_metrics"),
                "condition_comparison": summary.get("condition_comparison"),
                "topology_ablation_comparison": summary.get(
                    "topology_ablation_comparison"
                ),
            }
            for index, summary in enumerate(replicate_summaries)
        ],
        "resource_totals_by_phase": _aggregate_phase_metrics(replicate_summaries),
        "aggregate_comparison": aggregate,
        "primary_superiority_decision": _superiority_decision(
            aggregate,
            analysis=bundle.study.analysis,
            complete=(
                len(replicate_summaries) == len(bundle.study.replicate_seeds)
            ),
        ),
        "aggregate_topology_ablation": _aggregate_topology_ablation(
            replicate_summaries,
            bundle=bundle,
        ),
        "analysis": bundle.study.analysis.model_dump(mode="json"),
        "interpretation_guardrail": (
            "Inference is paired within held-out graph and clustered by independent topology-evolution replicate. "
            "Search cost is reported separately from held-out inference cost. Results must not be pooled across "
            "provider_condition_id values."
        ),
    }


def _superiority_decision(
    aggregate: dict[str, Any],
    *,
    analysis: StudyAnalysisConfig,
    complete: bool,
) -> dict[str, Any]:
    exact = aggregate.get("exact_accuracy", {})
    bootstrap = aggregate.get("bootstrap", {}).get("accuracy_delta")
    estimate = exact.get("delta") if isinstance(exact, dict) else None
    lower = bootstrap.get("lower") if isinstance(bootstrap, dict) else None
    passes = bool(
        complete
        and isinstance(estimate, (int, float))
        and isinstance(lower, (int, float))
        and float(lower) > 0.0
        and float(estimate) >= analysis.minimum_meaningful_accuracy_difference
    )
    return {
        "decision_rule": analysis.decision_rule,
        "minimum_meaningful_accuracy_difference": (
            analysis.minimum_meaningful_accuracy_difference
        ),
        "observed_accuracy_difference": estimate,
        "cluster_bootstrap_ci_lower": lower,
        "study_complete": complete,
        "superiority_supported": passes,
    }


def _aggregate_phase_metrics(
    replicate_summaries: list[dict[str, Any]],
) -> dict[str, dict[str, float | int]]:
    phases = (
        "evolution_search",
        "evolved_held_out",
        "fixed_n_no_communication_held_out",
        "solo_held_out",
    )
    totals: dict[str, dict[str, float | int]] = {}
    for phase in phases:
        records = [
            summary.get("phase_metrics", {}).get(phase, {})
            for summary in replicate_summaries
        ]
        totals[phase] = {
            "problem_evaluations": sum(
                int(record.get("problem_evaluations", 0)) for record in records
            ),
            "tokens": sum(int(record.get("token_total", 0)) for record in records),
            "summed_problem_execution_time_ms": sum(
                float(record.get("execution_time_ms", 0.0)) for record in records
            ),
            "wall_time_ms": sum(
                float(record.get("wall_time_ms", 0.0)) for record in records
            ),
        }
    return totals


def _aggregate_topology_ablation(
    replicate_summaries: list[dict[str, Any]],
    *,
    bundle: LoadedGraphColoringStudy,
) -> dict[str, Any]:
    comparisons: list[dict[str, Any]] = []
    for summary in replicate_summaries:
        raw = summary.get("topology_ablation_comparison")
        if not isinstance(raw, dict):
            continue
        transformed_rows = [
            {
                **row,
                "evolved_correct": row.get("left_correct"),
                "solo_correct": row.get("right_correct"),
                "evolved_partial_score": row.get("left_partial_score"),
                "solo_partial_score": row.get("right_partial_score"),
                "evolved_actual_tokens": row.get("left_actual_tokens"),
                "solo_actual_tokens": row.get("right_actual_tokens"),
                "evolved_execution_time_ms": row.get("left_execution_time_ms"),
                "solo_execution_time_ms": row.get("right_execution_time_ms"),
            }
            for row in raw.get("rows", [])
            if isinstance(row, dict)
        ]
        comparisons.append(
            {
                "replicate_id": raw.get("replicate_id"),
                "comparable": raw.get("comparable"),
                "rows": transformed_rows,
            }
        )
    return aggregate_study_comparisons(
        comparisons,
        bootstrap_seed=bundle.study.analysis.bootstrap_seed + 10_000,
        bootstrap_samples=bundle.study.analysis.bootstrap_samples,
        confidence_level=bundle.study.analysis.confidence_level,
    )


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _safe_exception_diagnostic(
    exc: BaseException,
    *,
    additional_sensitive_env_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Preserve actionable exception details without serializing locals or secrets."""

    message = str(exc).strip() or "<exception had no message>"
    formatted_traceback = "".join(
        traceback.TracebackException.from_exception(
            exc,
            capture_locals=False,
        ).format(chain=True)
    )
    safe_message, message_redactions = _redact_sensitive_text(
        message,
        additional_sensitive_env_names=additional_sensitive_env_names,
    )
    safe_traceback, traceback_redactions = _redact_sensitive_text(
        formatted_traceback,
        additional_sensitive_env_names=additional_sensitive_env_names,
    )
    safe_message, message_truncated = _truncate_diagnostic_text(
        safe_message,
        _MAX_FAILURE_MESSAGE_CHARACTERS,
    )
    safe_traceback, traceback_truncated = _truncate_diagnostic_text(
        safe_traceback,
        _MAX_FAILURE_TRACEBACK_CHARACTERS,
    )
    return {
        "error_type": type(exc).__name__,
        "message": safe_message,
        "traceback": safe_traceback,
        "message_truncated": message_truncated,
        "traceback_truncated": traceback_truncated,
        "diagnostic_redaction": {
            "version": "exception_diagnostic_redaction_v1",
            "capture_locals": False,
            "redaction_count": message_redactions + traceback_redactions,
        },
    }


def _redact_sensitive_text(
    text: str,
    *,
    additional_sensitive_env_names: tuple[str, ...] = (),
) -> tuple[str, int]:
    redacted = text
    redaction_count = 0
    sensitive_env_names = {
        name
        for name in os.environ
        if _SENSITIVE_ENV_NAME_PATTERN.search(name)
    }
    sensitive_env_names.update(additional_sensitive_env_names)
    sensitive_values = sorted(
        {
            os.environ[name]
            for name in sensitive_env_names
            if name in os.environ
            and os.environ[name]
            and len(os.environ[name]) >= 4
        },
        key=len,
        reverse=True,
    )
    for value in sensitive_values:
        occurrences = redacted.count(value)
        if occurrences:
            redacted = redacted.replace(value, "REDACTED")
            redaction_count += occurrences

    def redact_pattern(
        pattern: re.Pattern[str],
        replacement: Any,
    ) -> None:
        nonlocal redacted, redaction_count
        redacted, substitutions = pattern.subn(replacement, redacted)
        redaction_count += substitutions

    redact_pattern(_BEARER_CREDENTIAL_PATTERN, "Bearer REDACTED")
    redact_pattern(
        _NAMED_CREDENTIAL_PATTERN,
        lambda match: f"{match.group('prefix')}REDACTED",
    )
    redact_pattern(
        _CLI_CREDENTIAL_PATTERN,
        lambda match: f"{match.group('prefix')}REDACTED",
    )

    def redact_embedded_url(match: re.Match[str]) -> str:
        return redact_url(match.group(0)) or "<redacted-url>"

    redact_pattern(_URL_PATTERN, redact_embedded_url)
    return redacted, redaction_count


def _truncate_diagnostic_text(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    suffix = "\n... diagnostic truncated ..."
    return text[: limit - len(suffix)] + suffix, True


def _code_revision() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "worktree_dirty": None}
    return {"git_commit": commit, "worktree_dirty": dirty}


def _implementation_fingerprint() -> str:
    """Hash experiment code and frozen prompts without reading run artifacts or secrets."""

    repository_root = Path(__file__).resolve().parents[2]
    package_root = repository_root / "evo_blackboard"
    paths = (
        sorted(package_root.rglob("*.py"))
        + sorted((package_root / "agents" / "prompts").glob("*.txt"))
        + sorted((package_root / "benchmarks" / "prompts").glob("*.txt"))
    )
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(repository_root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate or explicitly launch the replicated graph-coloring topology-versus-solo study. "
            "Without --run this command is provider-free."
        )
    )
    parser.add_argument("--config", default=str(DEFAULT_STUDY_CONFIG))
    parser.add_argument("--run", action="store_true", help="Explicitly authorize experiment execution")
    parser.add_argument("--resume", action="store_true", help="Resume only matching completed replicate checkpoints")
    parser.add_argument("--completion-mode", choices=["configured", "fake"], default="configured")
    parser.add_argument("--output-dir", help="Override the study output directory")
    parser.add_argument(
        "--full-manifest",
        action="store_true",
        help="Print all deterministic split IDs and fingerprints during validation",
    )
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("--resume is valid only together with --run")
    bundle = load_graph_coloring_study(args.config)
    if not args.run:
        plan = build_study_plan(bundle)
        print(
            json.dumps(
                plan if args.full_manifest else compact_study_plan(plan),
                indent=2,
                sort_keys=True,
            )
        )
        return
    summary = run_graph_coloring_study(
        bundle,
        completion_mode=args.completion_mode,
        resume=args.resume,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
