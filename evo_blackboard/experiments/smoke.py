from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Callable
from dataclasses import asdict, replace
from math import ceil
from pathlib import Path
from threading import RLock
from typing import Any, Literal, TypeVar, cast
from urllib.parse import urlsplit

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - compatibility for local Python < 3.11
    tomllib = None  # type: ignore[assignment]

from evo_blackboard.agents.local_model import (
    DEFAULT_API_ENDPOINT,
    DEFAULT_API_KEY_ENV,
    DEFAULT_API_WORKER_MODEL,
    DEFAULT_GRAPH_COLORING_WORKER_MODEL,
    DEFAULT_GPQA_WORKER_MODEL,
    DEFAULT_OLLAMA_ENDPOINT,
    DEFAULT_OLLAMA_TIMEOUT,
    DEFAULT_PARSER_VERSION,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_VERIFIER_VERSION,
    CompletionClient,
    client_from_manifest,
    manifest_for_recording,
    prompt_content_hash,
    redact_client_config,
    runtime_provider_metadata,
)
from evo_blackboard.baselines.solo import compare_baseline_conditions, run_solo_baseline
from evo_blackboard.benchmarks.gpqa import GPQAQuestion, deterministic_split as gpqa_split, load_smoke_gpqa
from evo_blackboard.benchmarks.graph_coloring import (
    GraphColoringProblem,
    generate_graph_coloring_partition,
    generate_graph_coloring_split,
)
from evo_blackboard.benchmarks.open_ended import TYPE2_PARSER_VERSION, TYPE2_PROMPT_VERSION, TYPE2_VERIFIER_VERSION, deterministic_type2_split, load_smoke_type2_problems
from evo_blackboard.evolution.selection import (
    CapabilityGateState,
    EvaluationSummary,
    advance_capability_gate,
    build_blind_input,
    build_blind_input_from_ranked,
    construct_next_generation,
    rank_quality_then_efficiency,
    rank_evaluation_summaries,
    rank_well_colored_nodes_only,
    retains_capability,
    scalar_fitness,
    select_efficiency_champion,
    select_historical_quality_champion,
    select_historical_well_colored_nodes_champion,
    stopping_decision,
)
from evo_blackboard.genomes.contracts import BaselineBudgetConfig, CompletionMode, EvidenceStatus, ExecutionProtocolConfig, ExperimentConfig, GAConfig, Genome, ProviderRuntimeMetadata, QualityEfficiencyObjectiveConfig, QualityOnlyObjectiveConfig, WorkerBackendConfig, WorkerManifest
from evo_blackboard.metrics.comparison import (
    build_condition_comparison,
    build_trace_condition_comparison,
)
from evo_blackboard.genomes.topology import (
    TYPE2_ARTIFACTS,
    make_topology_child,
    random_genome,
    validate_genome,
    with_artifact_permissions,
)
from evo_blackboard.metrics.tracing import compute_trace_metrics, population_genomic_diversity, write_trace
from evo_blackboard.orchestration.synchronous import run_synchronous_problem, run_type2_problem
from evo_blackboard.orchestration.concurrency import RequestConcurrencyLimiter
from evo_blackboard.experiments.status import RunStatusReporter

ConfiguredCompletionMode = Literal["fake", "live_ollama", "live_api", "configured"]
T = TypeVar("T")
U = TypeVar("U")


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    data = _load_toml(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig.model_validate(data)


def _load_toml(text: str) -> dict[str, Any]:
    if tomllib is not None:
        return tomllib.loads(text)
    data: dict[str, Any] = {}
    current = data
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            table = line[1:-1].strip()
            current = data.setdefault(table, {})
            continue
        key, raw_value = line.split("=", 1)
        current[key.strip()] = _parse_simple_toml_value(raw_value.strip())
    return data


def _parse_simple_toml_value(raw_value: str) -> Any:
    if raw_value in {"true", "false"}:
        return raw_value == "true"
    if raw_value.startswith('"') and raw_value.endswith('"'):
        return json.loads(raw_value)
    try:
        return int(raw_value)
    except ValueError:
        pass
    try:
        return float(raw_value)
    except ValueError:
        return raw_value


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp_path.replace(path)


def _progress_bar(done: int, total: int, *, width: int = 28) -> str:
    if total <= 0:
        return "[----------------------------] 0/0"
    clamped_done = max(0, min(done, total))
    filled = int(width * clamped_done / total)
    return f"[{'#' * filled}{'-' * (width - filled)}] {done}/{total}"


def _parallel_evaluation_limit(
    manifest: WorkerManifest,
    population_size: int,
    configured_limit: int | None = None,
) -> int:
    requested = manifest.concurrency_limit if configured_limit is None else configured_limit
    if isinstance(requested, bool) or requested < 1:
        raise ValueError("genome concurrency limit must be a positive integer")
    return max(1, min(population_size, requested))


def _execution_protocol(
    *,
    seed: int,
    defaults: dict[str, Any],
    configured: dict[str, Any] | None,
) -> dict[str, Any]:
    return ExecutionProtocolConfig.model_validate(
        {
            **defaults,
            "seed": seed,
            **(configured or {}),
        }
    ).model_dump(mode="json")


def _concurrency_payload(
    *,
    manifest: WorkerManifest,
    configured_genome_limit: int,
    effective_genome_limit: int,
    worker_limit: int,
    worker_capacity: int,
    request_limiter: RequestConcurrencyLimiter,
    genome_limit_source: str,
) -> dict[str, Any]:
    effective_worker_limit = min(
        worker_limit,
        worker_capacity,
        manifest.concurrency_limit,
    )
    return {
        "concurrency_scope": "experiment_outbound_model_calls",
        # The unqualified fields are retained for artifact compatibility.
        "genome_concurrency_limit": effective_genome_limit,
        "configured_genome_concurrency_limit": configured_genome_limit,
        "effective_genome_concurrency_limit": effective_genome_limit,
        "genome_concurrency_limit_source": genome_limit_source,
        "same_round_worker_concurrency_limit": worker_limit,
        "configured_same_round_worker_concurrency_limit": worker_limit,
        "effective_same_round_worker_concurrency_limit": effective_worker_limit,
        "worker_capacity_used_for_effective_limit": worker_capacity,
        "global_request_concurrency_limit": manifest.concurrency_limit,
        "global_peak_in_flight": request_limiter.peak,
        "global_request_acquisitions": request_limiter.snapshot()[
            "global_request_acquisitions"
        ],
        "serial_disable_value": 1,
    }


def _map_ordered(
    items: list[U],
    *,
    max_workers: int,
    evaluate_item: Callable[[int, U], T],
) -> list[T]:
    if isinstance(max_workers, bool) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if max_workers <= 1 or len(items) <= 1:
        return [evaluate_item(index, item) for index, item in enumerate(items)]

    missing = object()
    results: list[T | object] = [missing] * len(items)
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as executor:
        futures = {
            executor.submit(evaluate_item, index, item): index
            for index, item in enumerate(items)
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    if any(result is missing for result in results):
        raise RuntimeError("parallel evaluation completed with missing results")
    return [cast(T, item) for item in results]


def _map_population(
    population: list[Genome],
    *,
    max_workers: int,
    evaluate_genome: Callable[[int, Genome], T],
) -> list[T]:
    return _map_ordered(
        population,
        max_workers=max_workers,
        evaluate_item=evaluate_genome,
    )


def _completion_mode_from_backend(backend: str) -> CompletionMode:
    return "live_api" if backend == "api" else "live_ollama"


def _resolve_configured_completion_mode(config: ExperimentConfig, completion_mode: ConfiguredCompletionMode) -> CompletionMode:
    if completion_mode == "configured":
        return _completion_mode_from_backend(config.worker.backend)
    return completion_mode


def _summary_target(out: Path, summary_path: str | Path | None) -> Path:
    return Path(summary_path) if summary_path is not None else out / "summary.json"


def _client_config_for_recording(manifest: WorkerManifest, client: CompletionClient | None) -> dict[str, Any]:
    snapshot = client.config_snapshot() if client is not None else client_from_manifest(manifest).config_snapshot()
    return redact_client_config(snapshot)


def _provider_metadata_for_summary(
    manifest: WorkerManifest,
    completion_mode: CompletionMode,
    *,
    token_budget: int | None = None,
) -> ProviderRuntimeMetadata:
    return runtime_provider_metadata(
        manifest,
        completion_mode,
        token_budget=token_budget,
        availability_checked=completion_mode != "fake",
    )


def _run_status_payload(reporter: RunStatusReporter | None) -> dict[str, Any]:
    return reporter.snapshot().model_dump(mode="json") if reporter is not None else {}


def _run_info_payload(reporter: RunStatusReporter | None) -> dict[str, Any]:
    return reporter.run_info() if reporter is not None else {}


def _aggregate_token_usage(traces: list[Any]) -> dict[str, int]:
    keys = {key for trace in traces for key in trace.token_usage}
    keys.update({"prompt", "completion", "total", "api_attempts"})
    return {
        key: sum(int(trace.token_usage.get(key, 0)) for trace in traces)
        for key in sorted(keys)
    }


def _aggregate_baseline_token_usage(results: list[dict[str, Any]]) -> dict[str, int]:
    """Aggregate actual solo usage from the same per-attempt records used for comparison."""

    prompt_tokens = sum(int(item.get("prompt_tokens", 0)) for item in results)
    completion_tokens = sum(int(item.get("completion_tokens", 0)) for item in results)
    if not prompt_tokens and not completion_tokens:
        prompt_tokens = sum(
            int(attempt.get("prompt_tokens", 0))
            for item in results
            for attempt in item.get("attempt_records", [])
        )
        completion_tokens = sum(
            int(attempt.get("completion_tokens", 0))
            for item in results
            for attempt in item.get("attempt_records", [])
        )
    api_attempts = sum(
        int(attempt.get("provider_token_usage", {}).get("api_attempts", 0))
        for item in results
        for attempt in item.get("attempt_records", [])
    )
    token_used = sum(int(item.get("token_used", 0)) for item in results)
    return {
        "prompt": prompt_tokens,
        "completion": completion_tokens,
        "total": token_used or prompt_tokens + completion_tokens,
        "api_attempts": api_attempts,
    }


def _trace_phase_metrics(traces: list[Any], *, wall_time_ms: float) -> dict[str, Any]:
    token_usage = _aggregate_token_usage(traces)
    payload = {
        "problem_evaluations": len(traces),
        "token_usage": token_usage,
        "token_total": int(token_usage.get("total", 0)),
        "execution_time_ms": sum(float(trace.execution_time_ms) for trace in traces),
        "wall_time_ms": wall_time_ms,
        "successful_problems": sum(1 for trace in traces if trace.final_candidate is not None),
        "failed_calls": sum(int(trace.token_usage.get("calls_failed", 0)) for trace in traces),
    }
    if traces and all(
        trace.problem.family == "graph_coloring" for trace in traces
    ):
        graph_quality = _standard_evaluation_summary(
            "__phase_graph_quality__",
            traces,
            [],
        )
        payload["graph_coloring_quality"] = _quality_only_signal_payload(
            graph_quality
        )
    return payload


def _empty_trace_phase_accumulator() -> dict[str, Any]:
    return {
        "problem_evaluations": 0,
        "token_usage": {},
        "execution_time_ms": 0.0,
        "successful_problems": 0,
        "failed_calls": 0,
    }


def _accumulate_trace_phase(
    accumulator: dict[str, Any],
    traces: list[Any],
) -> None:
    accumulator["problem_evaluations"] += len(traces)
    token_usage = accumulator["token_usage"]
    for trace in traces:
        for key, value in trace.token_usage.items():
            token_usage[key] = int(token_usage.get(key, 0)) + int(value)
        accumulator["execution_time_ms"] += float(trace.execution_time_ms)
        accumulator["successful_problems"] += int(trace.final_candidate is not None)
        accumulator["failed_calls"] += int(trace.token_usage.get("calls_failed", 0))


def _finalize_trace_phase(
    accumulator: dict[str, Any],
    *,
    wall_time_ms: float,
) -> dict[str, Any]:
    token_usage = dict(accumulator["token_usage"])
    for key in ("prompt", "completion", "total", "api_attempts"):
        token_usage.setdefault(key, 0)
    return {
        **accumulator,
        "token_usage": token_usage,
        "token_total": int(token_usage.get("total", 0)),
        "wall_time_ms": wall_time_ms,
    }


def _baseline_phase_metrics(
    results: list[dict[str, Any]],
    *,
    wall_time_ms: float,
) -> dict[str, Any]:
    token_usage = _aggregate_baseline_token_usage(results)
    payload = {
        "problem_evaluations": len(results),
        "token_usage": token_usage,
        "token_total": int(token_usage.get("total", 0)),
        "execution_time_ms": sum(float(item.get("execution_time_ms", 0.0)) for item in results),
        "model_generation_time_ms": sum(
            float(item.get("model_generation_time_ms", 0.0)) for item in results
        ),
        "coordination_time_ms": sum(
            float(item.get("coordination_time_ms", 0.0)) for item in results
        ),
        "wall_time_ms": wall_time_ms,
        "successful_problems": sum(bool(item.get("final_correct", False)) for item in results),
    }
    node_count = sum(
        int(item.get("node_observation_count", 0)) for item in results
    )
    if node_count:
        well_colored_count = sum(
            int(item.get("well_colored_node_count", 0)) for item in results
        )
        payload["graph_coloring_quality"] = {
            "well_colored_node_fraction": well_colored_count / node_count,
            "well_colored_node_percentage": 100.0
            * well_colored_count
            / node_count,
            "well_colored_node_count": well_colored_count,
            "node_observation_count": node_count,
        }
    return payload


def _assert_trace_eligible_for_scoring(
    trace: Any,
    *,
    phase: str,
    completion_mode: CompletionMode,
    fail_on_worker_error: bool,
    require_provider_token_counts: bool,
) -> None:
    calls_failed = int(trace.token_usage.get("calls_failed", 0))
    budget_overruns = int(trace.token_usage.get("budget_overruns", 0))
    if fail_on_worker_error and (calls_failed or budget_overruns):
        raise RuntimeError(
            f"{phase} trace {trace.run_id!r} is ineligible for scoring: "
            f"calls_failed={calls_failed}, budget_overruns={budget_overruns}"
        )
    if (
        require_provider_token_counts
        and completion_mode != "fake"
        and trace.token_count_source != "provider"
    ):
        raise RuntimeError(
            f"{phase} trace {trace.run_id!r} is ineligible for scoring: "
            f"live token_count_source={trace.token_count_source!r}, expected 'provider'"
        )


def _assert_baselines_eligible_for_comparison(
    results: list[dict[str, Any]],
    *,
    completion_mode: CompletionMode,
    fail_on_worker_error: bool,
    require_provider_token_counts: bool,
) -> None:
    for index, result in enumerate(results):
        if fail_on_worker_error and (
            bool(result.get("over_budget", False))
            or not bool(result.get("comparable", False))
        ):
            raise RuntimeError(
                f"solo held-out result {index} is ineligible for comparison: "
                f"over_budget={bool(result.get('over_budget', False))}, "
                f"comparable={bool(result.get('comparable', False))}, "
                f"reason={result.get('reason', 'unspecified')!r}"
            )
        if (
            require_provider_token_counts
            and completion_mode != "fake"
            and result.get("token_count_source") != "provider"
        ):
            raise RuntimeError(
                f"solo held-out result {index} is ineligible for comparison: "
                f"live token_count_source={result.get('token_count_source')!r}, "
                "expected 'provider'"
            )


def _evaluation_summary_payload(summary: EvaluationSummary) -> dict[str, Any]:
    return asdict(summary)


def _quality_signal_payload(summary: EvaluationSummary) -> dict[str, Any]:
    return {
        "genome_id": summary.genome_id,
        "exact_success_rate": summary.exact_success_rate,
        "exact_problem_ids": list(summary.exact_problem_ids),
        "minimum_semantic_score": summary.minimum_semantic_score,
        "lower_tail_semantic_score": summary.lower_tail_semantic_score,
        "semantic_score": summary.semantic_score,
        "parse_failure_rate": summary.parse_failure_rate,
        "false_positive_rate": summary.false_positive_rate,
        "token_cost": summary.token_cost,
        "coordination_overhead": summary.coordination_overhead,
    }


def _quality_only_signal_payload(summary: EvaluationSummary) -> dict[str, Any]:
    return {
        "genome_id": summary.genome_id,
        "well_colored_node_fraction": summary.well_colored_node_fraction,
        "well_colored_node_percentage": 100.0
        * summary.well_colored_node_fraction,
        "well_colored_node_count": summary.well_colored_node_count,
        "node_observation_count": summary.node_observation_count,
        "minimum_well_colored_node_fraction": (
            summary.minimum_well_colored_node_fraction
        ),
    }


def _capability_gate_payload(state: CapabilityGateState) -> dict[str, Any]:
    return {
        "phase": state.phase,
        "candidate_genome_id": state.candidate_genome_id,
        "consecutive_confirmations": state.consecutive_confirmations,
        "transition_generation": state.transition_generation,
        "reference_generation": state.reference_generation,
        "capability_reference": (
            _quality_signal_payload(state.capability_reference)
            if state.capability_reference is not None
            else None
        ),
        "held_out_not_consulted": True,
    }


def _prompt_identity(manifest: WorkerManifest) -> str:
    content_hash = getattr(manifest, "prompt_content_hash", None)
    return f"{manifest.prompt_version}:{content_hash or 'unhashed'}"


def _effective_problem_budget(problem: Any, execution: dict[str, Any]) -> int:
    return min(int(problem.token_budget), int(execution["max_tokens"]))


def _effective_problem_rounds(problem: Any, execution: dict[str, Any]) -> int:
    return min(int(problem.max_steps), int(execution["max_rounds"]))


def _require_viable_population(population: list[Genome], *, phase: str) -> None:
    for genome in population:
        viability = validate_genome(genome)
        if not viability.is_viable:
            raise ValueError(
                f"{phase} genome {genome.genome_id!r} failed viability: {viability.reasons}"
            )


def _lower_tail_mean(values: list[float], *, fraction: float) -> float:
    if not values:
        return 0.0
    count = max(1, ceil(len(values) * fraction))
    return _mean(sorted(values)[:count])


def _best_well_colored_node_result(
    raw_nodes: Any,
    observations: list[dict[str, Any]],
) -> tuple[int, int, float]:
    """Return the best conflict-free-node result among attempted colorings."""

    nodes = (
        {str(node_id) for node_id in raw_nodes}
        if isinstance(raw_nodes, list)
        else set()
    )
    if not nodes:
        return 0, 0, 0.0
    best_count = 0
    best_fraction = 0.0
    for observation in observations:
        details = observation.get("feedback_details", {})
        conflicts = (
            details.get("conflicts")
            if isinstance(details, dict)
            else None
        )
        if not isinstance(conflicts, list):
            continue
        conflicted = {
            str(vertex)
            for edge in conflicts
            if isinstance(edge, (list, tuple)) and len(edge) == 2
            for vertex in edge
            if str(vertex) in nodes
        }
        candidate_count = max(0, len(nodes) - len(conflicted))
        candidate_fraction = candidate_count / len(nodes)
        if candidate_fraction > best_fraction:
            best_count = candidate_count
            best_fraction = candidate_fraction
    return best_count, len(nodes), best_fraction


def _standard_evaluation_summary(
    genome_id: str,
    traces: list[Any],
    trace_paths: list[str],
    *,
    lower_tail_fraction: float = 0.25,
) -> EvaluationSummary:
    metrics = [compute_trace_metrics(trace) for trace in traces]
    per_problem_semantic_scores: list[float] = []
    conflict_counts: list[float] = []
    conflicted_vertex_counts: list[float] = []
    well_colored_node_fractions: list[float] = []
    well_colored_node_count = 0
    node_observation_count = 0
    for trace in traces:
        observations = [
            event.payload["verification_result"]
            for event in trace.events
            if isinstance(event.payload.get("verification_result"), dict)
        ]
        best_observation = max(
            observations,
            key=lambda item: float(item.get("score", 0.0)),
            default=None,
        )
        per_problem_semantic_scores.append(
            float(best_observation.get("score", 0.0))
            if best_observation is not None
            else 0.0
        )
        if trace.problem.family == "graph_coloring":
            raw_nodes = trace.problem.raw_input.get("nodes", [])
            (
                best_well_colored_count,
                graph_node_count,
                best_well_colored_fraction,
            ) = _best_well_colored_node_result(raw_nodes, observations)
            well_colored_node_count += best_well_colored_count
            node_observation_count += graph_node_count
            well_colored_node_fractions.append(best_well_colored_fraction)
            details = (
                best_observation.get("feedback_details", {})
                if best_observation is not None
                else {}
            )
            conflicts = details.get("conflicts")
            if isinstance(conflicts, list):
                conflict_counts.append(float(len(conflicts)))
                conflicted_vertices = {
                    str(vertex)
                    for edge in conflicts
                    if isinstance(edge, (list, tuple)) and len(edge) == 2
                    for vertex in edge
                }
                conflicted_vertex_counts.append(float(len(conflicted_vertices)))
            else:
                raw_edges = trace.problem.raw_input.get("edges", [])
                raw_nodes = trace.problem.raw_input.get("nodes", [])
                conflict_counts.append(
                    float(len(raw_edges)) if isinstance(raw_edges, list) else 0.0
                )
                conflicted_vertex_counts.append(
                    float(len(raw_nodes)) if isinstance(raw_nodes, list) else 0.0
                )
    exact_problem_ids = tuple(
        sorted(
            trace.problem.problem_id
            for trace in traces
            if trace.final_candidate is not None
        )
    )
    return EvaluationSummary(
        genome_id=genome_id,
        semantic_score=_mean(per_problem_semantic_scores),
        verification_success_rate=_mean(
            [float(item.get("verification_success_rate", 0.0)) for item in metrics]
        ),
        parse_failure_rate=_mean(
            [float(item.get("parse_failure_rate", 0.0)) for item in metrics]
        ),
        false_positive_rate=_mean(
            [float(item.get("false_positive_rate", 0.0)) for item in metrics]
        ),
        token_cost=sum(int(trace.token_usage.get("total", 0)) for trace in traces),
        coordination_overhead=_mean(
            [float(item.get("coordination_overhead", 0.0)) for item in metrics]
        ),
        trace_paths=list(trace_paths),
        exact_success_rate=len(exact_problem_ids) / len(traces) if traces else 0.0,
        minimum_semantic_score=min(per_problem_semantic_scores, default=0.0),
        lower_tail_semantic_score=_lower_tail_mean(
            per_problem_semantic_scores,
            fraction=lower_tail_fraction,
        ),
        evaluated_problem_count=len(traces),
        exact_problem_ids=exact_problem_ids,
        mean_conflict_count=_mean(conflict_counts) if conflict_counts else None,
        worst_conflict_count=(
            int(max(conflict_counts)) if conflict_counts else None
        ),
        mean_conflicted_vertex_count=(
            _mean(conflicted_vertex_counts) if conflicted_vertex_counts else None
        ),
        worst_conflicted_vertex_count=(
            int(max(conflicted_vertex_counts)) if conflicted_vertex_counts else None
        ),
        well_colored_node_fraction=(
            well_colored_node_count / node_observation_count
            if node_observation_count
            else 0.0
        ),
        well_colored_node_count=well_colored_node_count,
        node_observation_count=node_observation_count,
        minimum_well_colored_node_fraction=min(
            well_colored_node_fractions,
            default=0.0,
        ),
    )


def _construct_population(
    population: list[Genome],
    summaries: list[EvaluationSummary],
    *,
    selection_mode: Literal["scalar", "rank_survivor"],
    seed: int,
    ranking_mode: Literal["scalar", "exact_lexicographic"] | None = None,
    pre_ranked_summaries: list[EvaluationSummary] | None = None,
    ranking_label: str | None = None,
    protected_genome_ids: set[str] | None = None,
) -> tuple[list[Genome], dict[str, Any]]:
    resolved_ranking_mode: Literal["scalar", "exact_lexicographic"] = (
        ranking_mode
        if ranking_mode is not None
        else (
            "exact_lexicographic"
            if selection_mode == "rank_survivor"
            else "scalar"
        )
    )
    if pre_ranked_summaries is None:
        blind_input = build_blind_input(
            summaries,
            seed=seed,
            ranking_mode=resolved_ranking_mode,
        )
    else:
        if {item.genome_id for item in pre_ranked_summaries} != {
            item.genome_id for item in summaries
        }:
            raise ValueError("pre-ranked summaries must exactly match evaluated summaries")
        blind_input = build_blind_input_from_ranked(
            pre_ranked_summaries,
            seed=seed,
            protected_genome_ids=protected_genome_ids,
        )
    children, constructor_record = construct_next_generation(
        population,
        constructor_input=blind_input,
    )
    constructor_record["mode"] = selection_mode
    constructor_record["ranking_mode"] = ranking_label or resolved_ranking_mode
    return children, constructor_record


def _baseline_model(
    baseline_config: dict[str, Any] | None,
    *,
    seed: int,
    default_token_budget: int,
) -> BaselineBudgetConfig:
    return BaselineBudgetConfig.model_validate(
        {
            "baseline_type": "solo_token_matched",
            "token_budget": default_token_budget,
            "comparable": True,
            "seed": seed,
            **(baseline_config or {}),
        }
    )


def _run_matched_baselines(
    *,
    problems: list[Any],
    evolved_traces: list[Any],
    manifest: WorkerManifest,
    completion_fn: Callable[[str], str] | None,
    client: CompletionClient | None,
    baseline_config: dict[str, Any] | None,
    default_token_budget: int,
    budget_prompt_estimator: Literal[
        "legacy_whitespace",
        "conservative_bytes_v1",
    ] = "legacy_whitespace",
    request_limiter: RequestConcurrencyLimiter | None = None,
    max_workers: int = 1,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    progress_interval_seconds: float = 1.0,
) -> list[dict[str, Any]]:
    config = _baseline_model(
        baseline_config,
        seed=manifest.seed,
        default_token_budget=default_token_budget,
    )
    if config.baseline_type != "solo_token_matched":
        raise ValueError(f"unsupported MVP baseline_type: {config.baseline_type!r}")
    problem_pairs = list(zip(problems, evolved_traces, strict=True))
    effective_workers = min(max_workers, manifest.concurrency_limit)
    if request_limiter is not None:
        effective_workers = min(effective_workers, request_limiter.limit)
    target_tokens_by_index = {
        index: (
            config.token_budget
            if config.matching_strategy == "equal_predeclared_ceiling"
            else min(
                int(evolved_trace.token_usage.get("total", 0)),
                config.token_budget,
            )
        )
        for index, (_problem, evolved_trace) in enumerate(problem_pairs)
    }
    baseline_token_budget_total = sum(target_tokens_by_index.values())
    baseline_progress_started_at = time.perf_counter()
    baseline_progress_lock = RLock()
    per_problem_progress: dict[int, dict[str, Any]] = {}
    completed_problem_indexes: set[int] = set()
    last_progress_emit_at = 0.0

    def emit_baseline_progress(
        event_type: str,
        *,
        problem_index: int,
        force: bool = False,
    ) -> None:
        nonlocal last_progress_emit_at
        if progress_callback is None:
            return
        event: dict[str, Any] | None = None
        with baseline_progress_lock:
            now = time.perf_counter()
            if not force and now - last_progress_emit_at < progress_interval_seconds:
                return
            last_progress_emit_at = now
            tokens_used = sum(
                int(item.get("tokens_used", 0))
                for item in per_problem_progress.values()
            )
            attempts_completed = sum(
                int(item.get("attempts_completed", 0))
                for item in per_problem_progress.values()
            )
            retries = sum(
                int(item.get("retry_count", 0))
                for item in per_problem_progress.values()
            )
            elapsed_ms = (now - baseline_progress_started_at) * 1000.0
            eta_ms = (
                elapsed_ms
                * (baseline_token_budget_total - tokens_used)
                / tokens_used
                if 0 < tokens_used < baseline_token_budget_total
                else None
            )
            event = {
                "event_type": event_type,
                "baseline_problem_index": problem_index,
                "baseline_problem_count": len(problem_pairs),
                "baseline_started_problem_count": len(per_problem_progress),
                "baseline_active_problem_count": len(
                    set(per_problem_progress) - completed_problem_indexes
                ),
                "baseline_completed_problem_count": len(completed_problem_indexes),
                "baseline_attempts_completed": attempts_completed,
                "baseline_tokens_used": tokens_used,
                "baseline_token_budget_total": baseline_token_budget_total,
                "baseline_retries": retries,
                "phase_completed_units": tokens_used,
                "phase_total_units": baseline_token_budget_total,
                "phase_unit": "tokens",
                "phase_elapsed_ms": elapsed_ms,
                "phase_eta_ms": eta_ms,
            }
        progress_callback(event)

    def record_attempt_progress(
        problem_index: int,
        payload: dict[str, object],
    ) -> None:
        with baseline_progress_lock:
            per_problem_progress[problem_index] = dict(payload)
        emit_baseline_progress(
            "baseline_progress",
            problem_index=problem_index,
        )

    def record_problem_completed(
        problem_index: int,
        payload: dict[str, Any],
    ) -> None:
        with baseline_progress_lock:
            per_problem_progress[problem_index] = {
                **per_problem_progress.get(problem_index, {}),
                "attempts_completed": int(payload.get("attempts", 0)),
                "tokens_used": int(payload.get("token_used", 0)),
                "token_budget": target_tokens_by_index[problem_index],
            }
            completed_problem_indexes.add(problem_index)
        emit_baseline_progress(
            "baseline_problem_completed",
            problem_index=problem_index,
            force=True,
        )

    def evaluate_problem(
        problem_index: int,
        pair: tuple[Any, Any],
    ) -> dict[str, Any]:
        problem, evolved_trace = pair
        evolved_tokens = int(evolved_trace.token_usage.get("total", 0))
        if config.matching_strategy == "equal_predeclared_ceiling":
            target_tokens = config.token_budget
            evolved_comparison_budget = int(
                evolved_trace.requested_token_budget or default_token_budget
            )
        else:
            target_tokens = min(evolved_tokens, config.token_budget)
            evolved_comparison_budget = evolved_tokens
        result = run_solo_baseline(
            problem=problem,
            manifest=manifest,
            token_budget=target_tokens,
            completion_fn=completion_fn,
            client=client,
            budget_prompt_estimator=budget_prompt_estimator,
            request_limiter=request_limiter,
            progress_callback=lambda payload: record_attempt_progress(
                problem_index,
                payload,
            ),
        )
        comparison = compare_baseline_conditions(
            manifest,
            manifest,
            evolved_token_budget=evolved_comparison_budget,
            baseline_token_budget=target_tokens,
            evolved_split_ids=[problem.problem_id],
            baseline_split_ids=[problem.problem_id],
            evolved_prompt_identity=_prompt_identity(manifest),
            baseline_prompt_identity=_prompt_identity(manifest),
        )
        reasons = list(comparison.reasons)
        if config.seed != manifest.seed:
            reasons.append(
                f"baseline seed mismatch: configured={config.seed}, worker={manifest.seed}"
            )
        if not config.comparable:
            reasons.append("baseline config explicitly marks this condition non-comparable")
        if result.over_budget:
            reasons.append("solo baseline exceeded its concrete target budget")
        comparable = comparison.comparable and config.seed == manifest.seed and config.comparable and not result.over_budget
        details = {
            "derived_comparable": comparable,
            "reasons": reasons,
            "manifest_mismatches": comparison.manifest_mismatches,
            "evolved_problem_id": evolved_trace.problem.problem_id,
            "baseline_problem_id": problem.problem_id,
            "evolved_actual_tokens": evolved_tokens,
            "evolved_comparison_budget": evolved_comparison_budget,
            "baseline_target_tokens": target_tokens,
            "configured_baseline_ceiling": config.token_budget,
            "matching_strategy": config.matching_strategy,
            "prompt_identity": _prompt_identity(manifest),
            "prompt_parity_scope": (
                "same frozen system template, task renderer, and first-call node metadata; "
                "solo correction rounds use the versioned baseline protocol"
            ),
            "baseline_protocol_version": result.baseline_protocol_version,
            "configured_baseline_seed": config.seed,
        }
        result = replace(
            result,
            comparable=comparable,
            reason="comparable" if comparable else "; ".join(reasons),
            comparison_details=details,
        )
        payload = asdict(result)
        if isinstance(problem, GraphColoringProblem):
            observations = [
                record["verification_result"]
                for record in result.attempt_records
                if isinstance(record.get("verification_result"), dict)
            ]
            (
                well_colored_count,
                node_count,
                well_colored_fraction,
            ) = _best_well_colored_node_result(
                list(problem.nodes),
                observations,
            )
            payload.update(
                {
                    "well_colored_node_fraction": well_colored_fraction,
                    "well_colored_node_percentage": 100.0
                    * well_colored_fraction,
                    "well_colored_node_count": well_colored_count,
                    "node_observation_count": node_count,
                }
            )
        record_problem_completed(problem_index, payload)
        return payload

    return _map_ordered(
        problem_pairs,
        max_workers=effective_workers,
        evaluate_item=evaluate_problem,
    )


def run_configured_smoke(
    path: str | Path,
    *,
    completion_fn: Callable[[str], str] | None = None,
    completion_mode: ConfiguredCompletionMode = "fake",
    client: CompletionClient | None = None,
    summary_path: str | Path | None = None,
    dashboard_path: str | Path | None = None,
) -> dict[str, Any]:
    config = load_experiment_config(path)
    resolved_completion_mode = _resolve_configured_completion_mode(config, completion_mode)
    if config.experiment_type == "type2_resolution_smoke":
        return run_type2_smoke(
            seed=config.seed,
            completion_fn=completion_fn,
            completion_mode=resolved_completion_mode,
            client=client,
            output_dir=config.output_dir,
            worker_config=config.worker,
            execution_config=config.execution.model_dump(mode="json"),
            summary_path=summary_path,
            dashboard_path=dashboard_path,
        )
    if config.experiment_type == "type2_resolution_experiment":
        return run_type2_experiment(
            seed=config.seed,
            completion_fn=completion_fn,
            completion_mode=resolved_completion_mode,
            client=client,
            output_dir=config.output_dir,
            worker_config=config.worker,
            ga_config=config.ga.model_dump(mode="json"),
            execution_config=config.execution.model_dump(mode="json"),
            benchmark_config=config.benchmark.model_dump(mode="json"),
            summary_path=summary_path,
            dashboard_path=dashboard_path,
        )
    if config.experiment_type == "graph_coloring_to_gpqa_transfer":
        return run_transfer_smoke(
            selection_mode=config.ga.selection_mode,
            seed=config.seed,
            completion_fn=completion_fn,
            completion_mode=resolved_completion_mode,
            client=client,
            output_dir=config.output_dir,
            worker_config=config.worker,
            ga_config=config.ga.model_dump(mode="json"),
            execution_config=config.execution.model_dump(mode="json"),
            benchmark_config=config.benchmark.model_dump(mode="json"),
            baseline_config=config.baseline.model_dump(mode="json") if config.baseline is not None else None,
            summary_path=summary_path,
            dashboard_path=dashboard_path,
        )
    family = "graph_coloring" if config.experiment_type == "graph_coloring_evolution" else "gpqa"
    return run_evolution_smoke(
        family=family,
        selection_mode=config.ga.selection_mode,
        seed=config.seed,
        completion_fn=completion_fn,
        completion_mode=resolved_completion_mode,
        client=client,
        output_dir=config.output_dir,
        worker_config=config.worker,
        ga_config=config.ga.model_dump(mode="json"),
        execution_config=config.execution.model_dump(mode="json"),
        benchmark_config=config.benchmark.model_dump(mode="json"),
        baseline_config=config.baseline.model_dump(mode="json") if config.baseline is not None else None,
        summary_path=summary_path,
        dashboard_path=dashboard_path,
    )


def run_evolution_smoke(
    *,
    family: Literal["graph_coloring", "gpqa"],
    selection_mode: Literal["scalar", "rank_survivor"] = "scalar",
    seed: int = 20260624,
    completion_fn: Callable[[str], str] | None = None,
    completion_mode: CompletionMode = "fake",
    client: CompletionClient | None = None,
    output_dir: str = "runs",
    model_tag: str | None = None,
    endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
    timeout: int = DEFAULT_OLLAMA_TIMEOUT,
    temperature: float = 0.0,
    top_p: float = 1.0,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    worker_config: WorkerBackendConfig | None = None,
    ga_config: dict[str, Any] | None = None,
    execution_config: dict[str, Any] | None = None,
    benchmark_config: dict[str, Any] | None = None,
    baseline_config: dict[str, Any] | None = None,
    fail_on_worker_error: bool = False,
    require_provider_token_counts: bool = False,
    evaluate_no_communication_control: bool = False,
    shared_request_limiter: RequestConcurrencyLimiter | None = None,
    summary_path: str | Path | None = None,
    dashboard_path: str | Path | None = None,
) -> dict[str, Any]:
    experiment_start = time.perf_counter()
    ga_model = GAConfig.model_validate(
        {
            "population_size": 5,
            "generations": 2,
            "max_generations": None,
            "early_stopping_enabled": False,
            "convergence_patience_generations": 3,
            "min_relative_fitness_improvement": 0.0,
            "min_genomic_diversity": None,
            "selection_mode": selection_mode,
            "min_nodes": 1,
            "max_nodes": 6,
            "fixed_node_count": False,
            "edge_probability": 0.35,
            "seed": seed,
            **(ga_config or {}),
        }
    )
    ga = ga_model.model_dump(mode="json")
    default_problem_count = 3 if family == "gpqa" else 5
    execution = _execution_protocol(
        seed=seed,
        defaults={
            "max_rounds": 3,
            "max_tokens": 4096,
            "transitive_visibility": False,
            "budget_prompt_estimator": "legacy_whitespace",
        },
        configured=execution_config,
    )
    benchmark = {
        "split_seed": seed,
        "evolution_count": default_problem_count,
        "held_out_count": default_problem_count,
        **(benchmark_config or {}),
    }
    manifest = _manifest_for(family, seed, worker_config, model_tag, endpoint, timeout, temperature, top_p, api_key_env, completion_mode)
    active_client = _prepare_client(completion_mode, manifest, client, completion_fn)
    fn = _completion_fn_for(completion_mode, completion_fn)
    out = Path(output_dir)
    summary_target = _summary_target(out, summary_path)
    total_problem_count = (
        int(ga_model.max_generations or 0)
        * int(ga["population_size"])
        * int(benchmark["evolution_count"])
        + int(benchmark["held_out_count"])
        + (
            int(benchmark["held_out_count"])
            if evaluate_no_communication_control
            else 0
        )
        + int(benchmark["held_out_count"])
    )
    reporter = RunStatusReporter(
        experiment_type=f"{family}_evolution",
        benchmark_family=family,
        split="evolution+held-out",
        seed=seed,
        worker_count=int(ga["max_nodes"]),
        provider_metadata=_provider_metadata_for_summary(manifest, completion_mode, token_budget=int(execution["max_tokens"])),
        output_dir=out,
        total_problem_count=total_problem_count,
        summary_path=summary_target,
        dashboard_path=dashboard_path,
        population_size=int(ga["population_size"]),
        generations=int(ga_model.max_generations or 0),
        selection_mode=ga_model.selection_mode,
    )
    reporter.start()
    completed_problem_count = 0
    status_lock = RLock()
    evolution_search_start = time.perf_counter()
    problems = _problem_partition(
        family,
        int(benchmark["split_seed"]),
        partition="evolution",
        evolution_count=int(benchmark["evolution_count"]),
        held_out_count=int(benchmark["held_out_count"]),
        graph_generator=benchmark.get("graph_generator"),
    )
    population = [
        random_genome(
            genome_id=f"genome_{idx:03d}",
            seed=ga_model.seed + idx,
            node_count_bounds=(int(ga["min_nodes"]), int(ga["max_nodes"])),
            fixed_node_count=bool(ga["fixed_node_count"]),
            edge_probability=float(ga["edge_probability"]),
            system_prompt_version=manifest.prompt_version,
        )
        for idx in range(int(ga["population_size"]))
    ]
    _require_viable_population(population, phase="initialization")
    configured_genome_limit = execution.get("genome_concurrency_limit")
    requested_genome_limit = (
        int(configured_genome_limit)
        if configured_genome_limit is not None
        else manifest.concurrency_limit
    )
    parallel_workers = _parallel_evaluation_limit(
        manifest,
        len(population),
        configured_limit=(
            int(configured_genome_limit)
            if configured_genome_limit is not None
            else None
        ),
    )
    same_round_worker_limit = int(execution["worker_concurrency_limit"])
    request_limiter = shared_request_limiter or RequestConcurrencyLimiter(
        manifest.concurrency_limit
    )
    if request_limiter.limit != manifest.concurrency_limit:
        raise ValueError(
            "shared request limiter must match worker.concurrency_limit"
        )
    genome_limit_source = (
        "execution.genome_concurrency_limit"
        if configured_genome_limit is not None
        else "legacy_worker.concurrency_limit"
    )
    generation_records: list[dict[str, Any]] = []
    stop = stopping_decision([], config=ga_model, selection_mode=ga_model.selection_mode)
    evolution_trace_paths: list[str] = []
    evolution_phase_accumulator = _empty_trace_phase_accumulator()
    frozen_champion: Genome | None = None
    champion_provenance: dict[str, Any] = {
        "evaluated": False,
        "source_generation": None,
        "rank": None,
        "scalar_fitness": None,
        "evaluation_trace_paths": [],
    }
    quality_objective = ga_model.quality_efficiency_objective
    quality_only_objective = ga_model.quality_only_objective
    objective_enabled = (
        quality_objective is not None or quality_only_objective is not None
    )
    capability_gate_state = CapabilityGateState()
    historical_quality_summary: EvaluationSummary | None = None
    historical_quality_genome: Genome | None = None
    historical_quality_generation: int | None = None
    historical_node_quality_summary: EvaluationSummary | None = None
    historical_node_quality_genome: Genome | None = None
    historical_node_quality_generation: int | None = None
    deployment_summary: EvaluationSummary | None = None
    deployment_genome: Genome | None = None
    deployment_generation: int | None = None
    capability_reference_genome: Genome | None = None
    efficiency_generations_executed = 0
    for generation in range(int(ga_model.max_generations or 0)):
        generation_start = time.perf_counter()
        diversity = population_genomic_diversity(population)
        evaluated_population = [genome.model_dump(mode="json") for genome in population]
        evaluated_genomes_by_id = {genome.genome_id: genome for genome in population}

        def evaluate_genome(
            _genome_index: int,
            genome: Genome,
        ) -> tuple[EvaluationSummary, list[Any]]:
            nonlocal completed_problem_count
            traces = []
            for idx, problem in enumerate(problems):
                trace = run_synchronous_problem(
                    genome=genome,
                    problem=problem,
                    manifest=manifest,
                    completion_fn=fn,
                    client=active_client,
                    completion_mode=completion_mode,
                    run_id=f"{family}_{ga_model.selection_mode}_g{generation}_{genome.genome_id}_{idx}",
                    max_rounds=_effective_problem_rounds(problem, execution),
                    max_tokens=_effective_problem_budget(problem, execution),
                    transitive_visibility=bool(execution["transitive_visibility"]),
                    budget_prompt_estimator=str(execution["budget_prompt_estimator"]),
                    worker_concurrency_limit=same_round_worker_limit,
                    request_limiter=request_limiter,
                )
                _assert_trace_eligible_for_scoring(
                    trace,
                    phase="evolution",
                    completion_mode=completion_mode,
                    fail_on_worker_error=fail_on_worker_error,
                    require_provider_token_counts=require_provider_token_counts,
                )
                traces.append(trace)
                with status_lock:
                    completed_problem_count += 1
                    reporter.progress(
                        "problem_completed",
                        current_phase="evolution",
                        completed_problem_count=completed_problem_count,
                        generation=generation,
                        genome_id=genome.genome_id,
                        problem_id=problem.problem_id,
                        run_id=trace.run_id,
                        token_usage=trace.token_usage,
                    )
            paths = _write_traces(traces, out / "evolution")
            with status_lock:
                _accumulate_trace_phase(evolution_phase_accumulator, traces)
            return _standard_evaluation_summary(
                genome.genome_id,
                traces,
                paths,
                lower_tail_fraction=(
                    ga_model.quality_efficiency_objective.lower_tail_fraction
                    if ga_model.quality_efficiency_objective is not None
                    else 0.25
                ),
            ), traces

        evaluated_results = _map_population(
            population,
            max_workers=parallel_workers,
            evaluate_genome=evaluate_genome,
        )
        summaries = [summary for summary, _traces in evaluated_results]
        del evaluated_results
        if not summaries:
            raise RuntimeError(f"generation {generation} produced no evaluation summaries")

        objective_record: dict[str, Any] = {}
        protected_genome_ids: set[str] = set()
        if not objective_enabled:
            ranking_mode: str = (
                "exact_lexicographic"
                if ga_model.selection_mode == "rank_survivor"
                else "scalar"
            )
            ranked = rank_evaluation_summaries(
                summaries,
                ranking_mode=cast(
                    Literal["scalar", "exact_lexicographic"],
                    ranking_mode,
                ),
            )
            next_capability_gate_state = capability_gate_state
        elif quality_only_objective is not None:
            ranked = rank_well_colored_nodes_only(
                summaries,
                objective=quality_only_objective,
            )
            selected_quality = select_historical_well_colored_nodes_champion(
                historical_node_quality_summary,
                summaries,
                objective=quality_only_objective,
            )
            if selected_quality is not historical_node_quality_summary:
                current_quality = next(
                    (item for item in summaries if item is selected_quality),
                    None,
                )
                if current_quality is not None:
                    historical_node_quality_summary = current_quality
                    historical_node_quality_genome = evaluated_genomes_by_id[
                        current_quality.genome_id
                    ].model_copy(deep=True)
                    historical_node_quality_generation = generation
            if (
                historical_node_quality_summary is None
                or historical_node_quality_genome is None
            ):
                raise RuntimeError(
                    "quality-only evolution produced no historical champion"
                )
            if (
                historical_node_quality_summary.genome_id
                in evaluated_genomes_by_id
            ):
                protected_genome_ids.add(
                    historical_node_quality_summary.genome_id
                )
            frozen_champion = historical_node_quality_genome.model_copy(
                deep=True
            )
            current_archive_rank = next(
                (
                    index
                    for index, item in enumerate(ranked)
                    if item is historical_node_quality_summary
                ),
                None,
            )
            champion_provenance = {
                "evaluated": True,
                "source_generation": historical_node_quality_generation,
                "rank": current_archive_rank,
                "scalar_fitness": None,
                "diagnostic_scalar_fitness": scalar_fitness(
                    historical_node_quality_summary
                ),
                "evaluation_summary": _evaluation_summary_payload(
                    historical_node_quality_summary
                ),
                "evaluation_trace_paths": list(
                    historical_node_quality_summary.trace_paths
                ),
                "objective_policy_version": quality_only_objective.version,
                "objective_phase": "quality_only",
            }
            ranking_mode = quality_only_objective.version
            next_capability_gate_state = capability_gate_state
            objective_record = {
                "objective_policy_version": quality_only_objective.version,
                "ranking_phase": "quality_only",
                "next_phase": "quality_only",
                "phase_transitioned": False,
                "quality_signal_by_genome": {
                    item.genome_id: _quality_only_signal_payload(item)
                    for item in summaries
                },
                "best_quality_so_far": _quality_only_signal_payload(
                    historical_node_quality_summary
                ),
                "protected_genome_ids": sorted(protected_genome_ids),
                "selector_inputs": ["well_colored_node_fraction"],
                "held_out_not_consulted": True,
            }
        else:
            assert quality_objective is not None
            phase_for_ranking = capability_gate_state.phase
            quality_ranked = rank_quality_then_efficiency(
                summaries,
                objective=quality_objective,
                phase="capability",
            )
            selected_quality = select_historical_quality_champion(
                historical_quality_summary,
                summaries,
                objective=quality_objective,
            )
            if selected_quality is not historical_quality_summary:
                current_quality = next(
                    (item for item in summaries if item is selected_quality),
                    None,
                )
                if current_quality is not None:
                    historical_quality_summary = current_quality
                    historical_quality_genome = evaluated_genomes_by_id[
                        current_quality.genome_id
                    ].model_copy(deep=True)
                    historical_quality_generation = generation

            if phase_for_ranking == "efficiency":
                reference = capability_gate_state.capability_reference
                if reference is None:
                    raise RuntimeError(
                        "efficiency phase started without a capability reference"
                    )
                ranked = rank_quality_then_efficiency(
                    summaries,
                    objective=quality_objective,
                    phase="efficiency",
                    capability_reference=reference,
                )
                efficiency_generations_executed += 1
            else:
                ranked = quality_ranked

            previous_reference = capability_gate_state.capability_reference
            next_capability_gate_state = advance_capability_gate(
                capability_gate_state,
                quality_ranked[0],
                objective=quality_objective,
                generation=generation,
            )
            reference_updated = (
                next_capability_gate_state.capability_reference is not None
                and next_capability_gate_state.capability_reference
                is not previous_reference
            )
            phase_transitioned = (
                next_capability_gate_state.phase != capability_gate_state.phase
            )

            if reference_updated:
                reference = next_capability_gate_state.capability_reference
                assert reference is not None
                current_reference = next(
                    (item for item in summaries if item is reference),
                    None,
                )
                if current_reference is None:
                    raise RuntimeError(
                        "a capability reference must come from the evaluated population"
                    )
                capability_reference_genome = evaluated_genomes_by_id[
                    reference.genome_id
                ].model_copy(deep=True)
                deployment_summary = reference
                deployment_genome = capability_reference_genome.model_copy(deep=True)
                deployment_generation = generation
            elif phase_for_ranking == "efficiency":
                reference = capability_gate_state.capability_reference
                if reference is None or capability_reference_genome is None:
                    raise RuntimeError("efficiency archive is missing its reference")
                if deployment_summary is None or deployment_genome is None:
                    deployment_summary = reference
                    deployment_genome = capability_reference_genome.model_copy(deep=True)
                    deployment_generation = capability_gate_state.reference_generation
                selected_deployment = select_efficiency_champion(
                    deployment_summary,
                    summaries,
                    objective=quality_objective,
                    capability_reference=reference,
                )
                if selected_deployment is not deployment_summary:
                    current_deployment = next(
                        (item for item in summaries if item is selected_deployment),
                        None,
                    )
                    if current_deployment is not None:
                        deployment_summary = current_deployment
                        deployment_genome = evaluated_genomes_by_id[
                            current_deployment.genome_id
                        ].model_copy(deep=True)
                        deployment_generation = generation
            else:
                deployment_summary = historical_quality_summary
                deployment_genome = (
                    historical_quality_genome.model_copy(deep=True)
                    if historical_quality_genome is not None
                    else None
                )
                deployment_generation = historical_quality_generation

            if deployment_summary is None or deployment_genome is None:
                raise RuntimeError("quality-first evolution produced no deployment champion")
            survivor_capacity = max(1, len(summaries) // 2)
            for protected_id in (
                (
                    historical_quality_summary.genome_id
                    if historical_quality_summary is not None
                    else None
                ),
                (
                    next_capability_gate_state.capability_reference.genome_id
                    if next_capability_gate_state.capability_reference is not None
                    else None
                ),
                deployment_summary.genome_id,
            ):
                if (
                    protected_id is not None
                    and protected_id in evaluated_genomes_by_id
                    and len(protected_genome_ids) < survivor_capacity
                ):
                    protected_genome_ids.add(protected_id)
            frozen_champion = deployment_genome.model_copy(deep=True)
            current_deployment_rank = next(
                (
                    index
                    for index, item in enumerate(ranked)
                    if item is deployment_summary
                ),
                None,
            )
            champion_provenance = {
                "evaluated": True,
                "source_generation": deployment_generation,
                "rank": current_deployment_rank,
                "scalar_fitness": None,
                "diagnostic_scalar_fitness": scalar_fitness(deployment_summary),
                "evaluation_summary": _evaluation_summary_payload(
                    deployment_summary
                ),
                "evaluation_trace_paths": list(deployment_summary.trace_paths),
                "objective_policy_version": quality_objective.version,
                "objective_phase": next_capability_gate_state.phase,
            }
            ranking_mode = f"{quality_objective.version}:{phase_for_ranking}"
            retention_decisions = (
                {
                    item.genome_id: retains_capability(
                        item,
                        capability_gate_state.capability_reference,
                        objective=quality_objective,
                    )
                    for item in summaries
                }
                if phase_for_ranking == "efficiency"
                and capability_gate_state.capability_reference is not None
                else {}
            )
            objective_record = {
                "objective_policy_version": quality_objective.version,
                "ranking_phase": phase_for_ranking,
                "next_phase": next_capability_gate_state.phase,
                "phase_transitioned": phase_transitioned,
                "capability_gate_candidate_id": quality_ranked[0].genome_id,
                "capability_confirmation_streak": (
                    next_capability_gate_state.consecutive_confirmations
                ),
                "capability_gate": _capability_gate_payload(
                    next_capability_gate_state
                ),
                "retention_decisions_by_genome": retention_decisions,
                "quality_signal_by_genome": {
                    item.genome_id: _quality_signal_payload(item)
                    for item in summaries
                },
                "best_quality_so_far": (
                    _quality_signal_payload(historical_quality_summary)
                    if historical_quality_summary is not None
                    else None
                ),
                "deployment_champion_so_far": _quality_signal_payload(
                    deployment_summary
                ),
                "protected_genome_ids": sorted(protected_genome_ids),
                "held_out_not_consulted": True,
            }

        rank_signal = [item.genome_id for item in ranked]
        champion_summary = ranked[0]
        if not objective_enabled:
            frozen_champion = evaluated_genomes_by_id[
                champion_summary.genome_id
            ].model_copy(deep=True)
            champion_provenance = {
                "evaluated": True,
                "source_generation": generation,
                "rank": 0,
                "scalar_fitness": scalar_fitness(champion_summary),
                "evaluation_summary": _evaluation_summary_payload(champion_summary),
                "evaluation_trace_paths": list(champion_summary.trace_paths),
            }
        next_population, constructor_record = _construct_population(
            population,
            summaries,
            selection_mode=ga_model.selection_mode,
            seed=ga_model.seed + generation,
            pre_ranked_summaries=(ranked if objective_enabled else None),
            ranking_label=(ranking_mode if objective_enabled else None),
            protected_genome_ids=(
                protected_genome_ids if objective_enabled else None
            ),
        )
        survivor_labels = dict(
            constructor_record["blind_input"]["survivor_labels"]
        )
        _require_viable_population(next_population, phase=f"generation {generation} construction")
        population = next_population
        generation_trace_paths = [path for item in summaries for path in item.trace_paths]
        evolution_trace_paths.extend(generation_trace_paths)
        generation_records.append(
            {
                "generation": generation,
                "evaluated_population": evaluated_population,
                "evaluation_summaries": [_evaluation_summary_payload(item) for item in summaries],
                "evolution_trace_paths": generation_trace_paths,
                "population_diversity": diversity,
                "parallel_evaluation_limit": parallel_workers,
                "concurrency": _concurrency_payload(
                    manifest=manifest,
                    configured_genome_limit=requested_genome_limit,
                    effective_genome_limit=parallel_workers,
                    worker_limit=same_round_worker_limit,
                    worker_capacity=int(ga["max_nodes"]),
                    request_limiter=request_limiter,
                    genome_limit_source=genome_limit_source,
                ),
                "best_evolution_fitness": (
                    scalar_fitness(ranked[0])
                    if not objective_enabled
                    else (
                        ranked[0].well_colored_node_fraction
                        if quality_only_objective is not None
                        else None
                    )
                ),
                "diagnostic_scalar_fitness": scalar_fitness(ranked[0]),
                "rank_signal": rank_signal,
                "survivor_labels": survivor_labels,
                "selector_scores": (
                    {
                        item.genome_id: scalar_fitness(item)
                        for item in summaries
                    }
                    if not objective_enabled
                    else (
                        {
                            item.genome_id: item.well_colored_node_fraction
                            for item in summaries
                        }
                        if quality_only_objective is not None
                        else {}
                    )
                ),
                "diagnostic_scalar_scores": {
                    item.genome_id: scalar_fitness(item)
                    for item in summaries
                },
                "ranking_mode": ranking_mode,
                "constructor": constructor_record,
                "generation_champion_candidate": {
                    "genome_id": champion_summary.genome_id,
                    "rank": 0,
                    "evaluation_summary": _evaluation_summary_payload(
                        champion_summary
                    ),
                },
                "champion_candidate": {
                    "genome_id": frozen_champion.genome_id,
                    **champion_provenance,
                },
                **objective_record,
                "generation_wall_time_ms": (
                    time.perf_counter() - generation_start
                )
                * 1000.0,
            }
        )
        capability_gate_state = next_capability_gate_state
        stop = stopping_decision(generation_records, config=ga_model, selection_mode=ga_model.selection_mode)
        generation_records[-1]["stopping_decision"] = stop.model_dump(mode="json")
        reporter.progress(
            "generation_completed",
            current_phase="evolution",
            completed_problem_count=completed_problem_count,
            generation=generation,
            stopping_decision=stop.model_dump(mode="json"),
        )
        if stop.stopping_reason != "not_stopped":
            break
    evolution_search_wall_time_ms = (
        time.perf_counter() - evolution_search_start
    ) * 1000.0
    if frozen_champion is None:
        # Zero-generation smoke configs remain supported, but are explicitly
        # labeled as unevaluated and must not be mistaken for a selected champion.
        champion = population[0].model_copy(deep=True)
        champion_provenance = {
            "evaluated": False,
            "source_generation": None,
            "rank": None,
            "scalar_fitness": None,
            "evaluation_summary": None,
            "evaluation_trace_paths": [],
            "selection_reason": "zero_generation_initial_population_fallback",
        }
    else:
        champion = frozen_champion
        champion_provenance["selection_reason"] = (
            "best_historical_well_colored_node_fraction_archive"
            if quality_only_objective is not None
            else (
                "quality_constrained_efficiency_archive"
                if quality_objective is not None
                and capability_gate_state.phase == "efficiency"
                else (
                    "best_historical_quality_archive"
                    if quality_objective is not None
                    else "ranked_0_final_evaluated_population"
                )
            )
        )
    champion_provenance["frozen_before_held_out_materialization"] = True
    held_out_materialization_start = time.perf_counter()
    held_out = _problem_partition(
        family,
        int(benchmark["split_seed"]),
        partition="held_out",
        evolution_count=int(benchmark["evolution_count"]),
        held_out_count=int(benchmark["held_out_count"]),
        graph_generator=benchmark.get("graph_generator"),
    )
    held_out_materialization_time_ms = (
        time.perf_counter() - held_out_materialization_start
    ) * 1000.0
    held_traces = []
    evolved_held_out_start = time.perf_counter()
    for idx, problem in enumerate(held_out):
        trace = run_synchronous_problem(
            genome=champion,
            problem=problem,
            manifest=manifest,
            completion_fn=fn,
            client=active_client,
            completion_mode=completion_mode,
            run_id=f"{family}_{ga_model.selection_mode}_held_{idx}",
            max_rounds=_effective_problem_rounds(problem, execution),
            max_tokens=_effective_problem_budget(problem, execution),
            transitive_visibility=bool(execution["transitive_visibility"]),
            budget_prompt_estimator=str(
                execution.get("budget_prompt_estimator", "legacy_whitespace")
            ),
            worker_concurrency_limit=same_round_worker_limit,
            request_limiter=request_limiter,
        )
        _assert_trace_eligible_for_scoring(
            trace,
            phase="held_out",
            completion_mode=completion_mode,
            fail_on_worker_error=fail_on_worker_error,
            require_provider_token_counts=require_provider_token_counts,
        )
        held_traces.append(trace)
        completed_problem_count += 1
        reporter.progress(
            "problem_completed",
            current_phase="held_out",
            completed_problem_count=completed_problem_count,
            last_completed_trace_path=out / f"{trace.run_id}.json",
            problem_id=problem.problem_id,
            run_id=trace.run_id,
            token_usage=trace.token_usage,
        )
    evolved_held_out_wall_time_ms = (
        time.perf_counter() - evolved_held_out_start
    ) * 1000.0
    trace_paths = _write_traces(held_traces, out)
    no_communication_control: Genome | None = None
    no_communication_traces: list[Any] = []
    no_communication_trace_paths: list[str] = []
    no_communication_wall_time_ms = 0.0
    topology_ablation_comparison: dict[str, Any] | None = None
    if evaluate_no_communication_control:
        no_communication_control = make_topology_child(
            champion,
            genome_id=f"{champion.genome_id}_fixed_n_no_communication",
            node_ids=list(champion.node_ids),
            edges=[],
            seed=champion.seed,
            generation=champion.generation,
            parent_genome_ids=[champion.genome_id],
            mutation_metadata={
                "operator": "held_out_fixed_n_no_communication_ablation",
                "seed": champion.seed,
                "parent_genome_ids": [champion.genome_id],
                "changed_nodes": [],
                "changed_edges": [
                    ["remove", source, target]
                    for source, target in champion.visibility_graph.edges()
                ],
                "repair_actions": [],
                "rejection_reasons": [],
            },
        )
        _require_viable_population(
            [no_communication_control],
            phase="fixed-N no-communication held-out control",
        )
        no_communication_start = time.perf_counter()
        for idx, problem in enumerate(held_out):
            trace = run_synchronous_problem(
                genome=no_communication_control,
                problem=problem,
                manifest=manifest,
                completion_fn=fn,
                client=active_client,
                completion_mode=completion_mode,
                run_id=(
                    f"{family}_{ga_model.selection_mode}_"
                    f"fixed_n_no_communication_held_{idx}"
                ),
                max_rounds=_effective_problem_rounds(problem, execution),
                max_tokens=_effective_problem_budget(problem, execution),
                transitive_visibility=bool(execution["transitive_visibility"]),
                budget_prompt_estimator=str(execution["budget_prompt_estimator"]),
                worker_concurrency_limit=same_round_worker_limit,
                request_limiter=request_limiter,
            )
            _assert_trace_eligible_for_scoring(
                trace,
                phase="fixed_n_no_communication_held_out",
                completion_mode=completion_mode,
                fail_on_worker_error=fail_on_worker_error,
                require_provider_token_counts=require_provider_token_counts,
            )
            no_communication_traces.append(trace)
            completed_problem_count += 1
            reporter.progress(
                "problem_completed",
                current_phase="fixed_n_no_communication_held_out",
                completed_problem_count=completed_problem_count,
                last_completed_trace_path=(
                    out / "no_communication" / f"{trace.run_id}.json"
                ),
                problem_id=problem.problem_id,
                run_id=trace.run_id,
                token_usage=trace.token_usage,
            )
        no_communication_wall_time_ms = (
            time.perf_counter() - no_communication_start
        ) * 1000.0
        no_communication_trace_paths = _write_traces(
            no_communication_traces,
            out / "no_communication",
        )
        topology_ablation_comparison = build_trace_condition_comparison(
            held_traces,
            no_communication_traces,
            left_condition="evolved_topology",
            right_condition="fixed_n_no_communication",
            replicate_id=f"{family}_{seed}",
        )
    solo_held_out_start = time.perf_counter()
    solo_problem_parallel_limit = max(
        1,
        min(len(held_out), manifest.concurrency_limit),
    )
    baseline_completed_count_base = completed_problem_count
    reporter.progress(
        "baseline_started",
        current_phase="solo_held_out",
        completed_problem_count=completed_problem_count,
        baseline_problem_count=len(held_out),
        baseline_completed_problem_count=0,
        baseline_active_problem_count=0,
    )

    def report_baseline_progress(event: dict[str, Any]) -> None:
        event_type = str(event["event_type"])
        fields = {
            key: value
            for key, value in event.items()
            if key != "event_type"
        }
        reporter.progress(
            event_type,
            current_phase="solo_held_out",
            completed_problem_count=(
                baseline_completed_count_base
                + int(event.get("baseline_completed_problem_count", 0))
            ),
            **fields,
        )

    baseline = _run_matched_baselines(
        problems=list(held_out),
        evolved_traces=held_traces,
        manifest=manifest,
        completion_fn=fn,
        client=active_client,
        baseline_config=baseline_config,
        default_token_budget=int(execution["max_tokens"]),
        budget_prompt_estimator=str(
            execution.get("budget_prompt_estimator", "legacy_whitespace")
        ),
        request_limiter=request_limiter,
        max_workers=solo_problem_parallel_limit,
        progress_callback=report_baseline_progress,
    )
    _assert_baselines_eligible_for_comparison(
        baseline,
        completion_mode=completion_mode,
        fail_on_worker_error=fail_on_worker_error,
        require_provider_token_counts=require_provider_token_counts,
    )
    solo_held_out_wall_time_ms = (
        time.perf_counter() - solo_held_out_start
    ) * 1000.0
    completed_problem_count = baseline_completed_count_base + len(baseline)
    reporter.progress(
        "baseline_completed",
        current_phase="solo_held_out",
        completed_problem_count=completed_problem_count,
        baseline_problem_count=len(baseline),
        baseline_completed_problem_count=len(baseline),
        baseline_active_problem_count=0,
    )
    phase_metrics = {
        "evolution_search": _finalize_trace_phase(
            evolution_phase_accumulator,
            wall_time_ms=evolution_search_wall_time_ms,
        ),
        "evolved_held_out": _trace_phase_metrics(
            held_traces,
            wall_time_ms=evolved_held_out_wall_time_ms,
        ),
        "solo_held_out": {
            **_baseline_phase_metrics(
                baseline,
                wall_time_ms=solo_held_out_wall_time_ms,
            ),
            "parallel_problem_limit": solo_problem_parallel_limit,
            "parallelism_policy": "ordered_problem_thread_pool_v1",
        },
    }
    ablation_summary: dict[str, Any] = {}
    if no_communication_control is not None:
        phase_metrics["fixed_n_no_communication_held_out"] = _trace_phase_metrics(
            no_communication_traces,
            wall_time_ms=no_communication_wall_time_ms,
        )
        ablation_summary = {
            "no_communication_control_enabled": True,
            "no_communication_control_genome": no_communication_control.model_dump(
                mode="json"
            ),
            "no_communication_trace_paths": no_communication_trace_paths,
            "topology_ablation_comparison": topology_ablation_comparison,
        }
    condition_comparison = build_condition_comparison(
        held_traces,
        baseline,
        replicate_id=f"{family}_{seed}",
    )
    total_execution_time_ms = (time.perf_counter() - experiment_start) * 1000.0
    summary = _summary(
        experiment_type=f"{family}_evolution",
        selection_mode=ga_model.selection_mode,
        seed=seed,
        completion_mode=completion_mode,
        manifest=manifest,
        client=active_client,
        champion=champion,
        traces=held_traces,
        trace_paths=trace_paths,
        baseline=baseline,
        generation_records=generation_records,
        extra={
            "convergence_settings": ga_model.model_dump(mode="json"),
            "evolution_objective": (
                {
                    "policy": quality_objective.model_dump(mode="json"),
                    "final_gate_state": _capability_gate_payload(
                        capability_gate_state
                    ),
                    "efficiency_generations_executed": (
                        efficiency_generations_executed
                    ),
                    "historical_quality_champion": (
                        _quality_signal_payload(historical_quality_summary)
                        if historical_quality_summary is not None
                        else None
                    ),
                    "capability_reference_genome": (
                        capability_reference_genome.model_dump(mode="json")
                        if capability_reference_genome is not None
                        else None
                    ),
                    "deployment_champion": (
                        _quality_signal_payload(deployment_summary)
                        if deployment_summary is not None
                        else None
                    ),
                    "deployment_retains_capability": (
                        retains_capability(
                            deployment_summary,
                            capability_gate_state.capability_reference,
                            objective=quality_objective,
                        )
                        if deployment_summary is not None
                        and capability_gate_state.capability_reference is not None
                        else None
                    ),
                    "held_out_not_consulted": True,
                }
                if quality_objective is not None
                else (
                    {
                        "policy": quality_only_objective.model_dump(
                            mode="json"
                        ),
                        "selector_inputs": [
                            "well_colored_node_fraction"
                        ],
                        "historical_quality_champion": (
                            _quality_only_signal_payload(
                                historical_node_quality_summary
                            )
                            if historical_node_quality_summary is not None
                            else None
                        ),
                        "held_out_not_consulted": True,
                    }
                    if quality_only_objective is not None
                    else {
                        "policy": "legacy",
                        "held_out_not_consulted": True,
                    }
                )
            ),
            "stopping_decision": stop.model_dump(mode="json"),
            "parallel_evaluation_limit": parallel_workers,
            "concurrency": {
                **_concurrency_payload(
                    manifest=manifest,
                    configured_genome_limit=requested_genome_limit,
                    effective_genome_limit=parallel_workers,
                    worker_limit=same_round_worker_limit,
                    worker_capacity=int(ga["max_nodes"]),
                    request_limiter=request_limiter,
                    genome_limit_source=genome_limit_source,
                ),
                "solo_held_out_problem_concurrency_limit": (
                    solo_problem_parallel_limit
                ),
                "solo_held_out_result_order": "held_out_problem_order",
            },
            "execution": execution,
            "benchmark": benchmark,
            "champion_provenance": champion_provenance,
            "held_out_phase": {
                "materialized_after_champion_freeze": True,
                "champion_genome_id": champion.genome_id,
                "materialization_time_ms": held_out_materialization_time_ms,
                "problem_count": len(held_out),
                "problem_ids": [problem.problem_id for problem in held_out],
            },
            "phase_metrics": phase_metrics,
            "condition_comparison": condition_comparison,
            **ablation_summary,
            "scoring_eligibility_policy": {
                "fail_on_worker_error": fail_on_worker_error,
                "require_provider_token_counts": require_provider_token_counts,
            },
            "evolution_problem_ids": [problem.problem_id for problem in problems],
            "held_out_problem_ids": [problem.problem_id for problem in held_out],
            "evolution_trace_paths": evolution_trace_paths,
            "total_execution_time_ms": total_execution_time_ms,
            "total_execution_time_scope": "run_evolution_smoke_start_to_before_summary_write",
        },
    )
    reporter.finish(summary_path=summary_target, dashboard_path=dashboard_path, trace_paths=trace_paths)
    summary["run_status"] = _run_status_payload(reporter)
    summary["run_info"] = _run_info_payload(reporter)
    _write_summary(summary, out, summary_path)
    return summary


def run_transfer_smoke(
    *,
    selection_mode: Literal["scalar", "rank_survivor"] = "scalar",
    seed: int = 20260624,
    completion_fn: Callable[[str], str] | None = None,
    completion_mode: CompletionMode = "fake",
    client: CompletionClient | None = None,
    output_dir: str = "runs",
    model_tag: str | None = None,
    endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
    timeout: int = DEFAULT_OLLAMA_TIMEOUT,
    temperature: float = 0.0,
    top_p: float = 1.0,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    worker_config: WorkerBackendConfig | None = None,
    ga_config: dict[str, Any] | None = None,
    execution_config: dict[str, Any] | None = None,
    benchmark_config: dict[str, Any] | None = None,
    baseline_config: dict[str, Any] | None = None,
    summary_path: str | Path | None = None,
    dashboard_path: str | Path | None = None,
) -> dict[str, Any]:
    request_limiter = RequestConcurrencyLimiter(
        worker_config.concurrency_limit if worker_config is not None else 1
    )
    source = run_evolution_smoke(
        family="graph_coloring",
        selection_mode=selection_mode,
        seed=seed,
        completion_fn=completion_fn,
        completion_mode=completion_mode,
        client=client,
        output_dir=output_dir,
        model_tag=model_tag,
        endpoint=endpoint,
        timeout=timeout,
        temperature=temperature,
        top_p=top_p,
        api_key_env=api_key_env,
        worker_config=worker_config,
        ga_config=ga_config,
        execution_config=execution_config,
        benchmark_config=benchmark_config,
        baseline_config=baseline_config,
        shared_request_limiter=request_limiter,
        summary_path=Path(output_dir) / "source_summary.json",
    )
    champion = Genome.model_validate(source["champion_genome"])
    execution = _execution_protocol(
        seed=seed,
        defaults={
            "max_rounds": 3,
            "max_tokens": 4096,
            "transitive_visibility": False,
        },
        configured=execution_config,
    )
    benchmark = {
        "split_seed": seed,
        "evolution_count": 3,
        "held_out_count": 3,
        **(benchmark_config or {}),
    }
    manifest = _manifest_for("gpqa", seed, worker_config, model_tag, endpoint, timeout, temperature, top_p, api_key_env, completion_mode)
    active_client = _prepare_client(completion_mode, manifest, client, completion_fn)
    fn = _completion_fn_for(completion_mode, completion_fn)
    same_round_worker_limit = int(execution["worker_concurrency_limit"])
    if request_limiter.limit != manifest.concurrency_limit:
        raise ValueError(
            "transfer request limiter must match worker.concurrency_limit"
        )
    target_evolution_count = min(3, int(benchmark["evolution_count"]))
    target_held_out_count = min(3, int(benchmark["held_out_count"]))
    _, gpqa_held = _problems(
        "gpqa",
        int(benchmark["split_seed"]),
        evolution_count=target_evolution_count,
        held_out_count=target_held_out_count,
    )
    out = Path(output_dir)
    summary_target = _summary_target(out, summary_path)
    reporter = RunStatusReporter(
        experiment_type="graph_coloring_to_gpqa_transfer",
        benchmark_family="gpqa",
        split="held-out",
        seed=seed,
        worker_count=len(champion.node_ids),
        provider_metadata=_provider_metadata_for_summary(manifest, completion_mode, token_budget=int(execution["max_tokens"])),
        output_dir=out,
        total_problem_count=2 * len(gpqa_held),
        summary_path=summary_target,
        dashboard_path=dashboard_path,
        population_size=None,
        generations=None,
        selection_mode=selection_mode,
    )
    reporter.start()
    traces = []
    for idx, problem in enumerate(gpqa_held):
        trace = run_synchronous_problem(
            genome=champion,
            problem=problem,
            manifest=manifest,
            completion_fn=fn,
            client=active_client,
            completion_mode=completion_mode,
            run_id=f"transfer_{selection_mode}_{idx}",
            max_rounds=_effective_problem_rounds(problem, execution),
            max_tokens=_effective_problem_budget(problem, execution),
            transitive_visibility=bool(execution["transitive_visibility"]),
            budget_prompt_estimator=str(
                execution.get("budget_prompt_estimator", "legacy_whitespace")
            ),
            worker_concurrency_limit=same_round_worker_limit,
            request_limiter=request_limiter,
        )
        traces.append(trace)
        reporter.progress(
            "problem_completed",
            current_phase="held_out_transfer",
            completed_problem_count=len(traces),
            last_completed_trace_path=out / f"{trace.run_id}.json",
            problem_id=problem.problem_id,
            run_id=trace.run_id,
            token_usage=trace.token_usage,
        )
    trace_paths = _write_traces(traces, out)
    reporter.progress(
        "baseline_started",
        current_phase="solo_held_out",
        completed_problem_count=len(traces),
        baseline_problem_count=len(gpqa_held),
        baseline_completed_problem_count=0,
        baseline_active_problem_count=0,
    )

    def report_transfer_baseline_progress(event: dict[str, Any]) -> None:
        event_type = str(event["event_type"])
        fields = {
            key: value
            for key, value in event.items()
            if key != "event_type"
        }
        reporter.progress(
            event_type,
            current_phase="solo_held_out",
            completed_problem_count=(
                len(traces)
                + int(event.get("baseline_completed_problem_count", 0))
            ),
            **fields,
        )

    baseline = _run_matched_baselines(
        problems=list(gpqa_held),
        evolved_traces=traces,
        manifest=manifest,
        completion_fn=fn,
        client=active_client,
        baseline_config=baseline_config,
        default_token_budget=int(execution["max_tokens"]),
        budget_prompt_estimator=str(
            execution.get("budget_prompt_estimator", "legacy_whitespace")
        ),
        request_limiter=request_limiter,
        progress_callback=report_transfer_baseline_progress,
    )
    reporter.progress(
        "baseline_completed",
        current_phase="solo_held_out",
        completed_problem_count=len(traces) + len(baseline),
        baseline_problem_count=len(baseline),
        baseline_completed_problem_count=len(baseline),
        baseline_active_problem_count=0,
    )
    summary = _summary(
        experiment_type="graph_coloring_to_gpqa_transfer",
        selection_mode=selection_mode,
        seed=seed,
        completion_mode=completion_mode,
        manifest=manifest,
        client=active_client,
        champion=champion,
        traces=traces,
        trace_paths=trace_paths,
        baseline=baseline,
        generation_records=[],
        extra={
            "source_champion": source["champion_genome"],
            "frozen_before_gpqa": True,
            "execution": execution,
            "concurrency": _concurrency_payload(
                manifest=manifest,
                configured_genome_limit=1,
                effective_genome_limit=1,
                worker_limit=same_round_worker_limit,
                worker_capacity=len(champion.node_ids),
                request_limiter=request_limiter,
                genome_limit_source="not_applicable_transfer_held_out",
            ),
            "benchmark": benchmark,
            "held_out_problem_ids": [problem.problem_id for problem in gpqa_held],
        },
    )
    reporter.finish(summary_path=summary_target, dashboard_path=dashboard_path, trace_paths=trace_paths)
    summary["run_status"] = _run_status_payload(reporter)
    summary["run_info"] = _run_info_payload(reporter)
    _write_summary(summary, out, summary_path)
    return summary


def run_type2_experiment(
    *,
    seed: int = 20260624,
    completion_fn: Callable[[str], str] | None = None,
    completion_mode: CompletionMode = "fake",
    client: CompletionClient | None = None,
    output_dir: str = "runs",
    model_tag: str | None = None,
    endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
    timeout: int = DEFAULT_OLLAMA_TIMEOUT,
    temperature: float = 0.0,
    top_p: float = 1.0,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    worker_config: WorkerBackendConfig | None = None,
    ga_config: dict[str, Any] | None = None,
    execution_config: dict[str, Any] | None = None,
    benchmark_config: dict[str, Any] | None = None,
    summary_path: str | Path | None = None,
    dashboard_path: str | Path | None = None,
) -> dict[str, Any]:
    experiment_start = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_attempt_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{time.time_ns()}"
    call_log_path = out / f"type2_calls_{run_attempt_id}.jsonl"
    call_stream_path = out / f"type2_call_stream_{run_attempt_id}.jsonl"
    progress_log_path = out / f"type2_progress_{run_attempt_id}.jsonl"
    status_path = out / "status.json"
    call_log_path.write_text("", encoding="utf-8")
    call_stream_path.write_text("", encoding="utf-8")
    progress_log_path.write_text("", encoding="utf-8")
    ga_model = GAConfig.model_validate(
        {
            "population_size": 4,
            "generations": 4,
            "max_generations": 4,
            "early_stopping_enabled": False,
            "convergence_patience_generations": 2,
            "min_relative_fitness_improvement": 0.0,
            "min_genomic_diversity": 0.0,
            "selection_mode": "rank_survivor",
            "min_nodes": 4,
            "max_nodes": 4,
            "fixed_node_count": True,
            "edge_probability": 0.5,
            "seed": seed,
            **(ga_config or {}),
        }
    )
    ga = ga_model.model_dump(mode="json")
    execution = _execution_protocol(
        seed=seed,
        defaults={
            "max_rounds": 3,
            "max_tokens": 8192,
            "transitive_visibility": False,
        },
        configured=execution_config,
    )
    benchmark = {"split_seed": seed, "evolution_count": 3, "held_out_count": 2, **(benchmark_config or {})}
    manifest = _type2_manifest(seed, worker_config, model_tag, endpoint, timeout, temperature, top_p, api_key_env, completion_mode)
    active_client = _prepare_client(completion_mode, manifest, client, completion_fn)
    fn = _completion_fn_for(completion_mode, completion_fn)
    evolution_problems, held_out = deterministic_type2_split(
        seed=int(benchmark["split_seed"]),
        evolution_count=int(benchmark["evolution_count"]),
        held_out_count=int(benchmark["held_out_count"]),
    )
    population = [
        with_artifact_permissions(
            random_genome(
                genome_id=f"type2_genome_{idx:03d}",
                seed=ga_model.seed + idx,
                node_count_bounds=(int(ga["min_nodes"]), int(ga["max_nodes"])),
                fixed_node_count=bool(ga["fixed_node_count"]),
                edge_probability=float(ga["edge_probability"]),
                system_prompt_version=manifest.prompt_version,
            ),
            TYPE2_ARTIFACTS,
            policy_name="type2",
        )
        for idx in range(int(ga["population_size"]))
    ]
    _require_viable_population(population, phase="type2 initialization")
    max_rounds = int(execution["max_rounds"])
    planned_problem_evaluations = int(ga_model.max_generations or 0) * len(population) * len(evolution_problems) + len(held_out)
    planned_api_calls_upper_bound = planned_problem_evaluations * max_rounds * int(ga["max_nodes"])
    progress_state: dict[str, Any] = {
        "calls_started": 0,
        "calls_completed": 0,
        "calls_failed": 0,
        "planned_api_calls_upper_bound": planned_api_calls_upper_bound,
        "problem_evaluations_completed": 0,
        "planned_problem_evaluations": planned_problem_evaluations,
    }
    configured_genome_limit = execution.get("genome_concurrency_limit")
    requested_genome_limit = (
        int(configured_genome_limit)
        if configured_genome_limit is not None
        else manifest.concurrency_limit
    )
    parallel_workers = _parallel_evaluation_limit(
        manifest,
        len(population),
        configured_limit=(
            int(configured_genome_limit)
            if configured_genome_limit is not None
            else None
        ),
    )
    same_round_worker_limit = int(execution["worker_concurrency_limit"])
    request_limiter = RequestConcurrencyLimiter(manifest.concurrency_limit)
    genome_limit_source = (
        "execution.genome_concurrency_limit"
        if configured_genome_limit is not None
        else "legacy_worker.concurrency_limit"
    )
    summary_target = _summary_target(out, summary_path)
    reporter = RunStatusReporter(
        experiment_type="type2_resolution_experiment",
        benchmark_family="open_ended",
        split="evolution+held-out",
        seed=seed,
        worker_count=int(ga["max_nodes"]),
        provider_metadata=_provider_metadata_for_summary(manifest, completion_mode, token_budget=int(execution["max_tokens"])),
        output_dir=out,
        total_problem_count=planned_problem_evaluations,
        summary_path=summary_target,
        dashboard_path=dashboard_path,
        population_size=len(population),
        generations=int(ga_model.max_generations or 0),
        selection_mode=ga_model.selection_mode,
    )
    reporter.start()
    progress_lock = RLock()

    def emit_progress(event_type: str, **fields: Any) -> None:
        with progress_lock:
            if event_type == "problem_evaluation_completed":
                progress_state["problem_evaluations_completed"] = int(progress_state["problem_evaluations_completed"]) + 1
            calls_done = int(progress_state["calls_completed"]) + int(progress_state["calls_failed"])
            event = {
                "timestamp": time.time(),
                "elapsed_ms": (time.perf_counter() - experiment_start) * 1000.0,
                "run_attempt_id": run_attempt_id,
                "event_type": event_type,
                "completion_mode": completion_mode,
                "provider_mode": completion_mode,
                "backend": manifest.backend,
                "model_tag": manifest.model_tag,
                "output_dir": str(out),
                "summary_path": str(summary_target),
                "dashboard_path": str(dashboard_path) if dashboard_path is not None else None,
                "call_log_path": str(call_log_path),
                "call_stream_path": str(call_stream_path),
                "progress_log_path": str(progress_log_path),
                "status_path": str(status_path),
                "planned_api_calls_upper_bound": planned_api_calls_upper_bound,
                "parallel_evaluation_limit": parallel_workers,
                "completed_problem_count": progress_state["problem_evaluations_completed"],
                "total_problem_count": progress_state["planned_problem_evaluations"],
                "calls_started": progress_state["calls_started"],
                "calls_completed": progress_state["calls_completed"],
                "calls_failed": progress_state["calls_failed"],
                "calls_done": calls_done,
                "progress_bar": _progress_bar(calls_done, planned_api_calls_upper_bound),
                **fields,
            }
            if event_type == "problem_evaluation_completed":
                reporter.progress(
                    "problem_completed",
                    current_phase=str(event.get("experiment_phase") or "type2"),
                    completed_problem_count=int(progress_state["problem_evaluations_completed"]),
                    generation=event.get("generation") if isinstance(event.get("generation"), int) else None,
                    last_completed_trace_path=out / f"{event.get('run_id')}.json" if event.get("experiment_phase") == "held_out" and event.get("run_id") else None,
                    problem_id=event.get("problem_id"),
                    run_id=event.get("run_id"),
                )
            _append_jsonl(progress_log_path, event)
            _write_json_atomic(status_path, event)
            parts = [f"type2 {event['progress_bar']}", event_type]
            for key in (
                "experiment_phase",
                "generation",
                "genome_index",
                "genome_id",
                "problem_index",
                "problem_id",
                "round",
                "node_id",
                "call_id",
            ):
                value = event.get(key)
                if value is not None:
                    parts.append(f"{key}={value}")
            if event.get("error_type"):
                parts.append(f"error_type={event['error_type']}")
            print(" ".join(parts), file=sys.stderr, flush=True)

    def operational_call_logger(payload: dict[str, Any]) -> dict[str, Any]:
        with progress_lock:
            event_type = str(payload.get("event_type", "call_event"))
            if event_type == "call_started":
                progress_state["calls_started"] = int(progress_state["calls_started"]) + 1
            elif event_type == "call_completed":
                progress_state["calls_completed"] = int(progress_state["calls_completed"]) + 1
            elif event_type == "call_failed":
                progress_state["calls_failed"] = int(progress_state["calls_failed"]) + 1
            full_payload = {
                "timestamp": time.time(),
                "elapsed_ms": (time.perf_counter() - experiment_start) * 1000.0,
                "run_attempt_id": run_attempt_id,
                **payload,
            }
            _append_jsonl(call_stream_path, full_payload)
            compact_payload = {
                key: value
                for key, value in full_payload.items()
                if key not in {"prompt", "raw_completion", "timestamp", "run_attempt_id", "event_type"}
            }
            emit_progress(event_type, **compact_payload)
            return full_payload

    canonical_call_event_count = 0

    def capture_call_logger(buffer: list[dict[str, Any]]) -> Callable[[dict[str, Any]], None]:
        def capture(payload: dict[str, Any]) -> None:
            buffer.append(operational_call_logger(payload))

        return capture

    def flush_canonical_call_events(events: list[dict[str, Any]]) -> None:
        nonlocal canonical_call_event_count
        for payload in events:
            _append_jsonl(
                call_log_path,
                {
                    "canonical_event_index": canonical_call_event_count,
                    "log_order": "generation_genome_problem_round_planned_event_v1",
                    **payload,
                },
            )
            canonical_call_event_count += 1

    emit_progress(
        "experiment_started",
        experiment_phase="initialization",
        population_size=len(population),
        evolution_problem_count=len(evolution_problems),
        held_out_problem_count=len(held_out),
        max_rounds=max_rounds,
        max_nodes=int(ga["max_nodes"]),
        parallel_evaluation_limit=parallel_workers,
        same_round_worker_concurrency_limit=same_round_worker_limit,
        global_request_concurrency_limit=manifest.concurrency_limit,
    )
    generation_records: list[dict[str, Any]] = []
    stop = stopping_decision([], config=ga_model, selection_mode=ga_model.selection_mode)
    evolution_trace_paths: list[str] = []
    for generation in range(int(ga_model.max_generations or 0)):
        emit_progress("generation_started", experiment_phase="evolution", generation=generation)
        diversity = population_genomic_diversity(population)
        evaluated_population = [genome.model_dump(mode="json") for genome in population]

        def evaluate_genome(
            genome_index: int,
            genome: Genome,
        ) -> tuple[EvaluationSummary, list[dict[str, Any]]]:
            emit_progress(
                "genome_evaluation_started",
                experiment_phase="evolution",
                generation=generation,
                genome_index=genome_index,
                genome_id=genome.genome_id,
                node_count=len(genome.node_ids),
            )
            traces = []
            canonical_events: list[dict[str, Any]] = []
            buffered_call_logger = capture_call_logger(canonical_events)
            for problem_index, problem in enumerate(evolution_problems):
                run_id = f"type2_proxy_g{generation}_{genome.genome_id}_{problem_index}"
                emit_progress(
                    "problem_evaluation_started",
                    experiment_phase="evolution",
                    generation=generation,
                    genome_index=genome_index,
                    genome_id=genome.genome_id,
                    problem_index=problem_index,
                    problem_id=problem.problem_id,
                    run_id=run_id,
                )
                trace = run_type2_problem(
                    genome=genome,
                    problem=problem,
                    manifest=manifest,
                    completion_fn=fn,
                    client=active_client,
                    completion_mode=completion_mode,
                    run_id=run_id,
                    max_rounds=_effective_problem_rounds(problem, execution),
                    max_tokens=_effective_problem_budget(problem, execution),
                    transitive_visibility=bool(execution["transitive_visibility"]),
                    budget_prompt_estimator=str(execution["budget_prompt_estimator"]),
                    worker_concurrency_limit=same_round_worker_limit,
                    request_limiter=request_limiter,
                    call_logger=buffered_call_logger,
                    run_context={
                        "experiment_phase": "evolution",
                        "generation": generation,
                        "genome_index": genome_index,
                        "problem_index": problem_index,
                    },
                )
                traces.append(trace)
                emit_progress(
                    "problem_evaluation_completed",
                    experiment_phase="evolution",
                    generation=generation,
                    genome_index=genome_index,
                    genome_id=genome.genome_id,
                    problem_index=problem_index,
                    problem_id=problem.problem_id,
                    run_id=run_id,
                    token_usage=trace.token_usage,
                    record_count=len(trace.records),
                )
            paths = _write_traces(traces, out / "evolution")
            summary = _type2_evaluation_summary(genome.genome_id, traces, trace_paths=paths)
            emit_progress(
                "genome_evaluation_completed",
                experiment_phase="evolution",
                generation=generation,
                genome_index=genome_index,
                genome_id=genome.genome_id,
                evaluated_problem_count=len(traces),
            )
            return summary, canonical_events

        evaluated_results = _map_population(
            population,
            max_workers=parallel_workers,
            evaluate_genome=evaluate_genome,
        )
        summaries = [summary for summary, _events in evaluated_results]
        for _summary_item, canonical_events in evaluated_results:
            flush_canonical_call_events(canonical_events)
        ranked = sorted(summaries, key=lambda item: (-scalar_fitness(item), item.genome_id))
        rank_signal = [item.genome_id for item in ranked]
        survivor_count = max(1, len(ranked) // 2)
        survivor_labels = {item.genome_id: index < survivor_count for index, item in enumerate(ranked)}
        next_population, constructor_record = _construct_population(
            population,
            summaries,
            selection_mode=ga_model.selection_mode,
            seed=ga_model.seed + generation,
            ranking_mode="scalar",
        )
        population = [with_artifact_permissions(genome, TYPE2_ARTIFACTS, policy_name="type2") for genome in next_population]
        _require_viable_population(population, phase=f"type2 generation {generation} construction")
        generation_trace_paths = [path for item in summaries for path in item.trace_paths]
        evolution_trace_paths.extend(generation_trace_paths)
        best = ranked[0] if ranked else None
        generation_records.append(
            {
                "generation": generation,
                "evaluated_population": evaluated_population,
                "evaluation_summaries": [_evaluation_summary_payload(item) for item in summaries],
                "evolution_trace_paths": generation_trace_paths,
                "population_diversity": diversity,
                "parallel_evaluation_limit": parallel_workers,
                "concurrency": _concurrency_payload(
                    manifest=manifest,
                    configured_genome_limit=requested_genome_limit,
                    effective_genome_limit=parallel_workers,
                    worker_limit=same_round_worker_limit,
                    worker_capacity=int(ga["max_nodes"]),
                    request_limiter=request_limiter,
                    genome_limit_source=genome_limit_source,
                ),
                "best_evolution_fitness": scalar_fitness(best) if best else None,
                "best_type2_proxy_quality": best.semantic_score if best else None,
                "rank_signal": rank_signal,
                "survivor_labels": survivor_labels,
                "selector_scores": {
                    item.genome_id: scalar_fitness(item)
                    for item in summaries
                },
                "constructor": constructor_record,
                "selection_signal": "type2_proxy_metric_no_adjudication",
            }
        )
        stop = stopping_decision(generation_records, config=ga_model, selection_mode=ga_model.selection_mode)
        generation_records[-1]["stopping_decision"] = stop.model_dump(mode="json")
        emit_progress(
            "generation_completed",
            experiment_phase="evolution",
            generation=generation,
            best_genome_id=best.genome_id if best else None,
            best_evolution_fitness=scalar_fitness(best) if best else None,
            stopping_decision=stop.model_dump(mode="json"),
            parallel_evaluation_limit=parallel_workers,
        )
        if stop.stopping_reason != "not_stopped":
            break
    champion = population[0]
    emit_progress("held_out_started", experiment_phase="held_out", champion_genome_id=champion.genome_id)
    held_traces = []
    for problem_index, problem in enumerate(held_out):
        run_id = f"type2_experiment_held_{problem_index}"
        emit_progress(
            "problem_evaluation_started",
            experiment_phase="held_out",
            genome_index=0,
            genome_id=champion.genome_id,
            problem_index=problem_index,
            problem_id=problem.problem_id,
            run_id=run_id,
        )
        canonical_events: list[dict[str, Any]] = []
        trace = run_type2_problem(
            genome=champion,
            problem=problem,
            manifest=manifest,
            completion_fn=fn,
            client=active_client,
            completion_mode=completion_mode,
            run_id=run_id,
            max_rounds=_effective_problem_rounds(problem, execution),
            max_tokens=_effective_problem_budget(problem, execution),
            transitive_visibility=bool(execution["transitive_visibility"]),
            budget_prompt_estimator=str(execution["budget_prompt_estimator"]),
            worker_concurrency_limit=same_round_worker_limit,
            request_limiter=request_limiter,
            call_logger=capture_call_logger(canonical_events),
            run_context={
                "experiment_phase": "held_out",
                "genome_index": 0,
                "problem_index": problem_index,
            },
        )
        flush_canonical_call_events(canonical_events)
        held_traces.append(trace)
        emit_progress(
            "problem_evaluation_completed",
            experiment_phase="held_out",
            genome_index=0,
            genome_id=champion.genome_id,
            problem_index=problem_index,
            problem_id=problem.problem_id,
            run_id=run_id,
            token_usage=trace.token_usage,
            record_count=len(trace.records),
        )
    trace_paths = _write_traces(held_traces, out)
    summary = _type2_summary(
        seed=seed,
        completion_mode=completion_mode,
        manifest=manifest,
        client=active_client,
        genome=champion,
        traces=held_traces,
        trace_paths=trace_paths,
        execution=execution,
    )
    total_execution_time_ms = (time.perf_counter() - experiment_start) * 1000.0
    summary.update(
        {
            "experiment_type": "type2_resolution_experiment",
            "selection_mode": ga_model.selection_mode,
            "generation_records": generation_records,
            "convergence_settings": ga_model.model_dump(mode="json"),
            "stopping_decision": stop.model_dump(mode="json"),
            "benchmark": benchmark,
            "type2_selection_signal": "proxy_metric_no_adjudication",
            "total_execution_time_ms": total_execution_time_ms,
            "total_execution_time_scope": "run_type2_experiment_start_to_before_summary_write",
            "evolution_problem_ids": [problem.problem_id for problem in evolution_problems],
            "held_out_problem_ids": [problem.problem_id for problem in held_out],
            "evolution_trace_paths": evolution_trace_paths,
            "concurrency": _concurrency_payload(
                manifest=manifest,
                configured_genome_limit=requested_genome_limit,
                effective_genome_limit=parallel_workers,
                worker_limit=same_round_worker_limit,
                worker_capacity=int(ga["max_nodes"]),
                request_limiter=request_limiter,
                genome_limit_source=genome_limit_source,
            ),
            "instrumentation": {
                "run_attempt_id": run_attempt_id,
                "call_log_path": str(call_log_path),
                "call_stream_path": str(call_stream_path),
                "canonical_call_event_count": canonical_call_event_count,
                "progress_log_path": str(progress_log_path),
                "status_path": str(status_path),
                "planned_api_calls_upper_bound": planned_api_calls_upper_bound,
                "planned_problem_evaluations": planned_problem_evaluations,
                "problem_evaluations_completed": progress_state["problem_evaluations_completed"],
                "parallel_evaluation_limit": parallel_workers,
                "same_round_worker_concurrency_limit": same_round_worker_limit,
                "global_request_concurrency_limit": manifest.concurrency_limit,
                "global_peak_in_flight": request_limiter.peak,
                "calls_started": progress_state["calls_started"],
                "calls_completed": progress_state["calls_completed"],
                "calls_failed": progress_state["calls_failed"],
            },
        }
    )
    emit_progress(
        "experiment_completed",
        experiment_phase="completed",
        summary_path=str(summary_target),
        trace_paths=trace_paths,
    )
    reporter.finish(summary_path=summary_target, dashboard_path=dashboard_path, trace_paths=trace_paths)
    summary["run_status"] = _run_status_payload(reporter)
    summary["run_info"] = _run_info_payload(reporter)
    _write_summary(summary, out, summary_path)
    return summary


def run_type2_smoke(
    *,
    seed: int = 20260624,
    completion_fn: Callable[[str], str] | None = None,
    completion_mode: CompletionMode = "fake",
    client: CompletionClient | None = None,
    output_dir: str = "runs",
    model_tag: str | None = None,
    endpoint: str = DEFAULT_OLLAMA_ENDPOINT,
    timeout: int = DEFAULT_OLLAMA_TIMEOUT,
    temperature: float = 0.0,
    top_p: float = 1.0,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    worker_config: WorkerBackendConfig | None = None,
    execution_config: dict[str, Any] | None = None,
    summary_path: str | Path | None = None,
    dashboard_path: str | Path | None = None,
) -> dict[str, Any]:
    execution = _execution_protocol(
        seed=seed,
        defaults={
            "max_rounds": 2,
            "max_tokens": 4096,
            "transitive_visibility": False,
        },
        configured=execution_config,
    )
    manifest = _type2_manifest(seed, worker_config, model_tag, endpoint, timeout, temperature, top_p, api_key_env, completion_mode)
    active_client = _prepare_client(completion_mode, manifest, client, completion_fn)
    fn = _completion_fn_for(completion_mode, completion_fn)
    same_round_worker_limit = int(execution["worker_concurrency_limit"])
    request_limiter = RequestConcurrencyLimiter(manifest.concurrency_limit)
    genome = with_artifact_permissions(
        random_genome(
            genome_id="type2_smoke_genome",
            seed=seed,
            node_count_bounds=(2, 2),
            fixed_node_count=True,
            edge_probability=1.0,
            system_prompt_version=manifest.prompt_version,
        ),
        TYPE2_ARTIFACTS,
        policy_name="type2",
    )
    problems = load_smoke_type2_problems()
    out = Path(output_dir)
    summary_target = _summary_target(out, summary_path)
    reporter = RunStatusReporter(
        experiment_type="type2_resolution_smoke",
        benchmark_family="open_ended",
        split="smoke",
        seed=seed,
        worker_count=len(genome.node_ids),
        provider_metadata=_provider_metadata_for_summary(manifest, completion_mode, token_budget=int(execution["max_tokens"])),
        output_dir=out,
        total_problem_count=len(problems),
        summary_path=summary_target,
        dashboard_path=dashboard_path,
        selection_mode="not_applicable_type2_smoke",
    )
    reporter.start()
    traces = []
    for idx, problem in enumerate(problems):
        trace = run_type2_problem(
            genome=genome,
            problem=problem,
            manifest=manifest,
            completion_fn=fn,
            client=active_client,
            completion_mode=completion_mode,
            run_id=f"type2_smoke_{idx}",
            max_rounds=_effective_problem_rounds(problem, execution),
            max_tokens=_effective_problem_budget(problem, execution),
            transitive_visibility=bool(execution["transitive_visibility"]),
            budget_prompt_estimator=str(execution["budget_prompt_estimator"]),
            worker_concurrency_limit=same_round_worker_limit,
            request_limiter=request_limiter,
        )
        traces.append(trace)
        reporter.progress(
            "problem_completed",
            current_phase="smoke",
            completed_problem_count=len(traces),
            last_completed_trace_path=out / f"{trace.run_id}.json",
            problem_id=problem.problem_id,
            run_id=trace.run_id,
            token_usage=trace.token_usage,
        )
    trace_paths = _write_traces(traces, out)
    summary = _type2_summary(
        seed=seed,
        completion_mode=completion_mode,
        manifest=manifest,
        client=active_client,
        genome=genome,
        traces=traces,
        trace_paths=trace_paths,
        execution=execution,
    )
    summary["concurrency"] = _concurrency_payload(
        manifest=manifest,
        configured_genome_limit=1,
        effective_genome_limit=1,
        worker_limit=same_round_worker_limit,
        worker_capacity=len(genome.node_ids),
        request_limiter=request_limiter,
        genome_limit_source="not_applicable_type2_smoke",
    )
    reporter.finish(summary_path=summary_target, dashboard_path=dashboard_path, trace_paths=trace_paths)
    summary["run_status"] = _run_status_payload(reporter)
    summary["run_info"] = _run_info_payload(reporter)
    _write_summary(summary, out, summary_path)
    return summary


def _endpoint_for_backend(backend: str, endpoint: str | None) -> str:
    if endpoint:
        return endpoint
    return DEFAULT_API_ENDPOINT if backend == "api" else DEFAULT_OLLAMA_ENDPOINT


def _api_key_env_for_backend(backend: str, api_key_env: str | None) -> str | None:
    if backend != "api":
        return None
    return api_key_env or DEFAULT_API_KEY_ENV


def _manifest_for(
    family: str,
    seed: int,
    worker_config: WorkerBackendConfig | None,
    model_tag: str | None,
    endpoint: str,
    timeout: int,
    temperature: float,
    top_p: float,
    api_key_env: str,
    completion_mode: CompletionMode,
) -> WorkerManifest:
    if worker_config is not None:
        return WorkerManifest(
            backend=worker_config.backend,
            model_tag=worker_config.model_tag,
            temperature=worker_config.temperature,
            top_p=worker_config.top_p,
            concurrency_limit=worker_config.concurrency_limit,
            prompt_version=DEFAULT_PROMPT_VERSION,
            prompt_content_hash=prompt_content_hash(DEFAULT_PROMPT_VERSION),
            parser_version=DEFAULT_PARSER_VERSION,
            verifier_version=DEFAULT_VERIFIER_VERSION,
            seed=worker_config.seed,
            endpoint=_endpoint_for_backend(worker_config.backend, worker_config.endpoint),
            timeout=worker_config.timeout,
            num_predict=worker_config.num_predict,
            num_ctx=worker_config.num_ctx,
            max_call_attempts=worker_config.max_call_attempts,
            retry_backoff_seconds=worker_config.retry_backoff_seconds,
            api_key_env=_api_key_env_for_backend(worker_config.backend, worker_config.api_key_env),
            reasoning_effort=worker_config.reasoning_effort,
        )
    default_model = DEFAULT_GRAPH_COLORING_WORKER_MODEL if family == "graph_coloring" else DEFAULT_GPQA_WORKER_MODEL
    backend = "api" if completion_mode == "live_api" else "ollama"
    selected_endpoint = endpoint
    if completion_mode == "live_api" and endpoint == DEFAULT_OLLAMA_ENDPOINT:
        selected_endpoint = DEFAULT_API_ENDPOINT
    return WorkerManifest(
        backend=backend,
        model_tag=model_tag or (DEFAULT_API_WORKER_MODEL if completion_mode == "live_api" else default_model),
        temperature=temperature,
        top_p=top_p,
        concurrency_limit=1,
        prompt_version=DEFAULT_PROMPT_VERSION,
        prompt_content_hash=prompt_content_hash(DEFAULT_PROMPT_VERSION),
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        seed=seed,
        endpoint=selected_endpoint,
        timeout=timeout,
        api_key_env=api_key_env if backend == "api" else None,
    )


def _type2_manifest(
    seed: int,
    worker_config: WorkerBackendConfig | None,
    model_tag: str | None,
    endpoint: str,
    timeout: int,
    temperature: float,
    top_p: float,
    api_key_env: str,
    completion_mode: CompletionMode,
) -> WorkerManifest:
    if worker_config is not None:
        return WorkerManifest(
            backend=worker_config.backend,
            model_tag=worker_config.model_tag,
            temperature=worker_config.temperature,
            top_p=worker_config.top_p,
            concurrency_limit=worker_config.concurrency_limit,
            prompt_version=TYPE2_PROMPT_VERSION,
            prompt_content_hash=prompt_content_hash(TYPE2_PROMPT_VERSION),
            parser_version=TYPE2_PARSER_VERSION,
            verifier_version=TYPE2_VERIFIER_VERSION,
            seed=worker_config.seed,
            endpoint=_endpoint_for_backend(worker_config.backend, worker_config.endpoint),
            timeout=worker_config.timeout,
            num_predict=worker_config.num_predict,
            num_ctx=worker_config.num_ctx,
            max_call_attempts=worker_config.max_call_attempts,
            retry_backoff_seconds=worker_config.retry_backoff_seconds,
            api_key_env=_api_key_env_for_backend(worker_config.backend, worker_config.api_key_env),
            reasoning_effort=worker_config.reasoning_effort,
        )
    backend = "api" if completion_mode == "live_api" else "ollama"
    selected_endpoint = endpoint
    if completion_mode == "live_api" and endpoint == DEFAULT_OLLAMA_ENDPOINT:
        selected_endpoint = DEFAULT_API_ENDPOINT
    return WorkerManifest(
        backend=backend,
        model_tag=model_tag or (DEFAULT_API_WORKER_MODEL if completion_mode == "live_api" else DEFAULT_GPQA_WORKER_MODEL),
        temperature=temperature,
        top_p=top_p,
        concurrency_limit=1,
        prompt_version=TYPE2_PROMPT_VERSION,
        prompt_content_hash=prompt_content_hash(TYPE2_PROMPT_VERSION),
        parser_version=TYPE2_PARSER_VERSION,
        verifier_version=TYPE2_VERIFIER_VERSION,
        seed=seed,
        endpoint=selected_endpoint,
        timeout=timeout,
        api_key_env=api_key_env if backend == "api" else None,
    )


def _prepare_client(
    completion_mode: CompletionMode,
    manifest: WorkerManifest,
    client: CompletionClient | None,
    completion_fn: Callable[[str], str] | None,
) -> CompletionClient | None:
    if completion_mode == "fake":
        return client
    if completion_fn is not None:
        raise ValueError(f"{completion_mode} mode must not receive a fake completion_fn")
    expected_backend = "api" if completion_mode == "live_api" else "ollama"
    if manifest.backend != expected_backend:
        raise ValueError(f"{completion_mode} requires worker backend {expected_backend!r}, got {manifest.backend!r}")
    parsed_manifest_endpoint = urlsplit(
        manifest.endpoint
        or (DEFAULT_API_ENDPOINT if manifest.backend == "api" else DEFAULT_OLLAMA_ENDPOINT)
    )
    manifest_host = (parsed_manifest_endpoint.hostname or "").lower()
    if manifest_host == "openai.com" or manifest_host.endswith(".openai.com"):
        raise ValueError(
            "direct OpenAI API experiment runs are prohibited; use the OpenRouter endpoint or Ollama"
        )
    if manifest.api_key_env == "OPENAI_API_KEY":
        raise ValueError(
            "OPENAI_API_KEY is prohibited for experiment runs; use OPENROUTER_API_KEY or Ollama"
        )
    if completion_mode == "live_api":
        if (
            parsed_manifest_endpoint.scheme.lower() != "https"
            or manifest_host != "openrouter.ai"
        ):
            raise ValueError("live API experiment runs must use the HTTPS OpenRouter endpoint")
        if manifest.api_key_env != DEFAULT_API_KEY_ENV:
            raise ValueError("live API experiment runs must use OPENROUTER_API_KEY")
        _load_repository_api_key(manifest.api_key_env)
    active = client or client_from_manifest(manifest)
    parsed_active_endpoint = urlsplit(active.endpoint)
    active_host = (parsed_active_endpoint.hostname or "").lower()
    if active_host == "openai.com" or active_host.endswith(".openai.com"):
        raise ValueError(
            "direct OpenAI API clients are prohibited; a live API client must connect through the HTTPS OpenRouter endpoint, or use Ollama"
        )
    if completion_mode == "live_api":
        if parsed_active_endpoint.scheme.lower() != "https" or active_host != "openrouter.ai":
            raise ValueError("live API client must connect through the HTTPS OpenRouter endpoint")
    active.assert_available(manifest.model_tag)
    return active


def _load_repository_api_key(api_key_env: str | None) -> None:
    """Load only the requested credential from the repository-root .env, if needed.

    Values are never returned or logged. Existing process environment values take
    precedence, which keeps CI and injected-secret workflows deterministic.
    """

    if api_key_env is None or os.environ.get(api_key_env):
        return
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        normalized_key = key.strip()
        if normalized_key.startswith("export "):
            normalized_key = normalized_key.removeprefix("export ").strip()
        if normalized_key != api_key_env:
            continue
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
            cleaned = cleaned[1:-1]
        if cleaned:
            os.environ[api_key_env] = cleaned
        return


def _completion_fn_for(completion_mode: CompletionMode, completion_fn: Callable[[str], str] | None) -> Callable[[str], str] | None:
    if completion_mode in {"live_ollama", "live_api"}:
        return None
    return completion_fn or _default_completion


def _write_traces(traces: list[Any], out: Path) -> list[str]:
    trace_paths = []
    for trace in traces:
        path = out / f"{trace.run_id}.json"
        write_trace(trace, path)
        trace_paths.append(str(path))
    return trace_paths


def _summary(
    *,
    experiment_type: str,
    selection_mode: str,
    seed: int,
    completion_mode: CompletionMode,
    manifest: WorkerManifest,
    client: CompletionClient | None,
    champion: Genome,
    traces: list[Any],
    trace_paths: list[str],
    baseline: list[dict[str, Any]],
    generation_records: list[dict[str, Any]],
    extra: dict[str, Any],
) -> dict[str, Any]:
    token_usage = _aggregate_token_usage(traces)
    token_sources = {trace.token_count_source for trace in traces} | {item.get("token_count_source", "estimated") for item in baseline}
    recorded_manifest = manifest_for_recording(manifest)
    provider_metadata = _provider_metadata_for_summary(
        manifest,
        completion_mode,
        token_budget=max((trace.baseline_budget or 0 for trace in traces), default=None),
    )
    summary = {
        "experiment_type": experiment_type,
        "completion_mode": completion_mode,
        "provider_metadata": provider_metadata.model_dump(mode="json"),
        "selection_mode": selection_mode,
        "seed": seed,
        "worker_manifest": recorded_manifest.model_dump(mode="json"),
        "worker_client_config": _client_config_for_recording(manifest, client),
        "model_tag": manifest.model_tag,
        "prompt_version": manifest.prompt_version,
        "parser_version": manifest.parser_version,
        "verifier_version": manifest.verifier_version,
        "decoding_parameters": {"temperature": manifest.temperature, "top_p": manifest.top_p, "seed": manifest.seed},
        "champion_genome": champion.model_dump(mode="json"),
        "metrics": [compute_trace_metrics(trace) for trace in traces],
        "held_out_results": [trace.final_candidate is not None for trace in traces],
        "baseline_budget": baseline,
        "trace_paths": trace_paths,
        "generation_records": generation_records,
        "token_usage": token_usage,
        "token_count_source": "provider" if token_sources == {"provider"} else "estimated",
    }
    summary.update(extra)
    return summary


def _type2_summary(
    *,
    seed: int,
    completion_mode: CompletionMode,
    manifest: WorkerManifest,
    client: CompletionClient | None,
    genome: Genome,
    traces: list[Any],
    trace_paths: list[str],
    execution: dict[str, Any],
) -> dict[str, Any]:
    token_usage = _aggregate_token_usage(traces)
    token_sources = {trace.token_count_source for trace in traces}
    packages = [
        trace.type2_resolution.model_dump(mode="json")
        for trace in traces
        if trace.type2_resolution is not None
    ]
    recorded_manifest = manifest_for_recording(manifest)
    provider_metadata = _provider_metadata_for_summary(
        manifest,
        completion_mode,
        token_budget=max((trace.baseline_budget or 0 for trace in traces), default=None),
    )
    return {
        "experiment_type": "type2_resolution_smoke",
        "completion_mode": completion_mode,
        "provider_metadata": provider_metadata.model_dump(mode="json"),
        "selection_mode": "not_applicable_type2_smoke",
        "seed": seed,
        "worker_manifest": recorded_manifest.model_dump(mode="json"),
        "worker_client_config": _client_config_for_recording(manifest, client),
        "model_tag": manifest.model_tag,
        "prompt_version": manifest.prompt_version,
        "parser_version": manifest.parser_version,
        "verifier_version": manifest.verifier_version,
        "decoding_parameters": {"temperature": manifest.temperature, "top_p": manifest.top_p, "seed": manifest.seed},
        "champion_genome": genome.model_dump(mode="json"),
        "type2_resolution_packages": packages,
        "adjudication_statuses": [package["status"] for package in packages],
        "metrics": [compute_trace_metrics(trace) for trace in traces],
        "trace_paths": trace_paths,
        "generation_records": [],
        "execution": execution,
        "token_usage": token_usage,
        "token_count_source": "provider" if token_sources == {"provider"} else "estimated",
        "accuracy_reported": False,
        "accuracy_omitted_reason": "Type 2 runs have no held-out accuracy without external adjudication labels.",
    }


def _type2_evaluation_summary(
    genome_id: str,
    traces: list[Any],
    *,
    trace_paths: list[str] | None = None,
) -> EvaluationSummary:
    metrics = [compute_trace_metrics(trace) for trace in traces]
    proxy_quality = _type2_proxy_quality(metrics)
    type2_attempts = [
        record
        for trace in traces
        for record in trace.records
        if record.artifact_type == "type2_provisional_answer"
    ]
    rejected = [record for record in type2_attempts if record.evidence_status == EvidenceStatus.REJECTED]
    return EvaluationSummary(
        genome_id=genome_id,
        semantic_score=proxy_quality,
        verification_success_rate=0.0,
        parse_failure_rate=len(rejected) / len(type2_attempts) if type2_attempts else 0.0,
        false_positive_rate=0.0,
        token_cost=sum(trace.token_usage.get("total", 0) for trace in traces),
        coordination_overhead=_mean([float(item.get("coordination_overhead", 0.0)) for item in metrics]),
        trace_paths=list(trace_paths or []),
    )


def _type2_proxy_quality(metrics: list[dict[str, Any]]) -> float:
    components: list[float] = []
    for item in metrics:
        components.extend(
            [
                float(item.get("resolution_completeness", 0.0)),
                float(item.get("provisional_consensus_stability", 0.0)),
                1.0 - float(item.get("disagreement_rate", 1.0)),
                float(item.get("source_coverage", 0.0)),
                float(item.get("counterargument_coverage", 0.0)),
                float(item.get("suggested_check_coverage", 0.0)),
            ]
        )
    return _mean(components)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _write_summary(summary: dict[str, Any], out: Path, summary_path: str | Path | None) -> None:
    target = Path(summary_path) if summary_path is not None else out / "summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    summary["summary_path"] = str(target)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def _problem_partition(
    family: str,
    seed: int,
    *,
    partition: Literal["evolution", "held_out"],
    evolution_count: int,
    held_out_count: int,
    graph_generator: dict[str, Any] | None = None,
) -> list[GraphColoringProblem] | list[GPQAQuestion]:
    """Materialize one benchmark partition without constructing graph held-out early."""

    if family == "graph_coloring":
        count = evolution_count if partition == "evolution" else held_out_count
        seed_offset = 0 if partition == "evolution" else evolution_count
        return generate_graph_coloring_partition(
            seed=seed,
            count=count,
            split_label=partition,
            seed_offset=seed_offset,
            generation_config=graph_generator,
        )
    evolution, held_out = _problems(
        family,
        seed,
        evolution_count=evolution_count,
        held_out_count=held_out_count,
    )
    return evolution if partition == "evolution" else held_out


def _problems(
    family: str,
    seed: int,
    *,
    evolution_count: int = 5,
    held_out_count: int = 5,
    graph_generator: dict[str, Any] | None = None,
) -> tuple[list[GraphColoringProblem] | list[GPQAQuestion], list[GraphColoringProblem] | list[GPQAQuestion]]:
    if family == "graph_coloring":
        return generate_graph_coloring_split(
            seed=seed,
            evolution_count=evolution_count,
            held_out_count=held_out_count,
            generation_config=graph_generator,
        )
    evolution, held = gpqa_split(load_smoke_gpqa(), seed=seed, held_out_fraction=0.5)
    if evolution_count > len(evolution) or held_out_count > len(held):
        raise ValueError(
            "requested GPQA split counts exceed the available deterministic smoke partition: "
            f"requested evolution={evolution_count}, held_out={held_out_count}; "
            f"available evolution={len(evolution)}, held_out={len(held)}"
        )
    return evolution[:evolution_count], held[:held_out_count]


def _default_completion(prompt: str) -> str:
    if (
        "Open-ended Type 2 resolution task" in prompt
        or "Benchmark: open-ended Type 2 resolution" in prompt
    ):
        return json.dumps(
            {
                "claim": "Use deterministic smoke fixtures first, then attach external adjudication before making correctness claims.",
                "answer_type": "provisional_strategy",
                "supporting_arguments": [
                    "Small fixtures make parser and trace behavior reproducible.",
                    "External adjudication keeps open-ended quality labels separate from the original run.",
                ],
                "assumptions": ["The current run has no answer key or formal verifier."],
                "counterarguments": ["Smoke fixtures may not represent the full research task distribution."],
                "uncertainties": ["The strategy still needs evaluation on larger held-out open-ended cases."],
                "suggested_checks": ["Run a human review fixture and append an ExternalAdjudicationRecord."],
                "source_ids": ["src_smoke_protocol"],
                "confidence": 0.62,
            },
            sort_keys=True,
        )
    if "Graph-coloring" in prompt or "Benchmark: graph coloring" in prompt:
        nodes = []
        edges = []
        try:
            start = prompt.index("Nodes: ") + len("Nodes: ")
            end = prompt.index("\nEdges:", start)
            nodes = json.loads(prompt[start:end])
            edge_start = prompt.index("Edges: ") + len("Edges: ")
            edge_end = prompt.index("\nAllowed colors:", edge_start)
            edges = json.loads(prompt[edge_start:edge_end])
        except Exception:
            nodes = ["node_1"]
        colors: dict[str, int] = {}
        for node in nodes:
            neighbor_colors = set()
            for source, target in edges:
                if source == node and target in colors:
                    neighbor_colors.add(colors[target])
                if target == node and source in colors:
                    neighbor_colors.add(colors[source])
            colors[node] = next((color for color in range(3) if color not in neighbor_colors), 0)
        return json.dumps({"colors": colors})
    return "A" if "time-of-flight" in prompt else "C"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", nargs="?", choices=["graph_coloring", "gpqa", "transfer", "type2"])
    parser.add_argument("--config", help="Path to a declarative experiment TOML config")
    parser.add_argument("--completion-mode", choices=["fake", "live_ollama", "live_api", "configured"], default="fake")
    parser.add_argument("--selection-mode", choices=["scalar", "rank_survivor"], default="scalar")
    parser.add_argument("--seed", type=int, default=20260624)
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--summary-path", help="Path for machine-readable summary JSON; defaults to output-dir/summary.json")
    parser.add_argument("--dashboard-path", help="Optional path for a self-contained explanatory HTML dashboard")
    parser.add_argument("--ollama-endpoint", default=DEFAULT_OLLAMA_ENDPOINT)
    parser.add_argument("--ollama-timeout", type=int, default=DEFAULT_OLLAMA_TIMEOUT)
    parser.add_argument("--api-endpoint", default=DEFAULT_API_ENDPOINT)
    parser.add_argument("--api-timeout", type=int, default=DEFAULT_OLLAMA_TIMEOUT)
    parser.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    parser.add_argument("--model-tag")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    args = parser.parse_args()
    if args.completion_mode == "configured" and not args.config:
        parser.error("--completion-mode configured requires --config")
    endpoint = args.api_endpoint if args.completion_mode == "live_api" else args.ollama_endpoint
    timeout = args.api_timeout if args.completion_mode == "live_api" else args.ollama_timeout
    if args.config:
        summary = run_configured_smoke(
            args.config,
            completion_mode=args.completion_mode,
            summary_path=args.summary_path,
            dashboard_path=args.dashboard_path,
        )
    elif args.experiment == "transfer":
        summary = run_transfer_smoke(
            selection_mode=args.selection_mode,
            seed=args.seed,
            completion_mode=args.completion_mode,
            output_dir=args.output_dir,
            model_tag=args.model_tag,
            endpoint=endpoint,
            timeout=timeout,
            temperature=args.temperature,
            top_p=args.top_p,
            api_key_env=args.api_key_env,
            summary_path=args.summary_path,
            dashboard_path=args.dashboard_path,
        )
    elif args.experiment == "type2":
        summary = run_type2_smoke(
            seed=args.seed,
            completion_mode=args.completion_mode,
            output_dir=args.output_dir,
            model_tag=args.model_tag,
            endpoint=endpoint,
            timeout=timeout,
            temperature=args.temperature,
            top_p=args.top_p,
            api_key_env=args.api_key_env,
            summary_path=args.summary_path,
            dashboard_path=args.dashboard_path,
        )
    elif args.experiment in {"graph_coloring", "gpqa"}:
        summary = run_evolution_smoke(
            family=args.experiment,
            selection_mode=args.selection_mode,
            seed=args.seed,
            completion_mode=args.completion_mode,
            output_dir=args.output_dir,
            model_tag=args.model_tag,
            endpoint=endpoint,
            timeout=timeout,
            temperature=args.temperature,
            top_p=args.top_p,
            api_key_env=args.api_key_env,
            summary_path=args.summary_path,
            dashboard_path=args.dashboard_path,
        )
    else:
        parser.error("provide an experiment or --config")
    if args.dashboard_path:
        from evo_blackboard.analysis.report import write_html_report

        dashboard = write_html_report(summary["summary_path"], args.dashboard_path, trace_dir=Path(summary["summary_path"]).parent)
        print(f"dashboard_path: {dashboard}", file=sys.stderr)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
