from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - project requires Python 3.11+
    tomllib = None  # type: ignore[assignment]

from evo_blackboard.agents.local_model import (
    DEFAULT_API_ENDPOINT,
    DEFAULT_OLLAMA_ENDPOINT,
    DEFAULT_PARSER_VERSION,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_VERIFIER_VERSION,
    CompletionClient,
    manifest_for_recording,
    prompt_content_hash,
    runtime_provider_metadata,
)
from evo_blackboard.baselines.solo import (
    compare_baseline_conditions,
    run_solo_baseline,
)
from evo_blackboard.benchmarks.graph_coloring import (
    GraphColoringProblem,
    generate_graph_coloring_partition,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION,
)
from evo_blackboard.experiments.smoke import (
    _completion_fn_for,
    _prepare_client,
)
from evo_blackboard.experiments.status import RunStatusReporter
from evo_blackboard.genomes.contracts import (
    AgentConnectivityConfig,
    CompletionMode,
    Genome,
    RunTrace,
    Schedule,
    TwoAgentGraphColoringConfig,
    WorkerManifest,
)
from evo_blackboard.genomes.topology import make_genome, validate_genome
from evo_blackboard.metrics.tracing import compute_trace_metrics, write_trace
from evo_blackboard.orchestration.concurrency import RequestConcurrencyLimiter
from evo_blackboard.orchestration.synchronous import run_synchronous_problem


ConfiguredCompletionMode = Literal["fake", "live_ollama", "live_api", "configured"]


@dataclass(frozen=True)
class LoadedTwoAgentConfig:
    config: TwoAgentGraphColoringConfig
    config_path: Path
    input_prompt_path: Path
    input_prompt: str
    input_prompt_hash: str


def load_two_agent_config(path: str | Path) -> LoadedTwoAgentConfig:
    config_path = Path(path).resolve()
    if tomllib is None:
        raise RuntimeError("the two-agent runner requires Python 3.11 or newer")
    config = TwoAgentGraphColoringConfig.model_validate(
        tomllib.loads(config_path.read_text(encoding="utf-8"))
    )
    raw_prompt_path = Path(config.input_prompt_file)
    prompt_path = (
        raw_prompt_path
        if raw_prompt_path.is_absolute()
        else (config_path.parent / raw_prompt_path)
    ).resolve()
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("the configured input prompt file must not be empty")
    return LoadedTwoAgentConfig(
        config=config,
        config_path=config_path,
        input_prompt_path=prompt_path,
        input_prompt=prompt,
        input_prompt_hash=(
            "sha256:" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        ),
    )


def fixed_two_agent_genome(
    *,
    seed: int,
    prompt_version: str,
    context_policy: str = "full_history_v1",
    worker_count: int = 2,
    connectivity: AgentConnectivityConfig | None = None,
) -> Genome:
    node_ids = [f"worker_{i+1:03d}" for i in range(worker_count)]
    sequential_condition = context_policy in {
        "sequential_active_proposal_v10d_repair_v1",
        "sequential_active_proposal_v10e_single_action_v1",
    }
    sequential_label = (
        "v10e" if context_policy.endswith("v10e_single_action_v1") else "v10d"
    )
    v10f_condition = context_policy == "causal_frontier_multiparent_v10f_v1"
    v10g_condition = (
        context_policy == "causal_frontier_minimal_hybrid_v10g_v1"
    )
    v11_labels = {
        "causal_frontier_agent_organized_v11a_static_schema_v1": "v11a",
        "causal_frontier_agent_organized_v11b_parent_choice_v1": "v11b",
        "causal_frontier_agent_organized_v11c_branching_v1": "v11c",
        "causal_frontier_agent_organized_v11d_minimal_v1": "v11d",
    }
    v11_condition = context_policy in v11_labels
    frontier_condition = v10f_condition or v10g_condition or v11_condition
    active_connectivity = connectivity or AgentConnectivityConfig()
    edges = _connectivity_edges(node_ids, active_connectivity)
    if frontier_condition:
        unknown_edge_nodes = sorted(
            {
                endpoint
                for edge in edges
                for endpoint in edge
                if endpoint not in node_ids
            }
        )
        if unknown_edge_nodes:
            raise ValueError(
                "causal-frontier connectivity contains unknown workers: "
                f"{unknown_edge_nodes}"
            )
        reachable = _reachable_nodes(
            active_connectivity.initiator_node_id,
            edges,
        )
        unreachable = sorted(set(node_ids) - reachable)
        if unreachable:
            raise ValueError(
                "causal-frontier execution requires every worker to be "
                "reachable from the frontier "
                f"initiator; unreachable={unreachable}"
            )
    condition_label = (
        v11_labels[context_policy]
        if v11_condition
        else "v10g"
        if v10g_condition
        else "v10f"
        if v10f_condition
        else sequential_label
    )
    genome = make_genome(
        genome_id=(
            f"fixed_{worker_count}_agent_{active_connectivity.topology}_"
            f"causal_frontier_{condition_label}_v1"
            if frontier_condition
            else
            f"fixed_{worker_count}_agent_bidirectional_sequential_"
            f"{sequential_label}_v1"
            if sequential_condition
            else f"fixed_{worker_count}_agent_bidirectional_v1"
        ),
        node_ids=node_ids,
        edges=edges,
        seed=seed,
        node_count_bounds=(worker_count, worker_count),
        fixed_node_count=True,
        system_prompt_version=prompt_version,
        mutation_metadata={
            "operator": "none",
            "condition": (
                f"fixed_non_evolutionary_{worker_count}_agent_"
                f"{condition_label}_audit_v1"
                if sequential_condition or frontier_condition
                else f"fixed_non_evolutionary_{worker_count}_agent_audit_v1"
            ),
        },
    )
    genome = genome.model_copy(
        update={
            "read_permissions": (
                {
                    node_id: sorted(
                        set(genome.read_permissions[node_id])
                        | {"coordination_intent"}
                    )
                    for node_id in genome.node_ids
                }
                if v11_condition
                else genome.read_permissions
            ),
            "write_permissions": (
                {
                    node_id: sorted(
                        set(genome.write_permissions[node_id])
                        | {"coordination_intent"}
                    )
                    for node_id in genome.node_ids
                }
                if v11_condition
                else genome.write_permissions
            ),
            "aggregation_rules": {
                **genome.aggregation_rules,
                "worker_context_selection": context_policy,
                "checker_feedback": (
                    "exact_deterministic_result_for_selected_record"
                    if context_policy in {
                        "latest_other_proposal_with_checker_v1",
                        "latest_other_proposal_with_checker_noop_retry_v1",
                        "latest_other_proposal_with_checker_python_delta_retry_v1",
                        (
                            "latest_other_valid_proposal_python_delta_"
                            "nonworsening_retry_v1"
                        ),
                        (
                            "latest_other_valid_proposal_v9a_typed_"
                            "nonworsening_retry_v1"
                        ),
                        (
                            "latest_other_valid_proposal_v9b_moves_"
                            "nonworsening_retry_v1"
                        ),
                        "global_best_valid_proposal_v10a_novel_moves_v1",
                        "global_best_valid_proposal_v10b_parent_schema_v1",
                        "global_best_valid_proposal_v10c_hybrid_escalation_v1",
                        "sequential_active_proposal_v10d_repair_v1",
                        "sequential_active_proposal_v10e_single_action_v1",
                        "causal_frontier_multiparent_v10f_v1",
                        "causal_frontier_minimal_hybrid_v10g_v1",
                        *v11_labels,
                    }
                    else "not_attached"
                ),
                "execution_protocol": (
                    "causal_frontier_rounds"
                    if frontier_condition
                    else
                    "sequential_chain_rounds"
                    if sequential_condition
                    else "synchronous_rounds"
                ),
                "connectivity_topology": active_connectivity.topology,
                "frontier_initiator_node_id": (
                    active_connectivity.initiator_node_id
                ),
                "frontier_packet_policy": (
                    "latest_accepted_or_primary_pass_through_v1"
                    if frontier_condition
                    else "not_applicable"
                ),
                "agent_organized_ablation_arm": (
                    v11_labels.get(context_policy, "not_applicable")
                ),
            },
            "schedule": (
                Schedule(
                    execution_order=[[node_id] for node_id in node_ids],
                    activation_triggers={},
                )
                if sequential_condition
                else Schedule(
                    execution_order=[node_ids],
                    activation_triggers={
                        active_connectivity.initiator_node_id: (
                            "initial_causal_frontier"
                        )
                    },
                )
                if frontier_condition
                else genome.schedule
            ),
        },
        deep=True,
    )
    viability = validate_genome(genome)
    if not viability.is_viable:
        raise ValueError(f"fixed two-agent genome is invalid: {viability.reasons}")
    return genome


def _connectivity_edges(
    node_ids: list[str],
    connectivity: AgentConnectivityConfig,
) -> list[tuple[str, str]]:
    """Expand one declarative directed connectivity without hidden routing."""

    if connectivity.topology == "custom":
        return sorted(connectivity.edges)
    if connectivity.topology == "chain":
        return list(zip(node_ids, node_ids[1:]))
    if connectivity.topology == "cycle":
        return list(zip(node_ids, node_ids[1:] + node_ids[:1]))
    return [
        (source, target)
        for source in node_ids
        for target in node_ids
        if source != target
    ]


def _reachable_nodes(
    initiator_node_id: str,
    edges: list[tuple[str, str]],
) -> set[str]:
    adjacency: dict[str, set[str]] = {}
    for source, target in edges:
        adjacency.setdefault(source, set()).add(target)
    reachable: set[str] = set()
    pending = [initiator_node_id]
    while pending:
        node_id = pending.pop()
        if node_id in reachable:
            continue
        reachable.add(node_id)
        pending.extend(sorted(adjacency.get(node_id, set()), reverse=True))
    return reachable


def _task_prompt_version_for_context_policy(context_policy: str) -> str:
    if context_policy == "latest_other_proposal_with_checker_noop_retry_v1":
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION
    if (
        context_policy
        == "latest_other_proposal_with_checker_python_delta_retry_v1"
    ):
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION
    if (
        context_policy
        == "latest_other_valid_proposal_python_delta_nonworsening_retry_v1"
    ):
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION
    if (
        context_policy
        == "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1"
    ):
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION
    if (
        context_policy
        == "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1"
    ):
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION
    if context_policy == "global_best_valid_proposal_v10a_novel_moves_v1":
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION
    if context_policy == "global_best_valid_proposal_v10b_parent_schema_v1":
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION
    if context_policy == "global_best_valid_proposal_v10c_hybrid_escalation_v1":
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION
    if context_policy == "sequential_active_proposal_v10d_repair_v1":
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION
    if context_policy == "sequential_active_proposal_v10e_single_action_v1":
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION
    if context_policy == "causal_frontier_multiparent_v10f_v1":
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION
    if context_policy == "causal_frontier_minimal_hybrid_v10g_v1":
        return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION
    if context_policy == "causal_frontier_agent_organized_v11a_static_schema_v1":
        return GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION
    if context_policy == "causal_frontier_agent_organized_v11b_parent_choice_v1":
        return GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION
    if context_policy == "causal_frontier_agent_organized_v11c_branching_v1":
        return GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION
    if context_policy == "causal_frontier_agent_organized_v11d_minimal_v1":
        return GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION
    return GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION


def run_two_agent_graph_coloring(
    bundle_or_path: LoadedTwoAgentConfig | str | Path,
    *,
    completion_mode: ConfiguredCompletionMode = "fake",
    completion_fn: Callable[[str], str] | None = None,
    client: CompletionClient | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    bundle = (
        bundle_or_path
        if isinstance(bundle_or_path, LoadedTwoAgentConfig)
        else load_two_agent_config(bundle_or_path)
    )
    config = bundle.config
    task_prompt_version = _task_prompt_version_for_context_policy(
        config.context_policy
    )
    resolved_mode: CompletionMode = (
        ("live_api" if config.worker.backend == "api" else "live_ollama")
        if completion_mode == "configured"
        else completion_mode
    )
    manifest = _worker_manifest(config)
    active_client = _prepare_client(
        resolved_mode,
        manifest,
        client,
        completion_fn,
    )
    fake_completion = _completion_fn_for(resolved_mode, completion_fn)
    genome = fixed_two_agent_genome(
        seed=config.seed,
        prompt_version=manifest.prompt_version,
        context_policy=config.context_policy,
        worker_count=config.worker_count,
        connectivity=config.connectivity,
    )
    problems = generate_graph_coloring_partition(
        seed=config.benchmark.split_seed,
        count=config.benchmark.problem_count,
        split_label="held_out",
        generation_config=config.benchmark.graph_generator,
    )
    target_dir = Path(output_dir or config.output_dir)
    trace_dir = target_dir / "traces"
    baseline_dir = target_dir / "baseline"
    trace_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)

    reporter = RunStatusReporter(
        experiment_type=config.experiment_type,
        benchmark_family="graph_coloring",
        split="held_out",
        seed=config.seed,
        worker_count=config.worker_count,
        provider_metadata=runtime_provider_metadata(
            manifest,
            resolved_mode,
            token_budget=config.execution.max_tokens,
            availability_checked=resolved_mode != "fake",
        ),
        output_dir=target_dir,
        total_problem_count=2 * len(problems),
        summary_path=target_dir / "summary.json",
        population_size=None,
        generations=None,
        selection_mode=None,
    )
    reporter.start()
    request_limiter = RequestConcurrencyLimiter(manifest.concurrency_limit)
    traces: list[RunTrace] = []
    baseline_payloads: list[dict[str, Any]] = []
    audit_problems: list[dict[str, Any]] = []
    started = time.perf_counter()

    for index, problem in enumerate(problems):
        v11_arm = str(
            genome.aggregation_rules.get(
                "agent_organized_ablation_arm",
                "not_applicable",
            )
        )
        run_id = (
            f"{v11_arm}_agent_organized_{problem.problem_id}"
            if v11_arm != "not_applicable"
            else f"two_agent_audit_{problem.problem_id}"
        )
        trace = run_synchronous_problem(
            genome=genome,
            problem=problem,
            manifest=manifest,
            completion_fn=fake_completion,
            client=active_client,
            completion_mode=resolved_mode,
            run_id=run_id,
            max_rounds=config.execution.max_rounds,
            max_tokens=config.execution.max_tokens,
            execution_protocol=config.execution.protocol,
            transitive_visibility=config.execution.transitive_visibility,
            budget_prompt_estimator=config.execution.budget_prompt_estimator,
            worker_concurrency_limit=config.execution.worker_concurrency_limit,
            request_limiter=request_limiter,
            graph_coloring_task_prompt_version=(
                task_prompt_version
            ),
            graph_coloring_additional_instructions=bundle.input_prompt,
            continue_after_verified=config.continue_after_verified,
            no_change_retry_limit=config.no_change_retry_limit,
            same_parent_stall_exhaustion_limit=(
                config.same_parent_stall_exhaustion_limit
            ),
            terminate_on_stalled_parents=(
                config.terminate_on_stalled_parents
            ),
            restart_equal_conflict_min_hamming_distance=(
                config.restart_equal_conflict_min_hamming_distance
            ),
            temporary_regression_conflict_limit=(
                config.temporary_regression_conflict_limit
            ),
        )
        trace_path = trace_dir / f"{run_id}.json"
        write_trace(trace, trace_path)
        traces.append(trace)
        reporter.progress(
            "problem_completed",
            current_phase="two_agent_collective",
            completed_problem_count=index + 1,
            problem_id=problem.problem_id,
            run_id=run_id,
            last_completed_trace_path=trace_path,
            token_usage=trace.token_usage,
        )

        baseline_budget = (
            min(
                config.baseline.token_budget,
                int(trace.token_usage.get("total", 0)),
            )
            if config.baseline.matching_strategy == "concrete_consumed_target"
            else config.baseline.token_budget
        )
        baseline = run_solo_baseline(
            problem=problem,
            manifest=manifest,
            token_budget=baseline_budget,
            completion_fn=fake_completion,
            client=active_client,
            budget_prompt_estimator=config.execution.budget_prompt_estimator,
            request_limiter=request_limiter,
            graph_coloring_task_prompt_version=(
                task_prompt_version
            ),
            graph_coloring_additional_instructions=bundle.input_prompt,
            graph_coloring_temporary_regression_conflict_limit=(
                config.temporary_regression_conflict_limit
            ),
            graph_coloring_agent_action_max_moves=(
                None
                if config.context_policy
                == "causal_frontier_agent_organized_v11d_minimal_v1"
                else 4
                if config.context_policy.startswith(
                    "causal_frontier_agent_organized_v11"
                )
                else None
            ),
        )
        condition = compare_baseline_conditions(
            manifest,
            manifest,
            evolved_token_budget=baseline_budget,
            baseline_token_budget=baseline_budget,
            evolved_split_ids=[problem.problem_id],
            baseline_split_ids=[problem.problem_id],
            evolved_prompt_identity=trace.problem.task_prompt_content_hash or "",
            baseline_prompt_identity=trace.problem.task_prompt_content_hash or "",
        )
        baseline_payload = {
            **asdict(baseline),
            "problem_id": problem.problem_id,
            "matching_strategy": config.baseline.matching_strategy,
            "collective_tokens_used": int(trace.token_usage.get("total", 0)),
            "condition_comparison": asdict(condition),
        }
        baseline_path = baseline_dir / f"solo_{problem.problem_id}.json"
        baseline_path.write_text(
            json.dumps(baseline_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        baseline_payload["artifact_path"] = str(baseline_path)
        baseline_payloads.append(baseline_payload)
        reporter.progress(
            "problem_completed",
            current_phase="solo_baseline",
            completed_problem_count=len(problems) + index + 1,
            problem_id=problem.problem_id,
            run_id=f"solo_{problem.problem_id}",
            token_usage={
                "prompt": baseline.prompt_tokens,
                "completion": baseline.completion_tokens,
                "total": baseline.token_used,
            },
        )
        audit_problems.append(
            _problem_audit(
                problem,
                trace,
                trace_path=trace_path,
                baseline=baseline_payload,
            )
        )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    audit = {
        "audit_schema_version": "two_agent_graph_coloring_audit_v2",
        "experiment_type": config.experiment_type,
        "no_evolution": True,
        "worker_count": config.worker_count,
        "connectivity": config.connectivity.model_dump(mode="json"),
        "execution_protocol": config.execution.protocol,
        "task_prompt_version": task_prompt_version,
        "input_prompt": {
            "source_path": str(bundle.input_prompt_path),
            "content_hash": bundle.input_prompt_hash,
            "exact_text": bundle.input_prompt,
        },
        "problems": audit_problems,
    }
    audit_path = target_dir / "audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    audit_markdown_path = target_dir / "audit.md"
    audit_markdown_path.write_text(
        _render_audit_markdown(audit),
        encoding="utf-8",
    )

    exact_collective = sum(1 for trace in traces if trace.final_candidate)
    exact_solo = sum(1 for item in baseline_payloads if item["final_correct"])
    best_collective_scores = [
        max(
            (
                float(attempt["semantic_score"])
                for attempt in problem_audit["attempts"]
            ),
            default=0.0,
        )
        for problem_audit in audit_problems
    ]
    summary = {
        "experiment_type": config.experiment_type,
        "run_status": "completed",
        "no_evolution": True,
        "fixed_worker_count": config.worker_count,
        "fixed_topology": config.connectivity.topology,
        "connectivity": config.connectivity.model_dump(mode="json"),
        "fixed_schedule": config.execution.protocol,
        "seed": config.seed,
        "task_prompt_version": task_prompt_version,
        "completion_mode": resolved_mode,
        "worker_manifest": manifest_for_recording(manifest).model_dump(mode="json"),
        "provider_metadata": runtime_provider_metadata(
            manifest,
            resolved_mode,
            token_budget=config.execution.max_tokens,
            availability_checked=resolved_mode != "fake",
        ).model_dump(mode="json"),
        "genome": genome.model_dump(mode="json"),
        "execution": config.execution.model_dump(mode="json"),
        "context_policy": config.context_policy,
        "benchmark": config.benchmark.model_dump(mode="json"),
        "baseline": config.baseline.model_dump(mode="json"),
        "input_prompt": audit["input_prompt"],
        "problem_count": len(problems),
        "collective_exact_success_count": exact_collective,
        "collective_exact_accuracy": exact_collective / len(problems),
        "solo_exact_success_count": exact_solo,
        "solo_exact_accuracy": exact_solo / len(problems),
        "collective_best_semantic_score_mean": (
            sum(best_collective_scores) / len(best_collective_scores)
        ),
        "proposal_change_metrics": [
            problem_audit["proposal_change_metrics"]
            for problem_audit in audit_problems
        ],
        "trace_metrics": [compute_trace_metrics(trace) for trace in traces],
        "trace_paths": [
            str(trace_dir / f"{trace.run_id}.json") for trace in traces
        ],
        "baseline_results": baseline_payloads,
        "audit_json_path": str(audit_path),
        "audit_markdown_path": str(audit_markdown_path),
        "total_execution_time_ms": elapsed_ms,
        "interpretation": (
            "Exploratory fixed-topology diagnostic. Compare prompt variants as "
            "separate, hashed conditions; do not pool them."
        ),
    }
    summary_path = target_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    reporter.finish(
        summary_path=summary_path,
        trace_paths=[Path(path) for path in summary["trace_paths"]],
    )
    summary["run_info"] = reporter.run_info()
    summary["summary_path"] = str(summary_path)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def _worker_manifest(config: TwoAgentGraphColoringConfig) -> WorkerManifest:
    worker = config.worker
    endpoint = worker.endpoint or (
        DEFAULT_API_ENDPOINT if worker.backend == "api" else DEFAULT_OLLAMA_ENDPOINT
    )
    return WorkerManifest(
        backend=worker.backend,
        model_tag=worker.model_tag,
        temperature=worker.temperature,
        top_p=worker.top_p,
        concurrency_limit=worker.concurrency_limit,
        prompt_version=DEFAULT_PROMPT_VERSION,
        prompt_content_hash=prompt_content_hash(DEFAULT_PROMPT_VERSION),
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        seed=worker.seed,
        endpoint=endpoint,
        timeout=worker.timeout,
        num_predict=worker.num_predict,
        num_ctx=worker.num_ctx,
        max_call_attempts=worker.max_call_attempts,
        retry_backoff_seconds=worker.retry_backoff_seconds,
        structured_output_policy=worker.structured_output_policy,
        reasoning_effort=worker.reasoning_effort,
        api_key_env=(
            worker.api_key_env or "OPENROUTER_API_KEY"
            if worker.backend == "api"
            else None
        ),
    )


def _problem_audit(
    problem: GraphColoringProblem,
    trace: RunTrace,
    *,
    trace_path: Path,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    verification_by_id = {
        str(event.payload.get("record_id")): event.payload["verification_result"]
        for event in trace.events
        if event.event_type == "verification_completed"
        and isinstance(event.payload.get("verification_result"), dict)
    }
    records_by_id = {
        record.record_id: record
        for record in trace.records
    }
    completion_by_step = {
        (
            str(event.payload.get("node_id")),
            int(event.payload.get("step", -1)),
        ): event.payload
        for event in trace.events
        if event.event_type == "worker_call_completed"
    }
    attempts: list[dict[str, Any]] = []
    for record in sorted(
        (
            item
            for item in trace.records
            if item.creator_node_id in trace.genome.node_ids
            and item.artifact_type == "color_assignment"
        ),
        key=lambda item: (item.timestamp, item.record_id),
    ):
        verification = verification_by_id.get(record.record_id, {})
        details = verification.get("feedback_details", {})
        conflicts = (
            details.get("conflicts", [])
            if isinstance(details, dict)
            else []
        )
        conflicted_nodes = sorted(
            {
                str(node)
                for edge in conflicts
                if isinstance(edge, (list, tuple)) and len(edge) == 2
                for node in edge
            }
        )
        valid = bool(record.validation_state.get("is_syntactically_valid"))
        well_colored_count = (
            max(0, len(problem.nodes) - len(conflicted_nodes))
            if valid and isinstance(conflicts, list)
            else 0
        )
        call = completion_by_step.get(
            (record.creator_node_id, int(record.timestamp)),
            {},
        )
        parent_record = next(
            (
                records_by_id[parent_id]
                for parent_id in record.parent_ids
                if parent_id in records_by_id
                and records_by_id[parent_id].artifact_type
                == "color_assignment"
            ),
            None,
        )
        parent_verification = (
            verification_by_id.get(parent_record.record_id, {})
            if parent_record is not None
            else {}
        )
        parent_details = parent_verification.get("feedback_details", {})
        parent_conflicts = (
            parent_details.get("conflicts", [])
            if isinstance(parent_details, dict)
            else []
        )
        changes = record.content.get("changes")
        attempts.append(
            {
                "record_id": record.record_id,
                "step": int(record.timestamp),
                "round": int(call.get("round", 0)),
                "node_id": record.creator_node_id,
                "parent_record_ids": record.parent_ids,
                "primary_parent_record_id": (
                    parent_record.record_id if parent_record is not None else None
                ),
                "alternative_parent_record_ids": [
                    parent_id
                    for parent_id in record.parent_ids
                    if parent_id in records_by_id
                    and records_by_id[parent_id].artifact_type
                    == "color_assignment"
                    and (
                        parent_record is None
                        or parent_id != parent_record.record_id
                    )
                ],
                "coordination_record_ids": [
                    parent_id
                    for parent_id in record.parent_ids
                    if parent_id in records_by_id
                    and records_by_id[parent_id].artifact_type
                    == "coordination_intent"
                ],
                "changes": changes,
                "change_count": (
                    len(changes) if isinstance(changes, list) else None
                ),
                "parent_conflict_count": (
                    len(parent_conflicts)
                    if parent_record is not None
                    and isinstance(parent_conflicts, list)
                    else None
                ),
                "evidence_status": record.evidence_status.value,
                "syntactically_valid": valid,
                "validation_errors": record.validation_state.get("errors", []),
                "semantically_correct": bool(
                    verification.get("is_semantically_correct", False)
                ),
                "semantic_score": float(verification.get("score", 0.0)),
                "conflicts": conflicts,
                "conflict_count": len(conflicts) if isinstance(conflicts, list) else None,
                "conflicted_nodes": conflicted_nodes,
                "well_colored_node_count": well_colored_count,
                "well_colored_node_fraction": (
                    well_colored_count / len(problem.nodes)
                    if problem.nodes
                    else 0.0
                ),
                "work_log": record.content.get("work_log"),
                "message_to_agents": record.content.get("message_to_agents"),
                "colors": record.content.get("colors"),
                "raw_completion": call.get("raw_completion"),
                "prompt_tokens": call.get("prompt_tokens"),
                "completion_tokens": call.get("completion_tokens"),
            }
        )
    change_metrics = _proposal_change_metrics(trace, attempts)
    return {
        "problem_id": problem.problem_id,
        "node_count": len(problem.nodes),
        "edge_count": len(problem.edges),
        "trace_path": str(trace_path),
        "termination_reason": trace.termination_reason,
        "verified_solution_found": trace.final_candidate is not None,
        "collective_token_usage": trace.token_usage,
        "attempt_count": len(attempts),
        "attempts": attempts,
        "proposal_change_metrics": change_metrics,
        "baseline": baseline,
    }


def _proposal_change_metrics(
    trace: RunTrace,
    attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    evaluated = [
        event.payload
        for event in trace.events
        if event.event_type in {
            "proposal_rejected_before_publish",
            "proposal_change_evaluated",
        }
        and event.payload.get("parent_record_id") is not None
    ]
    non_identical = [
        payload
        for payload in evaluated
        if payload.get("is_identical_to_parent") is False
    ]
    accepted = [
        payload
        for payload in evaluated
        if payload.get("published_to_blackboard") is True
    ]
    change_counts = [
        int(payload["change_count"])
        for payload in accepted
        if isinstance(payload.get("change_count"), int)
    ]
    conflict_deltas = [
        int(payload["candidate_conflict_count"])
        - int(payload["parent_conflict_count"])
        for payload in accepted
        if isinstance(payload.get("candidate_conflict_count"), int)
        and isinstance(payload.get("parent_conflict_count"), int)
    ]
    seen_colorings: set[str] = set()
    recurrence_count = 0
    parented_attempt_count = 0
    for attempt in attempts:
        if not isinstance(attempt.get("colors"), dict):
            continue
        fingerprint = json.dumps(
            attempt["colors"],
            sort_keys=True,
            separators=(",", ":"),
        )
        if attempt.get("parent_record_ids"):
            parented_attempt_count += 1
            if fingerprint in seen_colorings:
                recurrence_count += 1
        seen_colorings.add(fingerprint)
    total = len(evaluated)
    return {
        "parented_proposal_count": total,
        "non_identical_proposal_count": len(non_identical),
        "non_identical_proposal_fraction": (
            len(non_identical) / total if total else None
        ),
        "rejected_no_change_count": sum(
            payload.get("status") == "REJECTED_NO_CHANGE"
            for payload in evaluated
        ),
        "rejected_invalid_changes_count": sum(
            payload.get("status") == "REJECTED_INVALID_CHANGES"
            for payload in evaluated
        ),
        "rejected_invalid_moves_count": sum(
            payload.get("status") == "REJECTED_INVALID_MOVES"
            for payload in evaluated
        ),
        "rejected_worse_than_parent_count": sum(
            payload.get("status") == "REJECTED_WORSE_THAN_PARENT"
            for payload in evaluated
        ),
        "rejected_required_change_missing_count": sum(
            payload.get("status") == "REJECTED_REQUIRED_CHANGE_MISSING"
            for payload in evaluated
        ),
        "rejected_already_seen_count": sum(
            payload.get("status") == "REJECTED_ALREADY_SEEN"
            for payload in evaluated
        ),
        "rejected_restart_distance_count": sum(
            payload.get("status")
            == "REJECTED_RESTART_INSUFFICIENT_DISTANCE"
            for payload in evaluated
        ),
        "proposal_retry_exhausted_count": sum(
            event.event_type == "proposal_retry_exhausted"
            for event in trace.events
        ),
        "same_parent_stall_update_count": sum(
            event.event_type == "same_parent_stall_updated"
            for event in trace.events
        ),
        "worker_call_suppressed_stall_count": sum(
            event.event_type == "worker_call_suppressed_stall"
            for event in trace.events
        ),
        "global_best_parent_selection_count": sum(
            event.event_type == "global_best_parent_selected"
            for event in trace.events
        ),
        "proposal_novelty_evaluation_count": sum(
            event.event_type == "proposal_novelty_evaluated"
            for event in trace.events
        ),
        "full_restart_attempt_count": sum(
            event.event_type == "proposal_novelty_evaluated"
            and event.payload.get("search_stage") == "full_restart"
            for event in trace.events
        ),
        "search_stage_counts": {
            stage: sum(
                event.event_type == "search_stage_selected"
                and event.payload.get("search_stage") == stage
                for event in trace.events
            )
            for stage in (
                "sparse_primary",
                "alternate_conflict_endpoint",
                "expanded_sparse",
                "full_restart",
            )
        },
        "accepted_changed_proposal_count": len(accepted),
        "average_changed_node_count": (
            sum(change_counts) / len(change_counts)
            if change_counts
            else None
        ),
        "conflict_delta_mean": (
            sum(conflict_deltas) / len(conflict_deltas)
            if conflict_deltas
            else None
        ),
        "improving_conflict_transition_count": sum(
            delta < 0 for delta in conflict_deltas
        ),
        "equal_conflict_transition_count": sum(
            delta == 0 for delta in conflict_deltas
        ),
        "worsening_conflict_transition_count": sum(
            delta > 0 for delta in conflict_deltas
        ),
        "published_parented_attempt_count": parented_attempt_count,
        "repeated_coloring_recurrence_count": recurrence_count,
        "repeated_coloring_recurrence_fraction": (
            recurrence_count / parented_attempt_count
            if parented_attempt_count
            else None
        ),
    }


def _render_audit_markdown(audit: dict[str, Any]) -> str:
    connectivity = audit.get("connectivity", {})
    lines = [
        "# Two-agent graph-coloring audit",
        "",
        f"- Input prompt hash: `{audit['input_prompt']['content_hash']}`",
        f"- Input prompt source: `{audit['input_prompt']['source_path']}`",
        "- Evolution: disabled",
        (
            f"- Fixed workers: {audit['worker_count']}, connectivity: "
            f"`{connectivity.get('topology', 'fully_connected')}`"
        ),
        "",
    ]
    for problem in audit["problems"]:
        lines.extend(
            [
                f"## {problem['problem_id']}",
                "",
                (
                    f"Verified: **{problem['verified_solution_found']}** · "
                    f"attempts: {problem['attempt_count']} · "
                    f"termination: `{problem['termination_reason']}`"
                ),
                "",
                (
                    "Proposal changes: "
                    f"`{json.dumps(problem['proposal_change_metrics'], sort_keys=True)}`"
                ),
                "",
            ]
        )
        for attempt in problem["attempts"]:
            lines.extend(
                [
                    (
                        f"### Round {attempt['round'] + 1}, "
                        f"{attempt['node_id']} (step {attempt['step']})"
                    ),
                    "",
                    (
                        f"Status: `{attempt['evidence_status']}` · "
                        f"edge score: {attempt['semantic_score']:.4f} · "
                        f"conflicts: {attempt['conflict_count']} · "
                        "conflict-free nodes: "
                        f"{attempt['well_colored_node_count']}/"
                        f"{problem['node_count']}"
                    ),
                    "",
                    "Work log:",
                    "",
                    attempt["work_log"] or "_No structured work log was parsed._",
                    "",
                    "Message to agents:",
                    "",
                    (
                        attempt["message_to_agents"]
                        or "_No structured message to agents was parsed._"
                    ),
                    "",
                    "Changes:",
                    "",
                    "```json",
                    json.dumps(attempt["changes"], indent=2, sort_keys=True),
                    "```",
                    "",
                    "Colors:",
                    "",
                    "```json",
                    json.dumps(attempt["colors"], indent=2, sort_keys=True),
                    "```",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def _validation_payload(bundle: LoadedTwoAgentConfig) -> dict[str, Any]:
    config = bundle.config
    return {
        "status": "validated_not_run",
        "experiment_type": config.experiment_type,
        "no_evolution": True,
        "fixed_worker_count": config.worker_count,
        "fixed_topology": config.connectivity.topology,
        "connectivity": config.connectivity.model_dump(mode="json"),
        "problem_count": config.benchmark.problem_count,
        "max_rounds": config.execution.max_rounds,
        "token_budget_per_problem": config.execution.max_tokens,
        "input_prompt_path": str(bundle.input_prompt_path),
        "input_prompt_hash": bundle.input_prompt_hash,
        "task_prompt_version": _task_prompt_version_for_context_policy(
            config.context_policy
        ),
        "configured_backend": config.worker.backend,
        "configured_model": config.worker.model_tag,
        "output_dir": config.output_dir,
        "context_policy": config.context_policy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate or run the fixed two-agent graph-coloring audit condition."
        )
    )
    parser.add_argument(
        "--config",
        default=(
            "evo_blackboard/configs/diagnostics/"
            "graph_coloring_two_agent_audit_ollama.toml"
        ),
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually call the configured provider; omission only validates.",
    )
    parser.add_argument(
        "--completion-mode",
        choices=["configured", "fake"],
        default="configured",
    )
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    bundle = load_two_agent_config(args.config)
    if not args.run:
        print(json.dumps(_validation_payload(bundle), indent=2, sort_keys=True))
        return
    summary = run_two_agent_graph_coloring(
        bundle,
        completion_mode=args.completion_mode,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
