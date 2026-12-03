from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

from evo_blackboard.agents.local_model import (
    CompletionClient,
    DEFAULT_PARSER_VERSION,
    DEFAULT_VERIFIER_VERSION,
    FixedWorker,
    client_from_manifest,
    estimate_prompt_tokens_for_budget,
    estimate_tokens,
    manifest_for_recording,
    prompt_content_hash,
    redact_client_config,
    redact_url,
    render_fixed_worker_prompt,
    runtime_provider_metadata,
)
from evo_blackboard.benchmarks.gpqa import GPQAQuestion, extract_gpqa_answer, validate_gpqa_answer, verify_gpqa_answer
from evo_blackboard.benchmarks.graph_coloring import (
    apply_color_moves,
    derive_color_changes,
    GraphColoringProblem,
    graph_coloring_structured_output_schema,
    parse_graph_coloring_candidate,
    validate_color_changes,
    validate_color_assignment,
    verify_color_assignment,
)
from evo_blackboard.benchmarks.open_ended import TYPE2_PARSER_VERSION, TYPE2_VERIFIER_VERSION, format_type2_visible_record, parse_type2_completion
from evo_blackboard.benchmarks.rendering import benchmark_prompt_identity, render_benchmark_prompt
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_TASK_PROMPT_VERSION,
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
from evo_blackboard.blackboard.store import BlackboardStore
from evo_blackboard.genomes.contracts import (
    BlackboardRecord,
    ConcurrencyRuntimeMetadata,
    EvidenceStatus,
    Genome,
    RunStatusSnapshot,
    RunTrace,
    SolverReport,
    TraceEvent,
    Type2Problem,
    WorkerManifest,
)
from evo_blackboard.orchestration.aggregation import aggregate_first_verified, aggregate_type2_resolution
from evo_blackboard.orchestration.concurrency import RequestConcurrencyLimiter
from evo_blackboard.orchestration.retry import (
    RETRY_POLICY_VERSION,
    WorkerCallOutcome as _WorkerCallOutcome,
    invoke_worker_call,
)


PARALLEL_BUDGET_RESERVATION_POLICY = "stable_wave_equal_share_v1"


@dataclass(frozen=True)
class _WorkerCallPlan:
    node_id: str
    prompt: str
    max_completion_tokens: int | None
    estimated_prompt_tokens: int
    reserved_completion_tokens: int | None
    response_format: str | dict[str, Any] | None = None


def _completion_reservations(
    prompt_estimates: list[int],
    *,
    remaining_tokens: int | None,
    configured_completion_limit: int | None,
) -> tuple[list[int | None], int]:
    """Reserve a stable prefix of one executor wave within the token ceiling."""

    if remaining_tokens is None:
        return [None for _ in prompt_estimates], len(prompt_estimates)

    admitted = 0
    minimum_reserved = 0
    for prompt_estimate in prompt_estimates:
        required = prompt_estimate + 1
        if minimum_reserved + required > remaining_tokens:
            break
        minimum_reserved += required
        admitted += 1
    if admitted == 0:
        return [], 0

    completion_pool = remaining_tokens - sum(prompt_estimates[:admitted])
    quotient, remainder = divmod(completion_pool, admitted)
    reservations: list[int | None] = []
    for index in range(admitted):
        allowance = quotient + (1 if index < remainder else 0)
        if configured_completion_limit is not None:
            allowance = min(allowance, configured_completion_limit)
        reservations.append(max(1, allowance))
    return reservations, admitted


def _invoke_worker_call(
    worker: FixedWorker,
    plan: _WorkerCallPlan,
    request_limiter: RequestConcurrencyLimiter,
) -> _WorkerCallOutcome:
    return invoke_worker_call(
        worker,
        node_id=plan.node_id,
        prompt=plan.prompt,
        max_completion_tokens=plan.max_completion_tokens,
        request_limiter=request_limiter,
        response_format=plan.response_format,
    )


def _execute_worker_wave(
    worker: FixedWorker,
    plans: list[_WorkerCallPlan],
    *,
    worker_concurrency_limit: int,
    request_limiter: RequestConcurrencyLimiter,
) -> list[_WorkerCallOutcome]:
    if worker_concurrency_limit <= 1 or len(plans) <= 1:
        return [
            _invoke_worker_call(worker, plan, request_limiter)
            for plan in plans
        ]
    with ThreadPoolExecutor(
        max_workers=min(worker_concurrency_limit, len(plans)),
        thread_name_prefix="evo_round_worker",
    ) as executor:
        # Futures are consumed in submission order. Physical completion order
        # therefore never affects trace, token, or blackboard ordering.
        futures = [
            executor.submit(_invoke_worker_call, worker, plan, request_limiter)
            for plan in plans
        ]
        return [future.result() for future in futures]


def _retry_failure_payloads(
    outcome: _WorkerCallOutcome,
    *,
    node_id: str,
    round_index: int,
    planned_step: int,
    run_start: float,
    manifest: WorkerManifest,
) -> list[dict[str, Any]]:
    return [
        {
            "node_id": node_id,
            "round": round_index,
            "step": planned_step,
            "attempt": failure.attempt,
            "max_attempts": manifest.max_call_attempts,
            "retry_policy_version": RETRY_POLICY_VERSION,
            "retry_scheduled": failure.attempt < manifest.max_call_attempts,
            "backoff_ms": failure.backoff_ms,
            "duration_ms": failure.duration_ms,
            "queue_wait_ms": failure.queue_wait_ms,
            "call_started_offset_ms": (
                failure.call_started_at - run_start
            ) * 1000.0,
            "call_finished_offset_ms": (
                failure.call_finished_at - run_start
            ) * 1000.0,
            "error_type": type(failure.error).__name__,
            "error": _safe_exception_text(failure.error, manifest),
        }
        for failure in outcome.failed_attempts
    ]


def _resolve_request_limiter(
    manifest: WorkerManifest,
    request_limiter: RequestConcurrencyLimiter | None,
) -> RequestConcurrencyLimiter:
    if request_limiter is None:
        return RequestConcurrencyLimiter(manifest.concurrency_limit)
    if request_limiter.limit != manifest.concurrency_limit:
        raise ValueError(
            "request limiter must match the recorded manifest concurrency_limit"
        )
    return request_limiter


def run_synchronous_problem(
    *,
    genome: Genome,
    problem: GPQAQuestion | GraphColoringProblem,
    manifest: WorkerManifest,
    completion_fn: Callable[[str], str] | None = None,
    client: CompletionClient | None = None,
    completion_mode: Literal["fake", "live_ollama", "live_api"] = "fake",
    run_id: str,
    max_rounds: int = 3,
    max_tokens: int | None = None,
    execution_protocol: Literal[
        "synchronous_rounds",
        "sequential_chain_rounds",
        "causal_frontier_rounds",
    ] = "synchronous_rounds",
    transitive_visibility: bool = False,
    budget_prompt_estimator: Literal[
        "legacy_whitespace",
        "conservative_bytes_v1",
    ] = "legacy_whitespace",
    worker_concurrency_limit: int = 1,
    request_limiter: RequestConcurrencyLimiter | None = None,
    graph_coloring_task_prompt_version: str = GRAPH_COLORING_TASK_PROMPT_VERSION,
    graph_coloring_additional_instructions: str = "",
    continue_after_verified: bool = False,
    no_change_retry_limit: int = 0,
    same_parent_stall_exhaustion_limit: int = 0,
    terminate_on_stalled_parents: bool = True,
    restart_equal_conflict_min_hamming_distance: int = 0,
    temporary_regression_conflict_limit: int = 0,
) -> RunTrace:
    if execution_protocol not in {
        "synchronous_rounds",
        "sequential_chain_rounds",
        "causal_frontier_rounds",
    }:
        raise ValueError(f"unsupported execution protocol: {execution_protocol!r}")
    if isinstance(worker_concurrency_limit, bool) or worker_concurrency_limit < 1:
        raise ValueError("worker_concurrency_limit must be a positive integer")
    if isinstance(no_change_retry_limit, bool) or no_change_retry_limit < 0:
        raise ValueError("no_change_retry_limit must be a non-negative integer")
    if (
        isinstance(same_parent_stall_exhaustion_limit, bool)
        or same_parent_stall_exhaustion_limit < 0
    ):
        raise ValueError(
            "same_parent_stall_exhaustion_limit must be a non-negative integer"
        )
    if not isinstance(terminate_on_stalled_parents, bool):
        raise ValueError("terminate_on_stalled_parents must be a boolean")
    if (
        isinstance(restart_equal_conflict_min_hamming_distance, bool)
        or restart_equal_conflict_min_hamming_distance < 0
    ):
        raise ValueError(
            "restart_equal_conflict_min_hamming_distance must be a "
            "non-negative integer"
        )
    if (
        isinstance(temporary_regression_conflict_limit, bool)
        or temporary_regression_conflict_limit < 0
    ):
        raise ValueError(
            "temporary_regression_conflict_limit must be a non-negative integer"
        )
    context_selection_rule = str(
        genome.aggregation_rules.get("worker_context_selection", "full_history_v1")
    )
    from evo_blackboard.orchestration.agent_organized import (
        is_agent_organized_policy,
        run_agent_organized_graph_coloring,
    )

    if is_agent_organized_policy(context_selection_rule):
        if not isinstance(problem, GraphColoringProblem):
            raise ValueError("V11 agent-organized policies require graph coloring")
        return run_agent_organized_graph_coloring(
            genome=genome,
            problem=problem,
            manifest=manifest,
            completion_fn=completion_fn,
            client=client,
            completion_mode=completion_mode,
            run_id=run_id,
            max_rounds=max_rounds,
            max_tokens=max_tokens,
            execution_protocol=execution_protocol,
            transitive_visibility=transitive_visibility,
            budget_prompt_estimator=budget_prompt_estimator,
            worker_concurrency_limit=worker_concurrency_limit,
            request_limiter=request_limiter,
            graph_coloring_additional_instructions=(
                graph_coloring_additional_instructions
            ),
            continue_after_verified=continue_after_verified,
            no_change_retry_limit=no_change_retry_limit,
            same_parent_stall_exhaustion_limit=(
                same_parent_stall_exhaustion_limit
            ),
            terminate_on_stalled_parents=terminate_on_stalled_parents,
            restart_equal_conflict_min_hamming_distance=(
                restart_equal_conflict_min_hamming_distance
            ),
            temporary_regression_conflict_limit=(
                temporary_regression_conflict_limit
            ),
        )
    start = time.perf_counter()
    _validate_worker_contract(
        genome,
        manifest,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
    )
    task_prompt_identity = benchmark_prompt_identity(
        problem,
        graph_coloring_prompt_version=graph_coloring_task_prompt_version,
        graph_coloring_additional_instructions=(
            graph_coloring_additional_instructions
        ),
    )
    base_spec = problem.to_problem_specification()
    recorded_raw_input = dict(base_spec.raw_input)
    if isinstance(problem, GraphColoringProblem):
        recorded_raw_input["additional_task_instructions"] = (
            graph_coloring_additional_instructions
        )
    spec = base_spec.model_copy(
        update={
            "task_prompt_version": task_prompt_identity.version,
            "task_prompt_content_hash": task_prompt_identity.content_hash,
            "raw_input": recorded_raw_input,
        }
    )
    store = BlackboardStore(genome, transitive_visibility=transitive_visibility)
    verification_results_by_record_id: dict[str, dict[str, Any]] = {}
    worker = FixedWorker(manifest, completion_fn=completion_fn, client=client)
    active_request_limiter = _resolve_request_limiter(manifest, request_limiter)
    client_config = redact_client_config(client.config_snapshot() if client is not None else client_from_manifest(manifest).config_snapshot())
    token_usage: dict[str, int] = {
        "prompt": 0,
        "completion": 0,
        "total": 0,
        "api_attempts": 0,
        "call_attempts": 0,
        "retry_attempts": 0,
        "calls_retried": 0,
        "calls_started": 0,
        "calls_completed": 0,
        "calls_failed": 0,
        "calls_skipped_budget": 0,
        "budget_overruns": 0,
    }
    all_token_counts_from_provider = True
    budget_compliant = True
    step = 0
    final_candidate = None
    artifact_type = "gpqa_answer" if spec.family == "gpqa" else "color_assignment"
    latest_other_proposal_with_checker = (
        context_selection_rule in {
            "latest_other_proposal_with_checker_v1",
            "latest_other_proposal_with_checker_noop_retry_v1",
            "latest_other_proposal_with_checker_python_delta_retry_v1",
            "latest_other_valid_proposal_python_delta_nonworsening_retry_v1",
            "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1",
            "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1",
            "global_best_valid_proposal_v10a_novel_moves_v1",
            "global_best_valid_proposal_v10b_parent_schema_v1",
            "global_best_valid_proposal_v10c_hybrid_escalation_v1",
            "sequential_active_proposal_v10d_repair_v1",
            "sequential_active_proposal_v10e_single_action_v1",
            "causal_frontier_multiparent_v10f_v1",
            "causal_frontier_minimal_hybrid_v10g_v1",
        }
    )
    reject_unchanged_parent = context_selection_rule in {
        "latest_other_proposal_with_checker_noop_retry_v1",
        "latest_other_proposal_with_checker_python_delta_retry_v1",
        "latest_other_valid_proposal_python_delta_nonworsening_retry_v1",
        "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1",
        "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1",
        "global_best_valid_proposal_v10a_novel_moves_v1",
        "global_best_valid_proposal_v10b_parent_schema_v1",
        "global_best_valid_proposal_v10c_hybrid_escalation_v1",
        "sequential_active_proposal_v10d_repair_v1",
        "sequential_active_proposal_v10e_single_action_v1",
        "causal_frontier_multiparent_v10f_v1",
        "causal_frontier_minimal_hybrid_v10g_v1",
    }
    python_derived_changes = context_selection_rule in {
        "latest_other_proposal_with_checker_python_delta_retry_v1",
        "latest_other_valid_proposal_python_delta_nonworsening_retry_v1",
        "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1",
        "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1",
        "global_best_valid_proposal_v10a_novel_moves_v1",
        "global_best_valid_proposal_v10b_parent_schema_v1",
        "global_best_valid_proposal_v10c_hybrid_escalation_v1",
        "sequential_active_proposal_v10d_repair_v1",
        "sequential_active_proposal_v10e_single_action_v1",
        "causal_frontier_multiparent_v10f_v1",
        "causal_frontier_minimal_hybrid_v10g_v1",
    }
    require_valid_coloring_parent = (
        context_selection_rule
        in {
            "latest_other_valid_proposal_python_delta_nonworsening_retry_v1",
            "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1",
            "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1",
            "global_best_valid_proposal_v10a_novel_moves_v1",
            "global_best_valid_proposal_v10b_parent_schema_v1",
            "global_best_valid_proposal_v10c_hybrid_escalation_v1",
            "sequential_active_proposal_v10d_repair_v1",
            "sequential_active_proposal_v10e_single_action_v1",
            "causal_frontier_multiparent_v10f_v1",
            "causal_frontier_minimal_hybrid_v10g_v1",
        }
    )
    reject_worse_than_parent = require_valid_coloring_parent
    v9a_policy = (
        context_selection_rule
        == "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1"
    )
    v9b_policy = (
        context_selection_rule
        == "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1"
    )
    v9_policy = v9a_policy or v9b_policy
    v10a_policy = (
        context_selection_rule
        == "global_best_valid_proposal_v10a_novel_moves_v1"
    )
    v10b_policy = (
        context_selection_rule
        == "global_best_valid_proposal_v10b_parent_schema_v1"
    )
    v10c_policy = (
        context_selection_rule
        == "global_best_valid_proposal_v10c_hybrid_escalation_v1"
    )
    v10d_policy = (
        context_selection_rule
        == "sequential_active_proposal_v10d_repair_v1"
    )
    v10e_policy = (
        context_selection_rule
        == "sequential_active_proposal_v10e_single_action_v1"
    )
    v10f_policy = (
        context_selection_rule == "causal_frontier_multiparent_v10f_v1"
    )
    v10g_policy = (
        context_selection_rule == "causal_frontier_minimal_hybrid_v10g_v1"
    )
    v10_hybrid_policy = (
        v10c_policy or v10d_policy or v10f_policy or v10g_policy
    )
    v10_policy = v10a_policy or v10b_policy or v10_hybrid_policy or v10e_policy
    typed_policy = v9_policy or v10_policy
    bounded_stall_policy = typed_policy
    global_best_policy = v10_policy and not (v10f_policy or v10g_policy)
    novelty_policy = v10_policy
    parent_aware_schema_policy = v10b_policy or v10_hybrid_policy
    compact_context_policy = v10_hybrid_policy or v10e_policy
    sequential_chain_policy = v10d_policy or v10e_policy
    causal_frontier_policy = v10f_policy or v10g_policy
    if sequential_chain_policy != (
        execution_protocol == "sequential_chain_rounds"
    ):
        raise ValueError(
            "sequential_chain_rounds and a V10D/V10E context policy must "
            "be configured together"
        )
    if causal_frontier_policy != (
        execution_protocol == "causal_frontier_rounds"
    ):
        raise ValueError(
            "causal_frontier_rounds and a V10F/V10G context policy must be "
            "configured together"
        )
    if sequential_chain_policy and worker_concurrency_limit != 1:
        raise ValueError("V10D/V10E require worker_concurrency_limit=1")
    if sequential_chain_policy and terminate_on_stalled_parents:
        raise ValueError(
            "V10D/V10E require terminate_on_stalled_parents=False"
        )
    if causal_frontier_policy and not transitive_visibility:
        raise ValueError(
            "V10F/V10G require transitive_visibility=True for audited "
            "pass-through routing"
        )
    if causal_frontier_policy and terminate_on_stalled_parents:
        raise ValueError(
            "V10F/V10G require terminate_on_stalled_parents=False"
        )
    if (
        causal_frontier_policy
        and worker_concurrency_limit != len(genome.node_ids)
    ):
        raise ValueError(
            "V10F/V10G require worker_concurrency_limit equal to worker count"
        )
    if causal_frontier_policy and manifest.concurrency_limit != len(
        genome.node_ids
    ):
        raise ValueError(
            "V10F/V10G require manifest concurrency_limit equal to worker count"
        )
    if reject_unchanged_parent and no_change_retry_limit < 1:
        raise ValueError(
            "no-op rejection context requires at least one same-round retry"
        )
    if not reject_unchanged_parent and no_change_retry_limit:
        raise ValueError(
            "no_change_retry_limit requires the no-op rejection context"
        )
    if bounded_stall_policy and same_parent_stall_exhaustion_limit < 1:
        raise ValueError(
            "bounded-stall context requires "
            "same_parent_stall_exhaustion_limit >= 1"
        )
    if not bounded_stall_policy and same_parent_stall_exhaustion_limit:
        raise ValueError(
            "same_parent_stall_exhaustion_limit requires a bounded-stall context"
        )
    if v10_hybrid_policy or v10e_policy:
        if same_parent_stall_exhaustion_limit != 4:
            raise ValueError(
                "V10C/V10D/V10E/V10F/V10G require "
                "same_parent_stall_exhaustion_limit=4"
            )
        if (
            v10_hybrid_policy
            and restart_equal_conflict_min_hamming_distance < 1
        ):
            raise ValueError(
                "V10C/V10D/V10F/V10G require a positive equal-conflict restart "
                "Hamming distance"
            )
        if v10e_policy and restart_equal_conflict_min_hamming_distance != 0:
            raise ValueError(
                "V10E single-action search does not use full-restart "
                "Hamming distance"
            )
    elif restart_equal_conflict_min_hamming_distance:
        raise ValueError(
            "restart_equal_conflict_min_hamming_distance requires "
            "V10C/V10D/V10F/V10G"
        )
    expected_structured_output_policy = (
        "graph_coloring_v9a_full_colors_v1"
        if v9a_policy
        else "graph_coloring_v9b_conditional_moves_v1"
        if v9b_policy
        else "graph_coloring_v10a_global_best_moves_v1"
        if v10a_policy
        else "graph_coloring_v10b_parent_aware_moves_v1"
        if v10b_policy
        else "graph_coloring_v10c_hybrid_escalation_v1"
        if v10c_policy
        else "graph_coloring_v10d_sequential_repair_v1"
        if v10d_policy
        else "graph_coloring_v10e_sequential_single_action_v1"
        if v10e_policy
        else "graph_coloring_v10f_causal_frontier_merge_v1"
        if v10f_policy
        else "graph_coloring_v10g_minimal_hybrid_v1"
        if v10g_policy
        else "none"
    )
    if manifest.structured_output_policy != expected_structured_output_policy:
        raise ValueError(
            "worker structured_output_policy does not match the genomic "
            f"context: expected {expected_structured_output_policy!r}"
        )
    if context_selection_rule not in {
        "full_history_v1",
        "latest_other_proposal_with_checker_v1",
        "latest_other_proposal_with_checker_noop_retry_v1",
        "latest_other_proposal_with_checker_python_delta_retry_v1",
        "latest_other_valid_proposal_python_delta_nonworsening_retry_v1",
        "latest_other_valid_proposal_v9a_typed_nonworsening_retry_v1",
        "latest_other_valid_proposal_v9b_moves_nonworsening_retry_v1",
        "global_best_valid_proposal_v10a_novel_moves_v1",
        "global_best_valid_proposal_v10b_parent_schema_v1",
        "global_best_valid_proposal_v10c_hybrid_escalation_v1",
        "sequential_active_proposal_v10d_repair_v1",
        "sequential_active_proposal_v10e_single_action_v1",
        "causal_frontier_multiparent_v10f_v1",
        "causal_frontier_minimal_hybrid_v10g_v1",
    }:
        raise ValueError(
            f"unsupported genomic worker context selection rule: "
            f"{context_selection_rule!r}"
        )
    sequential_node_ids = [
        group[0]
        for group in genome.schedule.execution_order
        if len(group) == 1
    ]
    if sequential_chain_policy and (
        len(sequential_node_ids) != len(genome.schedule.execution_order)
        or len(sequential_node_ids) != len(genome.node_ids)
        or set(sequential_node_ids) != set(genome.node_ids)
    ):
        raise ValueError(
            "V10D requires a singleton schedule containing every worker "
            "exactly once"
        )
    scheduled_frontier_nodes = [
        node_id
        for group in genome.schedule.execution_order
        for node_id in group
    ]
    if causal_frontier_policy and (
        len(scheduled_frontier_nodes) != len(genome.node_ids)
        or set(scheduled_frontier_nodes) != set(genome.node_ids)
    ):
        raise ValueError(
            "V10F/V10G require a schedule containing every worker exactly once"
        )
    round_limit = min(max_rounds, spec.max_steps)
    activation_limit = (
        round_limit * len(sequential_node_ids)
        if sequential_chain_policy
        else round_limit
    )
    budget_exhausted = False
    stalled_parent_termination = False
    frontier_exhausted = False
    sequential_active_parent_record_id: str | None = None
    frontier_initiator_node_id = str(
        genome.aggregation_rules.get(
            "frontier_initiator_node_id",
            genome.node_ids[0],
        )
    )
    if causal_frontier_policy and frontier_initiator_node_id not in genome.node_ids:
        raise ValueError(
            "V10F/V10G frontier initiator must be a configured worker"
        )
    frontier_inboxes: dict[str, dict[str, str | None]] = (
        {frontier_initiator_node_id: {}}
        if causal_frontier_policy
        else {}
    )
    frontier_consumed_record_ids: dict[str, set[str]] = {
        node_id: set() for node_id in genome.node_ids
    }
    last_self_validation_feedback: dict[str, dict[str, Any]] = {}
    same_parent_exhaustions: dict[tuple[str, str], int] = {}
    attempted_nodes_by_parent: dict[tuple[str, str], set[str]] = {}
    attempted_moves_by_parent: dict[
        tuple[str, str], set[tuple[str, int]]
    ] = {}
    seen_coloring_fingerprints: set[str] = set()
    _append_event(
        store,
        "concurrency_configured",
        {
            "execution_protocol": execution_protocol,
            "same_round_worker_limit": worker_concurrency_limit,
            "global_request_limit": active_request_limiter.limit,
            "concurrency_scope": "experiment_outbound_model_calls",
            "serial_disable_value": 1,
            "budget_reservation_policy": PARALLEL_BUDGET_RESERVATION_POLICY,
        },
    )
    _append_event(
        store,
        "retry_policy_configured",
        {
            "retry_policy_version": RETRY_POLICY_VERSION,
            "max_call_attempts": manifest.max_call_attempts,
            "retry_backoff_seconds": manifest.retry_backoff_seconds,
            "same_prompt_seed_and_completion_limit": True,
        },
    )
    _append_event(
        store,
        "context_selection_configured",
        {
            "latest_other_proposal_with_checker": (
                latest_other_proposal_with_checker
            ),
            "genomic_rule": context_selection_rule,
            "selection_order": (
                (
                    "active_chain_parent_then_global_best_bootstrap"
                    if sequential_chain_policy
                    else "minimum_conflicts_then_earliest_timestamp_then_record_id"
                )
                if global_best_policy
                else (
                    "minimum_conflicts_primary_then_maximum_hamming_"
                    "diverse_alternative"
                )
                if v10g_policy
                else "timestamp_then_record_id"
            ),
            "checker_feedback_policy": (
                "exact_deterministic_result_for_selected_record"
                if latest_other_proposal_with_checker
                else "not_attached"
            ),
            "reject_unchanged_parent": reject_unchanged_parent,
            "reject_worse_than_parent": reject_worse_than_parent,
            "parent_eligibility": (
                (
                    "active_chain_syntax_valid_coloring_with_global_best_"
                    "bootstrap_v1"
                    if sequential_chain_policy
                    else "global_syntax_valid_comparable_coloring_v1"
                )
                if global_best_policy
                else "latest_other_syntax_valid_comparable_coloring_v1"
                if require_valid_coloring_parent
                else "latest_other_record"
            ),
            "change_derivation": (
                "python_parent_candidate_diff_v1"
                if python_derived_changes
                else "model_declared_or_not_applicable"
            ),
            "no_change_retry_limit": no_change_retry_limit,
            "same_parent_stall_exhaustion_limit": (
                same_parent_stall_exhaustion_limit
            ),
            "terminate_on_stalled_parents": terminate_on_stalled_parents,
            "typed_visible_context": typed_policy,
            "compact_typed_visible_context": compact_context_policy,
            "same_worker_validation_feedback": typed_policy,
            "structured_output_policy": manifest.structured_output_policy,
            "parented_output_contract": (
                "python_applied_minimal_hybrid_moves_v1"
                if v10g_policy
                else "python_applied_single_action_v1"
                if v10e_policy
                else "python_applied_sparse_moves_v1"
                if v9b_policy or v10_policy
                else "complete_colors_v1"
            ),
            "global_best_parent": global_best_policy,
            "sequential_active_parent": sequential_chain_policy,
            "causal_frontier": causal_frontier_policy,
            "novelty_gate": (
                "sha256_complete_coloring_tabu_v1"
                if novelty_policy
                else "none"
            ),
            "parent_aware_schema": parent_aware_schema_policy,
            "restart_equal_conflict_min_hamming_distance": (
                restart_equal_conflict_min_hamming_distance
            ),
            "hybrid_escalation": (
                "single_single_multimove_full_restart_v1"
                if v10g_policy
                else "four_stage_sparse_to_full_restart_v1"
                if v10_hybrid_policy
                else "single_action_no_restart_v1"
                if v10e_policy
                else "none"
            ),
            "causal_context_record_limit": 2 if v10g_policy else None,
            "exact_attempted_move_exclusion": v10g_policy,
            "move_space_exhaustion_policy": (
                "promote_to_full_restart_v1" if v10g_policy else None
            ),
        },
    )
    for activation_index in range(activation_limit):
        if sequential_chain_policy:
            round_index = activation_index // len(sequential_node_ids)
            sequence_position = activation_index % len(sequential_node_ids)
            active_node_ids = [sequential_node_ids[sequence_position]]
            _append_event(
                store,
                "sequential_chain_activation_started",
                {
                    "round": round_index,
                    "activation_index": activation_index,
                    "sequence_position": sequence_position,
                    "node_id": active_node_ids[0],
                    "active_parent_record_id": (
                        sequential_active_parent_record_id
                    ),
                    "schedule": genome.schedule.execution_order,
                },
            )
            current_frontier_inboxes: dict[str, dict[str, str | None]] = {}
        elif causal_frontier_policy:
            if not frontier_inboxes:
                frontier_exhausted = True
                _append_event(
                    store,
                    "causal_frontier_exhausted",
                    {
                        "wave": activation_index,
                        "reason": "no_outgoing_route_packets",
                    },
                )
                break
            round_index = activation_index
            sequence_position = None
            current_frontier_inboxes = {
                node_id: dict(sorted(packets.items()))
                for node_id, packets in sorted(frontier_inboxes.items())
            }
            frontier_inboxes = {}
            active_node_ids = sorted(current_frontier_inboxes)
            _append_event(
                store,
                "causal_frontier_wave_started",
                {
                    "wave": round_index,
                    "active_node_ids": active_node_ids,
                    "incoming_packets": current_frontier_inboxes,
                    "snapshot_semantics": "committed_previous_wave_only",
                },
            )
        else:
            round_index = activation_index
            sequence_position = None
            active_node_ids = list(genome.node_ids)
            current_frontier_inboxes = {}
        # Synchronous workers read one committed round-start state. V10D has
        # one activation at a time and commits it before the next worker's
        # prompt is rendered.
        round_inputs: list[tuple[str, list[BlackboardRecord], str, int]] = []
        response_formats_by_call: dict[
            tuple[str, int],
            str | dict[str, Any] | None,
        ] = {}
        stall_keys_by_call: dict[tuple[str, int], tuple[str, str] | None] = {}
        proposal_modes_by_call: dict[
            tuple[str, int],
            Literal["full_colors", "moves"],
        ] = {}
        search_stages_by_call: dict[tuple[str, int], str] = {}
        move_bounds_by_call: dict[
            tuple[str, int],
            tuple[int, int | None],
        ] = {}
        required_nodes_by_call: dict[tuple[str, int], str | None] = {}
        frontier_primary_record_ids: dict[str, str | None] = {}
        frontier_accepted_record_ids: dict[str, str] = {}
        suppressed_workers_this_round = 0
        for node_id in active_node_ids:
            readable_records = store.worker_readable_records(
                node_id,
                read_policy="verified_and_labeled_proposals",
            )
            globally_routable_records = [
                record
                for record in store.records.values()
                if record.problem_id == spec.problem_id
                and record.artifact_type == artifact_type
            ]
            parent_eligible_records = (
                [
                    record
                    for record in (
                        globally_routable_records
                        if global_best_policy
                        else readable_records
                    )
                    if _is_syntax_valid_coloring_record(record)
                ]
                if require_valid_coloring_parent
                else readable_records
            )
            sequential_active_parent = next(
                (
                    record
                    for record in parent_eligible_records
                    if record.record_id
                    == sequential_active_parent_record_id
                ),
                None,
            )
            frontier_packets = current_frontier_inboxes.get(node_id, {})
            routed_packet_record_ids = {
                record_id
                for record_id in frontier_packets.values()
                if record_id is not None
            }
            already_consumed_record_ids = (
                routed_packet_record_ids
                & frontier_consumed_record_ids.get(node_id, set())
            )
            frontier_packet_record_ids = (
                routed_packet_record_ids - already_consumed_record_ids
            )
            if causal_frontier_policy:
                readable_by_id = {
                    record.record_id: record
                    for record in parent_eligible_records
                }
                unread_packet_records = [
                    readable_by_id[record_id]
                    for record_id in sorted(frontier_packet_record_ids)
                    if record_id in readable_by_id
                ]
                missing_packet_records = sorted(
                    frontier_packet_record_ids - set(readable_by_id)
                )
                if missing_packet_records:
                    raise ValueError(
                        "causal-frontier routed records are not readable under the "
                        f"configured visibility graph: {missing_packet_records}"
                    )
                frontier_consumed_record_ids[node_id].update(
                    frontier_packet_record_ids
                )
                own_incumbents = sorted(
                    (
                        record
                        for record in parent_eligible_records
                        if record.creator_node_id == node_id
                    ),
                    key=lambda record: (record.timestamp, record.record_id),
                )
                local_candidates_by_id = {
                    record.record_id: record
                    for record in unread_packet_records
                }
                if own_incumbents:
                    own_incumbent = own_incumbents[-1]
                    local_candidates_by_id.setdefault(
                        own_incumbent.record_id,
                        own_incumbent,
                    )
                local_candidates = list(local_candidates_by_id.values())
                visible_records = (
                    _select_v10g_causal_context(
                        local_candidates,
                        verification_results_by_record_id,
                    )
                    if v10g_policy
                    else _select_v10f_causal_context(
                        local_candidates,
                        verification_results_by_record_id,
                    )
                )
                primary_record_id = (
                    visible_records[0].record_id if visible_records else None
                )
                frontier_primary_record_ids[node_id] = primary_record_id
            elif (
                sequential_chain_policy
                and sequential_active_parent is not None
            ):
                visible_records = [sequential_active_parent]
            elif global_best_policy:
                visible_records = _global_best_coloring_proposal(
                    parent_eligible_records,
                    verification_results_by_record_id,
                )
            elif latest_other_proposal_with_checker:
                visible_records = _latest_other_proposal(
                    parent_eligible_records,
                    node_id=node_id,
                )
            else:
                visible_records = readable_records
            visible = [
                _format_verified_visible_record(
                    record,
                    checker_result=(
                        verification_results_by_record_id.get(record.record_id)
                        if latest_other_proposal_with_checker
                        else None
                    ),
                    typed_only=typed_policy,
                    compact=compact_context_policy,
                )
                for record in visible_records
            ]
            if causal_frontier_policy:
                for index, (record, projection) in enumerate(
                    zip(visible_records, visible, strict=True)
                ):
                    projection["aggregation_role"] = (
                        "PRIMARY_PARENT" if index == 0 else "ALTERNATIVE"
                    )
                    projection["routed_by_predecessor_node_ids"] = sorted(
                        source_node_id
                        for source_node_id, record_id in frontier_packets.items()
                        if record_id == record.record_id
                        and record_id in frontier_packet_record_ids
                    )
                    projection["is_own_incumbent"] = (
                        record.creator_node_id == node_id
                    )
            parent_record = visible_records[0] if visible_records else None
            parent_colors = (
                parent_record.content.get("colors")
                if parent_record is not None
                else None
            )
            parent_fingerprint = (
                _coloring_fingerprint(parent_colors)
                if isinstance(parent_colors, dict)
                else None
            )
            stall_key = (
                (node_id, parent_fingerprint)
                if parent_fingerprint is not None
                else None
            )
            exhaustion_count = (
                same_parent_exhaustions.get(stall_key, 0)
                if stall_key is not None
                else 0
            )
            if (
                v10g_policy
                and stall_key is not None
                and isinstance(problem, GraphColoringProblem)
                and isinstance(parent_colors, dict)
                and _v10g_move_space_exhausted(
                    parent_colors,
                    attempted_moves_by_parent.get(stall_key, set()),
                    color_count=problem.color_count,
                )
                and exhaustion_count < 3
            ):
                previous_exhaustion_count = exhaustion_count
                exhaustion_count = 3
                same_parent_exhaustions[stall_key] = exhaustion_count
                _append_event(
                    store,
                    "v10g_move_space_exhausted",
                    {
                        "node_id": node_id,
                        "round": round_index,
                        "parent_record_id": parent_record.record_id,
                        "parent_coloring_fingerprint": parent_fingerprint,
                        "attempted_move_count": len(
                            attempted_moves_by_parent.get(stall_key, set())
                        ),
                        "previous_exhaustion_count": (
                            previous_exhaustion_count
                        ),
                        "promoted_exhaustion_count": exhaustion_count,
                        "next_search_stage": "full_restart",
                        "policy": "promote_to_full_restart_v1",
                    },
                )
            search_stage, proposal_mode, move_min, move_max = (
                _v10g_search_contract(
                    has_parent=parent_record is not None,
                    exhaustion_count=exhaustion_count,
                )
                if v10g_policy
                else _v10e_search_contract(
                    has_parent=parent_record is not None,
                    exhaustion_count=exhaustion_count,
                )
                if v10e_policy
                else _v10c_search_contract(
                    node_id=node_id,
                    has_parent=parent_record is not None,
                    exhaustion_count=exhaustion_count,
                )
                if v10_hybrid_policy
                else (
                    (
                        "sparse_primary",
                        "moves",
                        1,
                        2 if v10_policy else None,
                    )
                    if (v10_policy or v9b_policy)
                    and parent_record is not None
                    else (
                        "initial",
                        "full_colors",
                        1,
                        None,
                    )
                )
            )
            parent_verification = (
                verification_results_by_record_id.get(
                    parent_record.record_id,
                    {},
                )
                if parent_record is not None
                else {}
            )
            parent_conflicts = parent_verification.get(
                "feedback_details",
                {},
            ).get("conflicts")
            excluded_change_nodes = (
                _fully_attempted_move_nodes(
                    parent_colors,
                    attempted_moves_by_parent.get(stall_key, set()),
                    color_count=problem.color_count,
                )
                if (
                    v10g_policy
                    and stall_key is not None
                    and isinstance(problem, GraphColoringProblem)
                    and isinstance(parent_colors, dict)
                )
                else attempted_nodes_by_parent.get(stall_key, set())
                if stall_key is not None
                else set()
            )
            required_change_node = (
                _select_required_change_node(
                    parent_conflicts,
                    parent_colors,
                    retry_index=0,
                    excluded_nodes=excluded_change_nodes,
                )
                if (
                    compact_context_policy
                    and search_stage == "alternate_conflict_endpoint"
                    and isinstance(parent_colors, dict)
                )
                else None
            )
            if (
                v10g_policy
                and required_change_node is not None
                and required_change_node in excluded_change_nodes
            ):
                required_change_node = None
            institutional_strategy = (
                _v10c_institutional_strategy(node_id)
                if compact_context_policy
                else None
            )
            if causal_frontier_policy:
                _append_event(
                    store,
                    "causal_frontier_context_selected",
                    {
                        "node_id": node_id,
                        "wave": round_index,
                        "incoming_packets": frontier_packets,
                        "routed_packet_record_ids": sorted(
                            routed_packet_record_ids
                        ),
                        "unread_packet_record_ids": sorted(
                            frontier_packet_record_ids
                        ),
                        "already_consumed_record_ids": sorted(
                            already_consumed_record_ids
                        ),
                        "selected_primary_record_id": (
                            parent_record.record_id
                            if parent_record is not None
                            else None
                        ),
                        "selected_alternative_record_ids": [
                            record.record_id for record in visible_records[1:]
                        ],
                        "own_incumbent_record_ids": [
                            record.record_id
                            for record in visible_records
                            if record.creator_node_id == node_id
                        ],
                        "selection_order": (
                            "minimum_conflicts_primary_then_maximum_hamming_"
                            "diverse_alternative"
                            if v10g_policy
                            else "minimum_conflicts_then_earliest_timestamp_"
                            "then_record_id"
                        ),
                        "selected_record_limit": 2 if v10g_policy else None,
                        "aggregation_rule": context_selection_rule,
                    },
                )
            if global_best_policy:
                _append_event(
                    store,
                    (
                        "sequential_active_parent_selected"
                        if sequential_chain_policy
                        else "global_best_parent_selected"
                    ),
                    {
                        "node_id": node_id,
                        "round": round_index,
                        "activation_index": activation_index,
                        "sequence_position": sequence_position,
                        "candidate_record_ids": [
                            record.record_id
                            for record in parent_eligible_records
                        ],
                        "selected_record_id": (
                            parent_record.record_id
                            if parent_record is not None
                            else None
                        ),
                        "selected_conflict_count": (
                            len(parent_conflicts)
                            if isinstance(parent_conflicts, list)
                            else None
                        ),
                        "selection_order": (
                            (
                                "active_chain_parent_then_global_best_"
                                "bootstrap"
                                if sequential_chain_policy
                                else "minimum_conflicts_then_earliest_"
                                "timestamp_then_record_id"
                            )
                        ),
                        "selection_source": (
                            "active_chain"
                            if sequential_active_parent is not None
                            else "global_best_bootstrap"
                            if sequential_chain_policy
                            else "global_best"
                        ),
                        "aggregation_rule": context_selection_rule,
                    },
                )
            if latest_other_proposal_with_checker:
                _append_event(
                    store,
                    "worker_context_selected",
                    {
                        "node_id": node_id,
                        "round": round_index,
                        "readable_record_ids": [
                            record.record_id for record in readable_records
                        ],
                        "parent_eligible_record_ids": [
                            record.record_id
                            for record in parent_eligible_records
                        ],
                        "selected_record_ids": [
                            record.record_id for record in visible_records
                        ],
                        "checker_results": {
                            record.record_id: verification_results_by_record_id.get(
                                record.record_id
                            )
                            for record in visible_records
                        },
                        "self_validation_feedback": (
                            last_self_validation_feedback.get(node_id)
                            if typed_policy
                            else None
                        ),
                        "typed_projection": typed_policy,
                        "compact_projection": compact_context_policy,
                        "search_stage": search_stage,
                        "proposal_mode": proposal_mode,
                        "move_min": move_min,
                        "move_max": move_max,
                        "required_change_node": required_change_node,
                        "excluded_attempted_moves": [
                            {"node": attempted_node, "new_color": attempted_color}
                            for attempted_node, attempted_color in sorted(
                                attempted_moves_by_parent.get(stall_key, set())
                                if stall_key is not None
                                else set()
                            )
                        ] if v10g_policy else [],
                        "institutional_strategy": institutional_strategy,
                    },
                )
            if compact_context_policy:
                _append_event(
                    store,
                    "search_stage_selected",
                    {
                        "node_id": node_id,
                        "round": round_index,
                        "parent_record_id": (
                            parent_record.record_id
                            if parent_record is not None
                            else None
                        ),
                        "exhaustion_count": exhaustion_count,
                        "search_stage": search_stage,
                        "proposal_mode": proposal_mode,
                        "move_min": move_min,
                        "move_max": move_max,
                        "required_change_node": required_change_node,
                        "excluded_attempted_moves": [
                            {"node": attempted_node, "new_color": attempted_color}
                            for attempted_node, attempted_color in sorted(
                                attempted_moves_by_parent.get(stall_key, set())
                                if stall_key is not None
                                else set()
                            )
                        ] if v10g_policy else [],
                        "institutional_strategy": institutional_strategy,
                    },
                )
            if (
                bounded_stall_policy
                and terminate_on_stalled_parents
                and stall_key is not None
                and same_parent_exhaustions.get(stall_key, 0)
                >= same_parent_stall_exhaustion_limit
            ):
                suppressed_workers_this_round += 1
                _append_event(
                    store,
                    "worker_call_suppressed_stall",
                    {
                        "node_id": node_id,
                        "round": round_index,
                        "parent_record_id": parent_record.record_id,
                        "parent_coloring_fingerprint": parent_fingerprint,
                        "exhaustion_count": same_parent_exhaustions[stall_key],
                        "exhaustion_limit": (
                            same_parent_stall_exhaustion_limit
                        ),
                        "reactivation_condition": "selected_parent_changes",
                    },
                )
                continue
            planned_step = step + len(round_inputs)
            prompt = _render_prompt(
                problem,
                visible,
                node_id=node_id,
                step=planned_step,
                prompt_version=manifest.prompt_version,
                graph_coloring_task_prompt_version=(
                    graph_coloring_task_prompt_version
                ),
                graph_coloring_additional_instructions=(
                    graph_coloring_additional_instructions
                ),
                graph_coloring_self_validation_feedback=(
                    last_self_validation_feedback.get(node_id)
                    if typed_policy
                    else None
                ),
                graph_coloring_proposal_mode=proposal_mode,
                graph_coloring_search_stage=search_stage,
                graph_coloring_move_min=move_min,
                graph_coloring_move_max=move_max,
                graph_coloring_institutional_strategy=(
                    institutional_strategy
                ),
                graph_coloring_restart_min_hamming_distance=(
                    restart_equal_conflict_min_hamming_distance
                ),
            )
            round_inputs.append((node_id, visible_records, prompt, planned_step))
            response_format = (
                graph_coloring_structured_output_schema(
                    problem,
                    mode=proposal_mode,
                    parent_colors=(
                        parent_colors
                        if isinstance(parent_colors, dict)
                        else None
                    ),
                    parent_aware=(
                        parent_aware_schema_policy
                        and proposal_mode == "moves"
                    ),
                    min_moves=move_min,
                    max_moves=move_max,
                    required_node=required_change_node,
                    excluded_moves=(
                        attempted_moves_by_parent.get(stall_key, set())
                        if v10g_policy and stall_key is not None
                        else None
                    ),
                    minimal_output=v10e_policy or v10g_policy,
                    single_action_output=(
                        (v10e_policy or v10g_policy)
                        and proposal_mode == "moves"
                        and move_min == 1
                        and move_max == 1
                    ),
                )
                if typed_policy and isinstance(problem, GraphColoringProblem)
                else None
            )
            response_formats_by_call[(node_id, planned_step)] = response_format
            stall_keys_by_call[(node_id, planned_step)] = stall_key
            proposal_modes_by_call[(node_id, planned_step)] = proposal_mode
            search_stages_by_call[(node_id, planned_step)] = search_stage
            move_bounds_by_call[(node_id, planned_step)] = (
                move_min,
                move_max,
            )
            required_nodes_by_call[(node_id, planned_step)] = (
                required_change_node
            )

        if (
            bounded_stall_policy
            and not round_inputs
            and suppressed_workers_this_round == len(genome.node_ids)
        ):
            stalled_parent_termination = True
            _append_event(
                store,
                "all_workers_suppressed_stall",
                {
                    "round": round_index,
                    "worker_count": len(genome.node_ids),
                    "termination_reason": "stalled_parents",
                },
            )

        pending: list[tuple[str, list[BlackboardRecord], Any, int]] = []
        calls_this_round = 0
        round_calls_started = token_usage["calls_started"]
        round_calls_completed = token_usage["calls_completed"]
        round_calls_failed = token_usage["calls_failed"]
        round_call_start = time.perf_counter()
        cursor = 0
        while cursor < len(round_inputs):
            wave_inputs = round_inputs[
                cursor : cursor + worker_concurrency_limit
            ]
            wave_size = len(wave_inputs)
            remaining = (
                None
                if max_tokens is None
                else max_tokens - token_usage["total"]
            )
            prompt_estimates = [
                _budget_prompt_estimate(prompt, budget_prompt_estimator)
                for _node_id, _visible_records, prompt, _planned_step in wave_inputs
            ]
            reservations, admitted = _completion_reservations(
                prompt_estimates,
                remaining_tokens=remaining,
                configured_completion_limit=manifest.num_predict,
            )
            if admitted < len(wave_inputs):
                budget_exhausted = True
                for skipped_index, (
                    node_id,
                    visible_records,
                    prompt,
                    planned_step,
                ) in enumerate(wave_inputs[admitted:], start=cursor + admitted):
                    prompt_estimate = _budget_prompt_estimate(
                        prompt,
                        budget_prompt_estimator,
                    )
                    token_usage["calls_skipped_budget"] += 1
                    _append_event(
                        store,
                        "worker_call_skipped_budget",
                        {
                            "node_id": node_id,
                            "round": round_index,
                            "step": planned_step,
                            "remaining_tokens": max(0, remaining or 0),
                            "estimated_prompt_tokens": prompt_estimate,
                            "visible_record_ids": [
                                record.record_id for record in visible_records
                            ],
                            "reservation_order": skipped_index,
                            "budget_reservation_policy": PARALLEL_BUDGET_RESERVATION_POLICY,
                        },
                    )
                wave_inputs = wave_inputs[:admitted]
                prompt_estimates = prompt_estimates[:admitted]
            if not wave_inputs:
                cursor += wave_size
                continue

            plans = [
                _WorkerCallPlan(
                    node_id=node_id,
                    prompt=prompt,
                    max_completion_tokens=reservations[index],
                    estimated_prompt_tokens=prompt_estimates[index],
                    reserved_completion_tokens=reservations[index],
                    response_format=response_formats_by_call.get(
                        (node_id, planned_step)
                    ),
                )
                for index, (node_id, _visible_records, prompt, planned_step) in enumerate(
                    wave_inputs
                )
            ]
            for plan, (_node_id, visible_records, _prompt, planned_step) in zip(
                plans, wave_inputs, strict=True
            ):
                _append_event(
                    store,
                    "worker_call_started",
                    {
                        "node_id": plan.node_id,
                        "round": round_index,
                        "step": planned_step,
                        "rendered_prompt": plan.prompt,
                        "visible_record_ids": [
                            record.record_id for record in visible_records
                        ],
                        "remaining_tokens": remaining,
                        "estimated_prompt_tokens": plan.estimated_prompt_tokens,
                        "reserved_completion_tokens": plan.reserved_completion_tokens,
                        "max_completion_tokens": plan.max_completion_tokens,
                        "response_format": plan.response_format,
                        "budget_reservation_policy": PARALLEL_BUDGET_RESERVATION_POLICY,
                    },
                )
                token_usage["calls_started"] += 1

            outcomes = _execute_worker_wave(
                worker,
                plans,
                worker_concurrency_limit=worker_concurrency_limit,
                request_limiter=active_request_limiter,
            )
            wave_over_budget = False
            for plan, outcome, (
                node_id,
                visible_records,
                _prompt,
                planned_step,
            ) in zip(plans, outcomes, wave_inputs, strict=True):
                token_usage["call_attempts"] += outcome.attempt_count
                token_usage["retry_attempts"] += max(
                    0, outcome.attempt_count - 1
                )
                if outcome.attempt_count > 1:
                    token_usage["calls_retried"] += 1
                retry_failures = _retry_failure_payloads(
                    outcome,
                    node_id=node_id,
                    round_index=round_index,
                    planned_step=planned_step,
                    run_start=start,
                    manifest=manifest,
                )
                failures_to_retry = (
                    retry_failures
                    if outcome.error is None
                    else retry_failures[:-1]
                )
                for retry_failure in failures_to_retry:
                    _append_event(store, "worker_call_retry", retry_failure)
                if outcome.error is not None:
                    if worker.completion_fn is None:
                        token_usage["api_attempts"] += outcome.attempt_count
                    token_usage["calls_failed"] += 1
                    final_failure = retry_failures[-1]
                    _append_event(
                        store,
                        "worker_call_failed",
                        {
                            **final_failure,
                            "node_id": node_id,
                            "round": round_index,
                            "step": planned_step,
                            "attempt_count": outcome.attempt_count,
                            "duration_ms": outcome.duration_ms,
                            "queue_wait_ms": outcome.queue_wait_ms,
                            "call_started_offset_ms": (
                                outcome.call_started_at - start
                            ) * 1000.0,
                            "call_finished_offset_ms": (
                                outcome.call_finished_at - start
                            ) * 1000.0,
                            "error_type": type(outcome.error).__name__,
                            "error": _safe_exception_text(outcome.error, manifest),
                        },
                    )
                    continue
                report = outcome.report
                if report is None:  # pragma: no cover - guarded by outcome contract
                    raise RuntimeError("worker outcome contained neither report nor error")
                token_usage["prompt"] += report.prompt_tokens
                token_usage["completion"] += report.completion_tokens
                token_usage["total"] = (
                    token_usage["prompt"] + token_usage["completion"]
                )
                if worker.completion_fn is None:
                    token_usage["api_attempts"] += len(outcome.failed_attempts)
                    token_usage["api_attempts"] += report.provider_token_usage.get(
                        "api_attempts", 1
                    )
                token_usage["calls_completed"] += 1
                all_token_counts_from_provider = (
                    all_token_counts_from_provider
                    and report.token_count_source == "provider"
                )
                over_budget = (
                    max_tokens is not None and token_usage["total"] > max_tokens
                )
                if over_budget:
                    token_usage["budget_overruns"] += 1
                    budget_compliant = False
                    budget_exhausted = True
                    wave_over_budget = True
                _append_event(
                    store,
                    "worker_call_completed",
                    {
                        "node_id": node_id,
                        "round": round_index,
                        "step": planned_step,
                        "duration_ms": outcome.duration_ms,
                        "queue_wait_ms": outcome.queue_wait_ms,
                        "call_started_offset_ms": (
                            outcome.call_started_at - start
                        ) * 1000.0,
                        "call_finished_offset_ms": (
                            outcome.call_finished_at - start
                        ) * 1000.0,
                        "rendered_prompt": report.rendered_prompt,
                        "raw_completion": report.raw_response,
                        "prompt_tokens": report.prompt_tokens,
                        "completion_tokens": report.completion_tokens,
                        "token_count_source": report.token_count_source,
                        "provider_token_usage": report.provider_token_usage,
                        "attempt_count": outcome.attempt_count,
                        "retry_count": max(0, outcome.attempt_count - 1),
                        "retry_policy_version": RETRY_POLICY_VERSION,
                        "reserved_prompt_tokens": plan.estimated_prompt_tokens,
                        "reserved_completion_tokens": plan.reserved_completion_tokens,
                        "response_format": plan.response_format,
                        "over_budget": over_budget,
                    },
                )
                calls_this_round += 1
                step = max(step, planned_step + 1)
                if not over_budget:
                    pending.append(
                        (node_id, visible_records, report, planned_step)
                    )
            cursor += wave_size
            if wave_over_budget:
                break

        for node_id, visible_records, report, record_step in pending:
            proposal_retry_index = 0
            initial_record_step = record_step
            base_rendered_prompt = report.rendered_prompt or ""
            response_format = response_formats_by_call.get(
                (node_id, initial_record_step)
            )
            stall_key = stall_keys_by_call.get((node_id, initial_record_step))
            proposal_mode = proposal_modes_by_call.get(
                (node_id, initial_record_step),
                "full_colors",
            )
            search_stage = search_stages_by_call.get(
                (node_id, initial_record_step),
                "initial",
            )
            move_min, move_max = move_bounds_by_call.get(
                (node_id, initial_record_step),
                (1, None),
            )
            retry_exhausted = False
            required_change_node = required_nodes_by_call.get(
                (node_id, initial_record_step)
            )
            parent_record = visible_records[0] if visible_records else None
            parent_colors = (
                parent_record.content.get("colors")
                if parent_record is not None
                else None
            )
            while True:
                content, validation, verification = _parse_validate_verify(
                    problem,
                    report.raw_response,
                    graph_coloring_task_prompt_version=(
                        graph_coloring_task_prompt_version
                    ),
                    parent_colors=(
                        parent_colors
                        if isinstance(parent_colors, dict)
                        else None
                    ),
                    proposal_mode=proposal_mode,
                    move_min=move_min,
                    move_max=move_max,
                )
                if (
                    python_derived_changes
                    and isinstance(content.get("colors"), dict)
                ):
                    content["changes"] = derive_color_changes(
                        parent_colors,
                        content["colors"],
                    )
                change_validation = (
                    validate_color_changes(
                        parent_colors,
                        content.get("colors"),
                        content.get("changes"),
                    )
                    if reject_unchanged_parent
                    and validation.is_syntactically_valid
                    else None
                )
                unchanged_parent = (
                    isinstance(parent_colors, dict)
                    and content.get("colors") == parent_colors
                )
                rejected_change_contract = (
                    change_validation is not None
                    and not change_validation.is_syntactically_valid
                )
                rejected_parented_moves = (
                    (v9b_policy or v10_policy)
                    and isinstance(parent_colors, dict)
                    and content.get("validation_error_code")
                    == "INVALID_PARENTED_MOVES"
                )
                parent_verification = (
                    verification_results_by_record_id.get(
                        parent_record.record_id,
                        {},
                    )
                    if parent_record is not None
                    else {}
                )
                parent_conflicts = parent_verification.get(
                    "feedback_details",
                    {},
                ).get("conflicts")
                candidate_conflicts = verification.feedback_details.get(
                    "conflicts"
                )
                comparable_conflict_counts = (
                    isinstance(parent_conflicts, list)
                    and isinstance(candidate_conflicts, list)
                )
                rejected_worse_parent = (
                    reject_worse_than_parent
                    and validation.is_syntactically_valid
                    and parent_record is not None
                    and isinstance(parent_colors, dict)
                    and change_validation is not None
                    and change_validation.is_syntactically_valid
                    and comparable_conflict_counts
                    and len(candidate_conflicts) > len(parent_conflicts)
                )
                rejected_required_change = (
                    typed_policy
                    and required_change_node is not None
                    and validation.is_syntactically_valid
                    and isinstance(parent_colors, dict)
                    and content.get("colors", {}).get(required_change_node)
                    == parent_colors.get(required_change_node)
                )
                candidate_fingerprint = (
                    _coloring_fingerprint(content["colors"])
                    if (
                        validation.is_syntactically_valid
                        and isinstance(content.get("colors"), dict)
                    )
                    else None
                )
                seen_before = (
                    candidate_fingerprint in seen_coloring_fingerprints
                    if candidate_fingerprint is not None
                    else False
                )
                rejected_seen_coloring = (
                    novelty_policy
                    and parent_record is not None
                    and seen_before
                )
                restart_hamming_distance = (
                    _coloring_hamming_distance(
                        parent_colors,
                        content.get("colors"),
                    )
                    if (
                        v10_hybrid_policy
                        and search_stage == "full_restart"
                        and isinstance(parent_colors, dict)
                        and isinstance(content.get("colors"), dict)
                    )
                    else None
                )
                rejected_restart_distance = (
                    v10_hybrid_policy
                    and search_stage == "full_restart"
                    and validation.is_syntactically_valid
                    and comparable_conflict_counts
                    and len(candidate_conflicts) == len(parent_conflicts)
                    and isinstance(restart_hamming_distance, int)
                    and restart_hamming_distance
                    < restart_equal_conflict_min_hamming_distance
                )
                if novelty_policy and candidate_fingerprint is not None:
                    _append_event(
                        store,
                        "proposal_novelty_evaluated",
                        {
                            "node_id": node_id,
                            "round": round_index,
                            "step": record_step,
                            "parent_record_id": (
                                parent_record.record_id
                                if parent_record is not None
                                else None
                            ),
                            "coloring_fingerprint": candidate_fingerprint,
                            "seen_before": seen_before,
                            "seen_count_before": len(
                                seen_coloring_fingerprints
                            ),
                            "search_stage": search_stage,
                            "restart_hamming_distance": (
                                restart_hamming_distance
                            ),
                        },
                    )
                    seen_coloring_fingerprints.add(candidate_fingerprint)
                if (
                    v10_policy
                    and stall_key is not None
                    and isinstance(content.get("changes"), list)
                ):
                    attempted_nodes_by_parent.setdefault(
                        stall_key,
                        set(),
                    ).update(
                        change["node"]
                        for change in content["changes"]
                        if isinstance(change, dict)
                        and isinstance(change.get("node"), str)
                    )
                    if v10g_policy:
                        attempted_moves_by_parent.setdefault(
                            stall_key,
                            set(),
                        ).update(
                            (change["node"], change["new_color"])
                            for change in content["changes"]
                            if isinstance(change, dict)
                            and isinstance(change.get("node"), str)
                            and type(change.get("new_color")) is int
                        )
                rejected_proposal = (
                    reject_unchanged_parent
                    and (unchanged_parent or rejected_change_contract)
                ) or (
                    rejected_parented_moves
                    or rejected_worse_parent
                    or rejected_required_change
                    or rejected_seen_coloring
                    or rejected_restart_distance
                )
                if rejected_proposal:
                    if unchanged_parent:
                        rejection_status = "REJECTED_NO_CHANGE"
                        rejection_errors = [
                            "candidate colors are identical to the parent"
                        ]
                    elif rejected_change_contract:
                        rejection_status = "REJECTED_INVALID_CHANGES"
                        rejection_errors = list(change_validation.errors)
                    elif rejected_parented_moves:
                        rejection_status = "REJECTED_INVALID_MOVES"
                        rejection_errors = list(validation.errors)
                    elif rejected_required_change:
                        rejection_status = "REJECTED_REQUIRED_CHANGE_MISSING"
                        rejection_errors = [
                            "candidate did not change the required retry node "
                            f"{required_change_node!r}"
                        ]
                    elif rejected_seen_coloring:
                        rejection_status = "REJECTED_ALREADY_SEEN"
                        rejection_errors = [
                            "candidate coloring fingerprint has already "
                            "appeared in this run"
                        ]
                    elif rejected_restart_distance:
                        rejection_status = (
                            "REJECTED_RESTART_INSUFFICIENT_DISTANCE"
                        )
                        rejection_errors = [
                            "equal-conflict restart Hamming distance is below "
                            "the configured minimum: "
                            f"{restart_hamming_distance} < "
                            f"{restart_equal_conflict_min_hamming_distance}"
                        ]
                    else:
                        rejection_status = "REJECTED_WORSE_THAN_PARENT"
                        rejection_errors = [
                            "candidate conflict count exceeds the parent: "
                            f"{len(candidate_conflicts)} > "
                            f"{len(parent_conflicts)}"
                        ]
                    _append_event(
                        store,
                        "proposal_rejected_before_publish",
                        {
                            "status": rejection_status,
                            "node_id": node_id,
                            "round": round_index,
                            "step": record_step,
                            "retry_index": proposal_retry_index,
                            "parent_record_id": (
                                parent_record.record_id
                                if parent_record is not None
                                else None
                            ),
                            "errors": rejection_errors,
                            "is_identical_to_parent": unchanged_parent,
                            "required_change_node": required_change_node,
                            "search_stage": search_stage,
                            "proposal_mode": proposal_mode,
                            "coloring_fingerprint": candidate_fingerprint,
                            "seen_before": seen_before,
                            "restart_hamming_distance": (
                                restart_hamming_distance
                            ),
                            "change_count": len(content.get("changes", [])),
                            "changes": content.get("changes"),
                            "colors": content.get("colors"),
                            "parent_conflict_count": (
                                len(parent_conflicts)
                                if isinstance(parent_conflicts, list)
                                else None
                            ),
                            "candidate_conflict_count": (
                                len(candidate_conflicts)
                                if isinstance(candidate_conflicts, list)
                                else None
                            ),
                            "raw_completion": report.raw_response,
                            "published_to_blackboard": False,
                        },
                    )
                    if proposal_retry_index >= no_change_retry_limit:
                        retry_exhausted = True
                        _append_event(
                            store,
                            "proposal_retry_exhausted",
                            {
                                "status": rejection_status,
                                "node_id": node_id,
                                "round": round_index,
                                "step": record_step,
                                "retry_limit": no_change_retry_limit,
                                "parent_coloring_fingerprint": (
                                    stall_key[1]
                                    if stall_key is not None
                                    else None
                                ),
                                "published_to_blackboard": False,
                            },
                        )
                        break

                    if (
                        v10g_policy
                        and stall_key is not None
                        and isinstance(problem, GraphColoringProblem)
                        and isinstance(parent_colors, dict)
                        and _v10g_move_space_exhausted(
                            parent_colors,
                            attempted_moves_by_parent.get(stall_key, set()),
                            color_count=problem.color_count,
                        )
                    ):
                        retry_exhausted = True
                        rejection_status = "REJECTED_MOVE_SPACE_EXHAUSTED"
                        rejection_errors = [
                            "all legal recolorings for the selected parent "
                            "have already been attempted; the next activation "
                            "will use a full restart"
                        ]
                        _append_event(
                            store,
                            "proposal_retry_exhausted",
                            {
                                "status": rejection_status,
                                "node_id": node_id,
                                "round": round_index,
                                "step": record_step,
                                "retry_limit": no_change_retry_limit,
                                "parent_coloring_fingerprint": stall_key[1],
                                "attempted_move_count": len(
                                    attempted_moves_by_parent.get(
                                        stall_key,
                                        set(),
                                    )
                                ),
                                "next_search_stage": "full_restart",
                                "policy": "promote_to_full_restart_v1",
                                "published_to_blackboard": False,
                            },
                        )
                        break

                    retry_step = step
                    step += 1
                    if typed_policy and isinstance(parent_colors, dict):
                        excluded_retry_nodes = (
                            _fully_attempted_move_nodes(
                                parent_colors,
                                attempted_moves_by_parent.get(
                                    stall_key,
                                    set(),
                                ),
                                color_count=problem.color_count,
                            )
                            if (
                                v10g_policy
                                and stall_key is not None
                                and isinstance(problem, GraphColoringProblem)
                            )
                            else attempted_nodes_by_parent.get(
                                stall_key,
                                set(),
                            )
                            if v10_policy and stall_key is not None
                            else set()
                        )
                        required_change_node = _select_required_change_node(
                            parent_conflicts,
                            parent_colors,
                            retry_index=proposal_retry_index,
                            excluded_nodes=excluded_retry_nodes,
                        )
                        if required_change_node in excluded_retry_nodes:
                            required_change_node = None
                    required_change_instruction = ""
                    if (
                        required_change_node is not None
                        and isinstance(problem, GraphColoringProblem)
                        and isinstance(parent_colors, dict)
                    ):
                        alias = _graph_coloring_alias(
                            problem,
                            required_change_node,
                        )
                        parent_color = parent_colors[required_change_node]
                        required_change_instruction = (
                            "\nREQUIRED CHANGE:\n"
                            f'The parent assigns color {parent_color} to "{alias}".\n'
                            + (
                                f'move.node must be "{alias}" with a '
                                f"new_color different from {parent_color}."
                                if (
                                    (v10e_policy or v10g_policy)
                                    and move_min == 1
                                    and move_max == 1
                                )
                                else (
                                    f'moves must include "{alias}" with a '
                                    f"new_color different from {parent_color}."
                                )
                                if proposal_mode == "moves"
                                else f'colors["{alias}"] must not equal '
                                f"{parent_color}."
                            )
                            + "\nPython will reject this retry if the required "
                            "node is unchanged.\n"
                        )
                    retry_instruction = (
                        (
                            "Return exactly one-key JSON with move. move must "
                            "contain exactly node and new_color. Do not return "
                            "colors, a moves array, reasoning, work_log, or "
                            "message_to_agents. Deterministic Python applies "
                            "the single move and checks the resulting conflict "
                            "count."
                        )
                        if (
                            (v10e_policy or v10g_policy)
                            and proposal_mode == "moves"
                            and move_min == 1
                            and move_max == 1
                        )
                        else (
                            "Return exactly one-key JSON with moves. moves "
                            "must contain only objects with exactly node and "
                            "new_color. Do not return colors, reasoning, "
                            "work_log, or message_to_agents. Deterministic "
                            "Python applies the bounded moves and checks the "
                            "resulting conflict count."
                        )
                        if v10g_policy and proposal_mode == "moves"
                        else (
                            "Return exactly one-key JSON with a complete "
                            "colors object. Do not return reasoning, work_log, "
                            "message_to_agents, moves, or changes."
                        )
                        if v10e_policy or v10g_policy
                        else (
                            "Return exactly the parented three-key JSON with "
                            "work_log, message_to_agents, and a non-empty moves "
                            "array. Do not return colors or old_color. "
                            "Deterministic Python applies the moves and checks "
                            "the resulting conflict count."
                        )
                        if proposal_mode == "moves"
                        else (
                            "Return exactly the three-key JSON with work_log, "
                            "message_to_agents, and a complete colors object. "
                            "Do not return changes. Deterministic Python derives "
                            "the delta and checks the conflict count."
                        )
                        if typed_policy
                        else (
                            "Change at least one parent color, and submit no "
                            "more conflicts than the visible parent. Return "
                            "exactly the required three-key JSON. "
                            "Deterministic Python will derive `changes` and "
                            "compare conflict counts."
                        )
                        if reject_worse_than_parent
                        else (
                            "Change at least one parent color and return "
                            "exactly the required three-key JSON. "
                            "Deterministic Python will derive `changes` from "
                            "the parent and submitted `colors`."
                        )
                        if python_derived_changes
                        else (
                            "Change at least one parent color and make "
                            "`changes` exactly match every actual color "
                            "difference."
                        )
                    )
                    retry_prompt = (
                        f"{base_rendered_prompt}\n\n"
                        "Deterministic proposal rejection "
                        "(this is retry feedback, not blackboard content):\n"
                        f"Status: {rejection_status}\n"
                        f"Errors: {json.dumps(rejection_errors, sort_keys=True)}\n"
                        "Retry now against the same visible parent. Return the "
                        f"required strict JSON. {retry_instruction}"
                        f"{required_change_instruction}\n"
                        "FINAL OUTPUT CHECK: Generate a fresh JSON object. Do "
                        "not copy text or the complete parent object. Output no "
                        "Markdown, code fences, placeholders, or extra text.\n"
                        "No copy text from the visible record. Generate a new "
                        "JSON object."
                    )
                    if (
                        typed_policy
                        and isinstance(problem, GraphColoringProblem)
                    ):
                        response_format = (
                            graph_coloring_structured_output_schema(
                                problem,
                                mode=proposal_mode,
                                parent_colors=(
                                    parent_colors
                                    if isinstance(parent_colors, dict)
                                    else None
                                ),
                                parent_aware=(
                                    parent_aware_schema_policy
                                    and proposal_mode == "moves"
                                ),
                                min_moves=move_min,
                                max_moves=move_max,
                                required_node=required_change_node,
                                excluded_moves=(
                                    attempted_moves_by_parent.get(
                                        stall_key,
                                        set(),
                                    )
                                    if v10g_policy and stall_key is not None
                                    else None
                                ),
                                minimal_output=v10e_policy or v10g_policy,
                                single_action_output=(
                                    (v10e_policy or v10g_policy)
                                    and proposal_mode == "moves"
                                    and move_min == 1
                                    and move_max == 1
                                ),
                            )
                        )
                    remaining = (
                        None
                        if max_tokens is None
                        else max_tokens - token_usage["total"]
                    )
                    prompt_estimate = _budget_prompt_estimate(
                        retry_prompt,
                        budget_prompt_estimator,
                    )
                    reservations, admitted = _completion_reservations(
                        [prompt_estimate],
                        remaining_tokens=remaining,
                        configured_completion_limit=manifest.num_predict,
                    )
                    if admitted == 0:
                        budget_exhausted = True
                        token_usage["calls_skipped_budget"] += 1
                        _append_event(
                            store,
                            "worker_call_skipped_budget",
                            {
                                "node_id": node_id,
                                "round": round_index,
                                "step": retry_step,
                                "proposal_retry_index": proposal_retry_index + 1,
                                "remaining_tokens": max(0, remaining or 0),
                                "estimated_prompt_tokens": prompt_estimate,
                                "visible_record_ids": [
                                    record.record_id
                                    for record in visible_records
                                ],
                                "budget_reservation_policy": (
                                    PARALLEL_BUDGET_RESERVATION_POLICY
                                ),
                            },
                        )
                        break
                    retry_plan = _WorkerCallPlan(
                        node_id=node_id,
                        prompt=retry_prompt,
                        max_completion_tokens=reservations[0],
                        estimated_prompt_tokens=prompt_estimate,
                        reserved_completion_tokens=reservations[0],
                        response_format=response_format,
                    )
                    _append_event(
                        store,
                        "worker_call_started",
                        {
                            "node_id": node_id,
                            "round": round_index,
                            "step": retry_step,
                            "proposal_retry_index": proposal_retry_index + 1,
                            "rendered_prompt": retry_prompt,
                            "visible_record_ids": [
                                record.record_id for record in visible_records
                            ],
                            "remaining_tokens": remaining,
                            "estimated_prompt_tokens": prompt_estimate,
                            "reserved_completion_tokens": reservations[0],
                            "max_completion_tokens": reservations[0],
                            "response_format": response_format,
                            "budget_reservation_policy": (
                                PARALLEL_BUDGET_RESERVATION_POLICY
                            ),
                        },
                    )
                    token_usage["calls_started"] += 1
                    retry_outcome = _invoke_worker_call(
                        worker,
                        retry_plan,
                        active_request_limiter,
                    )
                    token_usage["call_attempts"] += retry_outcome.attempt_count
                    token_usage["retry_attempts"] += max(
                        0, retry_outcome.attempt_count - 1
                    )
                    if retry_outcome.attempt_count > 1:
                        token_usage["calls_retried"] += 1
                    if retry_outcome.error is not None:
                        if worker.completion_fn is None:
                            token_usage["api_attempts"] += (
                                retry_outcome.attempt_count
                            )
                        token_usage["calls_failed"] += 1
                        _append_event(
                            store,
                            "worker_call_failed",
                            {
                                "node_id": node_id,
                                "round": round_index,
                                "step": retry_step,
                                "proposal_retry_index": proposal_retry_index + 1,
                                "attempt_count": retry_outcome.attempt_count,
                                "duration_ms": retry_outcome.duration_ms,
                                "queue_wait_ms": retry_outcome.queue_wait_ms,
                                "error_type": type(
                                    retry_outcome.error
                                ).__name__,
                                "error": _safe_exception_text(
                                    retry_outcome.error,
                                    manifest,
                                ),
                            },
                        )
                        break
                    retry_report = retry_outcome.report
                    if retry_report is None:  # pragma: no cover
                        raise RuntimeError(
                            "successful proposal retry has no worker report"
                        )
                    token_usage["prompt"] += retry_report.prompt_tokens
                    token_usage["completion"] += retry_report.completion_tokens
                    token_usage["total"] = (
                        token_usage["prompt"] + token_usage["completion"]
                    )
                    if worker.completion_fn is None:
                        token_usage["api_attempts"] += len(
                            retry_outcome.failed_attempts
                        )
                        token_usage["api_attempts"] += (
                            retry_report.provider_token_usage.get(
                                "api_attempts",
                                1,
                            )
                        )
                    token_usage["calls_completed"] += 1
                    all_token_counts_from_provider = (
                        all_token_counts_from_provider
                        and retry_report.token_count_source == "provider"
                    )
                    over_budget = (
                        max_tokens is not None
                        and token_usage["total"] > max_tokens
                    )
                    if over_budget:
                        token_usage["budget_overruns"] += 1
                        budget_compliant = False
                        budget_exhausted = True
                    _append_event(
                        store,
                        "worker_call_completed",
                        {
                            "node_id": node_id,
                            "round": round_index,
                            "step": retry_step,
                            "proposal_retry_index": proposal_retry_index + 1,
                            "duration_ms": retry_outcome.duration_ms,
                            "queue_wait_ms": retry_outcome.queue_wait_ms,
                            "rendered_prompt": retry_report.rendered_prompt,
                            "raw_completion": retry_report.raw_response,
                            "prompt_tokens": retry_report.prompt_tokens,
                            "completion_tokens": retry_report.completion_tokens,
                            "token_count_source": (
                                retry_report.token_count_source
                            ),
                            "provider_token_usage": (
                                retry_report.provider_token_usage
                            ),
                            "attempt_count": retry_outcome.attempt_count,
                            "retry_count": max(
                                0,
                                retry_outcome.attempt_count - 1,
                            ),
                            "retry_policy_version": RETRY_POLICY_VERSION,
                            "reserved_prompt_tokens": prompt_estimate,
                            "reserved_completion_tokens": reservations[0],
                            "response_format": response_format,
                            "over_budget": over_budget,
                        },
                    )
                    calls_this_round += 1
                    proposal_retry_index += 1
                    report = retry_report
                    record_step = retry_step
                    if over_budget:
                        break
                    continue

                if (
                    reject_unchanged_parent
                    and change_validation is not None
                    and parent_record is not None
                ):
                    _append_event(
                        store,
                        "proposal_change_evaluated",
                        {
                            "status": "ACCEPTED_CHANGED_PROPOSAL",
                            "node_id": node_id,
                            "round": round_index,
                            "step": record_step,
                            "parent_record_id": (
                                parent_record.record_id
                                if parent_record is not None
                                else None
                            ),
                            "change_count": len(content.get("changes", [])),
                            "is_identical_to_parent": False,
                            "changes": content.get("changes", []),
                            "moves": content.get("moves"),
                            "search_stage": search_stage,
                            "proposal_mode": proposal_mode,
                            "coloring_fingerprint": candidate_fingerprint,
                            "restart_hamming_distance": (
                                restart_hamming_distance
                            ),
                            "parent_conflict_count": (
                                len(parent_conflicts)
                                if isinstance(parent_conflicts, list)
                                else None
                            ),
                            "candidate_conflict_count": (
                                len(candidate_conflicts)
                                if isinstance(candidate_conflicts, list)
                                else None
                            ),
                            "published_to_blackboard": True,
                        },
                    )
                break

            if (
                reject_unchanged_parent
                and (unchanged_parent or rejected_change_contract)
            ) or (
                rejected_parented_moves
                or rejected_worse_parent
                or rejected_required_change
                or rejected_seen_coloring
                or rejected_restart_distance
            ):
                if typed_policy and retry_exhausted and stall_key is not None:
                    exhaustion_count = same_parent_exhaustions.get(stall_key, 0) + 1
                    same_parent_exhaustions[stall_key] = exhaustion_count
                    last_self_validation_feedback[node_id] = {
                        "error_code": rejection_status,
                        "errors": rejection_errors,
                        "parent_record_id": (
                            parent_record.record_id
                            if parent_record is not None
                            else None
                        ),
                        "retry_exhausted": True,
                    }
                    _append_event(
                        store,
                        "same_parent_stall_updated",
                        {
                            "node_id": node_id,
                            "round": round_index,
                            "parent_record_id": (
                                parent_record.record_id
                                if parent_record is not None
                                else None
                            ),
                            "parent_coloring_fingerprint": stall_key[1],
                            "exhaustion_count": exhaustion_count,
                            "exhaustion_limit": (
                                same_parent_stall_exhaustion_limit
                            ),
                            "will_suppress_next_activation": (
                                terminate_on_stalled_parents
                                and exhaustion_count
                                >= same_parent_stall_exhaustion_limit
                            ),
                            "search_stage": search_stage,
                        },
                    )
                continue
            if typed_policy and stall_key is not None:
                same_parent_exhaustions[stall_key] = 0
                attempted_nodes_by_parent.pop(stall_key, None)
                attempted_moves_by_parent.pop(stall_key, None)
            if typed_policy and not validation.is_syntactically_valid:
                typed_feedback = _typed_validation_feedback(
                    validation.errors,
                    raw_response=report.raw_response,
                    error_code=(
                        content.get("validation_error_code")
                        if isinstance(
                            content.get("validation_error_code"),
                            str,
                        )
                        else None
                    ),
                )
                last_self_validation_feedback[node_id] = typed_feedback
                content = _typed_failed_content(content, typed_feedback)
            elif typed_policy:
                last_self_validation_feedback.pop(node_id, None)
            record = BlackboardRecord(
                record_id=f"{run_id}_r{round_index}_s{record_step}_{node_id}",
                parent_ids=[item.record_id for item in visible_records],
                creator_node_id=node_id,
                artifact_type=artifact_type,
                content=content,
                evidence_status=EvidenceStatus.DRAFT,
                dependencies=[
                    item.record_id
                    for item in visible_records
                    if item.evidence_status == EvidenceStatus.VERIFIED_CERTIFIED
                ],
                confidence=float(content.get("confidence", 0.0)) if isinstance(content.get("confidence", 0.0), (int, float)) else 0.0,
                timestamp=float(record_step),
                invalidation_rules={},
                problem_family=spec.family,
                problem_id=spec.problem_id,
                validation_state=validation.model_dump(mode="json"),
                failed_attempt_metadata=(
                    {}
                    if validation.is_syntactically_valid
                    else {"raw_response": report.raw_response}
                ),
                unresolved_dependency_metadata={
                    "untrusted_context_ids": [
                        item.record_id
                        for item in visible_records
                        if item.evidence_status != EvidenceStatus.VERIFIED_CERTIFIED
                    ]
                },
            )
            store.add_record(record)
            _append_event(
                store,
                "validation_completed",
                {
                    "record_id": record.record_id,
                    "validation_report": validation.model_dump(mode="json"),
                },
            )
            _append_event(
                store,
                "verification_completed",
                {
                    "record_id": record.record_id,
                    "verification_result": verification.model_dump(mode="json"),
                },
            )
            verification_results_by_record_id[record.record_id] = (
                verification.model_dump(mode="json")
            )
            if not validation.is_syntactically_valid:
                store.transition(record.record_id, EvidenceStatus.REJECTED)
            else:
                store.transition(record.record_id, EvidenceStatus.FORMAT_VALID)
                if verification.is_semantically_correct:
                    store.transition(record.record_id, EvidenceStatus.VERIFIED_CERTIFIED)
                if causal_frontier_policy:
                    frontier_accepted_record_ids[node_id] = record.record_id
                    _append_event(
                        store,
                        "causal_frontier_proposal_accepted",
                        {
                            "wave": round_index,
                            "node_id": node_id,
                            "record_id": record.record_id,
                            "primary_parent_record_id": (
                                parent_record.record_id
                                if parent_record is not None
                                else None
                            ),
                            "alternative_parent_record_ids": [
                                item.record_id for item in visible_records[1:]
                            ],
                            "evidence_status": store.records[
                                record.record_id
                            ].evidence_status.value,
                        },
                    )
                if sequential_chain_policy:
                    previous_active_parent_record_id = (
                        sequential_active_parent_record_id
                    )
                    sequential_active_parent_record_id = record.record_id
                    _append_event(
                        store,
                        "sequential_active_parent_advanced",
                        {
                            "round": round_index,
                            "activation_index": activation_index,
                            "sequence_position": sequence_position,
                            "node_id": node_id,
                            "previous_active_parent_record_id": (
                                previous_active_parent_record_id
                            ),
                            "active_parent_record_id": record.record_id,
                            "parent_record_id": (
                                parent_record.record_id
                                if parent_record is not None
                                else None
                            ),
                            "parent_conflict_count": (
                                len(parent_conflicts)
                                if isinstance(parent_conflicts, list)
                                else None
                            ),
                            "candidate_conflict_count": (
                                len(candidate_conflicts)
                                if isinstance(candidate_conflicts, list)
                                else None
                            ),
                            "equal_quality_transition": (
                                isinstance(parent_conflicts, list)
                                and isinstance(candidate_conflicts, list)
                                and len(parent_conflicts)
                                == len(candidate_conflicts)
                            ),
                            "evidence_status": store.records[
                                record.record_id
                            ].evidence_status.value,
                        },
                    )

        if causal_frontier_policy:
            next_frontier_inboxes: dict[str, dict[str, str | None]] = {}
            routed_packets: list[dict[str, Any]] = []
            for source_node_id in active_node_ids:
                accepted_record_id = frontier_accepted_record_ids.get(
                    source_node_id
                )
                routed_record_id = accepted_record_id or (
                    frontier_primary_record_ids.get(source_node_id)
                )
                pass_through = accepted_record_id is None
                targets = sorted(
                    genome.visibility_graph.adjacency.get(
                        source_node_id,
                        {},
                    )
                )
                for target_node_id in targets:
                    next_frontier_inboxes.setdefault(target_node_id, {})[
                        source_node_id
                    ] = routed_record_id
                    packet = {
                        "wave": round_index,
                        "source_node_id": source_node_id,
                        "target_node_id": target_node_id,
                        "record_id": routed_record_id,
                        "accepted_new_record": accepted_record_id is not None,
                        "pass_through": pass_through,
                    }
                    routed_packets.append(packet)
                    _append_event(
                        store,
                        "causal_frontier_packet_routed",
                        packet,
                    )
                if not targets:
                    _append_event(
                        store,
                        "causal_frontier_terminal_reached",
                        {
                            "wave": round_index,
                            "node_id": source_node_id,
                            "record_id": routed_record_id,
                        },
                    )
            frontier_inboxes = next_frontier_inboxes
            frontier_exhausted = not frontier_inboxes
            _append_event(
                store,
                "causal_frontier_wave_committed",
                {
                    "wave": round_index,
                    "active_node_ids": active_node_ids,
                    "accepted_record_ids": frontier_accepted_record_ids,
                    "primary_record_ids": frontier_primary_record_ids,
                    "routed_packets": routed_packets,
                    "next_active_node_ids": sorted(frontier_inboxes),
                    "frontier_exhausted": frontier_exhausted,
                },
            )

        _append_event(
            store,
            "worker_round_calls_completed",
            {
                "round": round_index,
                "activation_index": activation_index,
                "sequence_position": sequence_position,
                "execution_protocol": execution_protocol,
                "duration_ms": (time.perf_counter() - round_call_start) * 1000.0,
                "calls_started": token_usage["calls_started"] - round_calls_started,
                "calls_completed": token_usage["calls_completed"] - round_calls_completed,
                "calls_failed": token_usage["calls_failed"] - round_calls_failed,
                "same_round_worker_limit": worker_concurrency_limit,
                "global_request_limit": active_request_limiter.limit,
            },
        )

        final_candidate, event = aggregate_first_verified(store, problem_id=spec.problem_id, artifact_type=artifact_type, run_id=run_id)
        store.events.append(event)
        if (
            (final_candidate is not None and not continue_after_verified)
            or token_usage["calls_failed"] > 0
            or budget_exhausted
            or (max_tokens is not None and token_usage["total"] >= max_tokens)
            or calls_this_round == 0
            or frontier_exhausted
        ):
            break
    token_usage["budget_compliant"] = int(budget_compliant)
    if final_candidate is not None and not continue_after_verified:
        termination_reason = "verified_candidate"
    elif token_usage["budget_overruns"]:
        termination_reason = "token_budget_overrun"
    elif token_usage["calls_failed"]:
        termination_reason = "worker_call_failed"
    elif stalled_parent_termination:
        termination_reason = "stalled_parents"
    elif frontier_exhausted:
        termination_reason = "causal_frontier_exhausted"
    elif budget_exhausted or (max_tokens is not None and token_usage["total"] >= max_tokens):
        termination_reason = "token_budget_exhausted"
    elif final_candidate is not None:
        termination_reason = "max_rounds_exhausted_after_verified"
    else:
        termination_reason = "max_rounds_exhausted"
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return RunTrace(
        run_id=run_id,
        seed=manifest.seed,
        genome=genome,
        problem=spec,
        records=list(store.records.values()),
        token_usage=token_usage,
        execution_time_ms=elapsed_ms,
        worker_manifest=manifest_for_recording(manifest),
        completion_mode=completion_mode,
        worker_client_config=client_config,
        token_count_source="provider" if all_token_counts_from_provider and token_usage["total"] > 0 else "estimated",
        provider_metadata=runtime_provider_metadata(
            manifest,
            completion_mode,
            token_budget=max_tokens,
            availability_checked=completion_mode != "fake",
        ),
        concurrency=ConcurrencyRuntimeMetadata(
            same_round_worker_limit=worker_concurrency_limit,
            effective_same_round_worker_limit=min(
                worker_concurrency_limit,
                len(genome.node_ids),
                active_request_limiter.limit,
            ),
            global_request_limit=active_request_limiter.limit,
            global_peak_in_flight=active_request_limiter.peak,
        ),
        run_status=RunStatusSnapshot(
            current_phase=(
                "trace_failed"
                if token_usage["calls_failed"] and final_candidate is None
                else "trace_completed"
            ),
            completed_problem_count=1,
            total_problem_count=1,
            provider_mode=completion_mode,
            elapsed_ms=elapsed_ms,
            output_dir="trace",
            completion_status=(
                "failed"
                if token_usage["calls_failed"] and final_candidate is None
                else "completed"
            ),
        ),
        events=store.events,
        final_candidate=final_candidate,
        baseline_budget=max_tokens,
        requested_token_budget=max_tokens,
        token_budget_exceeded=not budget_compliant,
        token_budget_overrun=max(
            0,
            token_usage["total"] - max_tokens,
        ) if max_tokens is not None else 0,
        termination_reason=termination_reason,
    )


def run_type2_problem(
    *,
    genome: Genome,
    problem: Type2Problem,
    manifest: WorkerManifest,
    completion_fn: Callable[[str], str] | None = None,
    client: CompletionClient | None = None,
    completion_mode: Literal["fake", "live_ollama", "live_api"] = "fake",
    run_id: str,
    max_rounds: int = 2,
    max_tokens: int | None = None,
    call_logger: Callable[[dict[str, Any]], None] | None = None,
    run_context: dict[str, Any] | None = None,
    transitive_visibility: bool = False,
    budget_prompt_estimator: Literal[
        "legacy_whitespace",
        "conservative_bytes_v1",
    ] = "legacy_whitespace",
    worker_concurrency_limit: int = 1,
    request_limiter: RequestConcurrencyLimiter | None = None,
) -> RunTrace:
    if isinstance(worker_concurrency_limit, bool) or worker_concurrency_limit < 1:
        raise ValueError("worker_concurrency_limit must be a positive integer")
    start = time.perf_counter()
    _validate_worker_contract(
        genome,
        manifest,
        parser_version=TYPE2_PARSER_VERSION,
        verifier_version=TYPE2_VERIFIER_VERSION,
    )
    task_prompt_identity = benchmark_prompt_identity(
        problem,
        type2_prompt_version=manifest.prompt_version,
    )
    spec = problem.to_problem_specification().model_copy(
        update={
            "task_prompt_version": task_prompt_identity.version,
            "task_prompt_content_hash": task_prompt_identity.content_hash,
        }
    )
    store = BlackboardStore(genome, transitive_visibility=transitive_visibility)
    worker = FixedWorker(manifest, completion_fn=completion_fn, client=client)
    active_request_limiter = _resolve_request_limiter(manifest, request_limiter)
    client_config = redact_client_config(client.config_snapshot() if client is not None else client_from_manifest(manifest).config_snapshot())
    token_usage: dict[str, int] = {
        "prompt": 0,
        "completion": 0,
        "total": 0,
        "api_attempts": 0,
        "call_attempts": 0,
        "retry_attempts": 0,
        "calls_retried": 0,
        "calls_started": 0,
        "calls_completed": 0,
        "calls_failed": 0,
        "calls_skipped_budget": 0,
        "budget_overruns": 0,
    }
    all_token_counts_from_provider = True
    budget_compliant = True
    step = 0
    _append_event(
        store,
        "concurrency_configured",
        {
            "same_round_worker_limit": worker_concurrency_limit,
            "global_request_limit": active_request_limiter.limit,
            "concurrency_scope": "experiment_outbound_model_calls",
            "serial_disable_value": 1,
            "budget_reservation_policy": PARALLEL_BUDGET_RESERVATION_POLICY,
        },
    )
    _append_event(
        store,
        "retry_policy_configured",
        {
            "retry_policy_version": RETRY_POLICY_VERSION,
            "max_call_attempts": manifest.max_call_attempts,
            "retry_backoff_seconds": manifest.retry_backoff_seconds,
            "same_prompt_seed_and_completion_limit": True,
        },
    )
    for source_index, source in enumerate(problem.source_documents):
        store.add_record(
            BlackboardRecord(
                record_id=f"{run_id}_source_{source_index:03d}",
                parent_ids=[],
                creator_node_id="system_source_loader",
                artifact_type="type2_source",
                content=source.model_dump(mode="json"),
                evidence_status=EvidenceStatus.FORMAT_VALID,
                dependencies=[],
                confidence=1.0,
                timestamp=float(step),
                invalidation_rules={},
                problem_family=spec.family,
                problem_id=spec.problem_id,
                validation_state={"is_syntactically_valid": True, "errors": []},
            )
        )
        step += 1
    budget_exhausted = False
    round_limit = min(max_rounds, spec.max_steps)
    for round_index in range(round_limit):
        phase = "independent_generation" if round_index == 0 else "critique_refinement"
        round_inputs: list[tuple[str, list[BlackboardRecord], str, int, dict[str, Any]]] = []
        for node_id in genome.node_ids:
            visible_records = store.worker_readable_records(node_id, read_policy="type2_provisional")
            visible = [format_type2_visible_record(record) for record in visible_records]
            planned_step = step + len(round_inputs)
            prompt = render_benchmark_prompt(
                problem,
                visible,
                node_id=node_id,
                phase=phase,
                step=planned_step,
                type2_prompt_version=manifest.prompt_version,
            )
            call_id = f"{run_id}_r{round_index}_s{planned_step}_{node_id}"
            call_event: dict[str, Any] = {
                **(run_context or {}),
                "run_id": run_id,
                "problem_id": spec.problem_id,
                "problem_family": spec.family,
                "genome_id": genome.genome_id,
                "round": round_index,
                "phase": phase,
                "step": planned_step,
                "node_id": node_id,
                "call_id": call_id,
                "model_tag": manifest.model_tag,
                "backend": manifest.backend,
                "completion_mode": completion_mode,
                "visible_record_ids": [record.record_id for record in visible_records],
                "visible_record_count": len(visible_records),
                "prompt": prompt,
            }
            round_inputs.append((node_id, visible_records, prompt, planned_step, call_event))

        pending: list[tuple[str, list[BlackboardRecord], Any, int, str]] = []
        calls_this_round = 0
        round_calls_started = token_usage["calls_started"]
        round_calls_completed = token_usage["calls_completed"]
        round_calls_failed = token_usage["calls_failed"]
        round_call_start = time.perf_counter()
        cursor = 0
        while cursor < len(round_inputs):
            wave_inputs = round_inputs[
                cursor : cursor + worker_concurrency_limit
            ]
            wave_size = len(wave_inputs)
            remaining = (
                None
                if max_tokens is None
                else max_tokens - token_usage["total"]
            )
            prompt_estimates = [
                _budget_prompt_estimate(prompt, budget_prompt_estimator)
                for _node_id, _visible_records, prompt, _planned_step, _event in wave_inputs
            ]
            reservations, admitted = _completion_reservations(
                prompt_estimates,
                remaining_tokens=remaining,
                configured_completion_limit=manifest.num_predict,
            )
            if admitted < len(wave_inputs):
                budget_exhausted = True
                for skipped_index, (
                    _node_id,
                    _visible_records,
                    prompt,
                    _planned_step,
                    call_event,
                ) in enumerate(wave_inputs[admitted:], start=cursor + admitted):
                    skipped = {
                        **call_event,
                        "event_type": "call_skipped_budget",
                        "remaining_tokens": max(0, remaining or 0),
                        "estimated_prompt_tokens": _budget_prompt_estimate(
                            prompt,
                            budget_prompt_estimator,
                        ),
                        "reservation_order": skipped_index,
                        "budget_reservation_policy": PARALLEL_BUDGET_RESERVATION_POLICY,
                    }
                    token_usage["calls_skipped_budget"] += 1
                    if call_logger is not None:
                        call_logger(skipped)
                    _append_event(store, "worker_call_skipped_budget", skipped)
                wave_inputs = wave_inputs[:admitted]
                prompt_estimates = prompt_estimates[:admitted]
            if not wave_inputs:
                cursor += wave_size
                continue

            plans = [
                _WorkerCallPlan(
                    node_id=node_id,
                    prompt=prompt,
                    max_completion_tokens=reservations[index],
                    estimated_prompt_tokens=prompt_estimates[index],
                    reserved_completion_tokens=reservations[index],
                )
                for index, (node_id, _visible_records, prompt, _planned_step, _event) in enumerate(
                    wave_inputs
                )
            ]
            for plan, (
                _node_id,
                _visible_records,
                _prompt,
                _planned_step,
                call_event,
            ) in zip(plans, wave_inputs, strict=True):
                start_event = {
                    **call_event,
                    "event_type": "call_started",
                    "remaining_tokens": remaining,
                    "estimated_prompt_tokens": plan.estimated_prompt_tokens,
                    "reserved_completion_tokens": plan.reserved_completion_tokens,
                    "max_completion_tokens": plan.max_completion_tokens,
                    "budget_reservation_policy": PARALLEL_BUDGET_RESERVATION_POLICY,
                }
                if call_logger is not None:
                    call_logger(start_event)
                _append_event(store, "worker_call_started", start_event)
                token_usage["calls_started"] += 1

            outcomes = _execute_worker_wave(
                worker,
                plans,
                worker_concurrency_limit=worker_concurrency_limit,
                request_limiter=active_request_limiter,
            )
            wave_over_budget = False
            for plan, outcome, (
                node_id,
                visible_records,
                _prompt,
                planned_step,
                call_event,
            ) in zip(plans, outcomes, wave_inputs, strict=True):
                token_usage["call_attempts"] += outcome.attempt_count
                token_usage["retry_attempts"] += max(
                    0, outcome.attempt_count - 1
                )
                if outcome.attempt_count > 1:
                    token_usage["calls_retried"] += 1
                retry_failures = _retry_failure_payloads(
                    outcome,
                    node_id=node_id,
                    round_index=round_index,
                    planned_step=planned_step,
                    run_start=start,
                    manifest=manifest,
                )
                failures_to_retry = (
                    retry_failures
                    if outcome.error is None
                    else retry_failures[:-1]
                )
                for retry_failure in failures_to_retry:
                    retry_event = {
                        **call_event,
                        **retry_failure,
                        "event_type": "call_retry",
                    }
                    if call_logger is not None:
                        call_logger(retry_event)
                    _append_event(store, "worker_call_retry", retry_event)
                if outcome.error is not None:
                    if worker.completion_fn is None:
                        token_usage["api_attempts"] += outcome.attempt_count
                    token_usage["calls_failed"] += 1
                    final_failure = retry_failures[-1]
                    failure = {
                        **call_event,
                        **final_failure,
                        "event_type": "call_failed",
                        "attempt_count": outcome.attempt_count,
                        "duration_ms": outcome.duration_ms,
                        "queue_wait_ms": outcome.queue_wait_ms,
                        "call_started_offset_ms": (
                            outcome.call_started_at - start
                        ) * 1000.0,
                        "call_finished_offset_ms": (
                            outcome.call_finished_at - start
                        ) * 1000.0,
                        "error_type": type(outcome.error).__name__,
                        "error": _safe_exception_text(outcome.error, manifest),
                    }
                    if call_logger is not None:
                        call_logger(failure)
                    _append_event(store, "worker_call_failed", failure)
                    continue
                report = outcome.report
                if report is None:  # pragma: no cover - guarded by outcome contract
                    raise RuntimeError("worker outcome contained neither report nor error")
                token_usage["prompt"] += report.prompt_tokens
                token_usage["completion"] += report.completion_tokens
                token_usage["total"] = (
                    token_usage["prompt"] + token_usage["completion"]
                )
                if worker.completion_fn is None:
                    token_usage["api_attempts"] += len(outcome.failed_attempts)
                    token_usage["api_attempts"] += report.provider_token_usage.get(
                        "api_attempts", 1
                    )
                token_usage["calls_completed"] += 1
                all_token_counts_from_provider = (
                    all_token_counts_from_provider
                    and report.token_count_source == "provider"
                )
                over_budget = (
                    max_tokens is not None and token_usage["total"] > max_tokens
                )
                if over_budget:
                    token_usage["budget_overruns"] += 1
                    budget_compliant = False
                    budget_exhausted = True
                    wave_over_budget = True
                completion_event = {
                    **call_event,
                    "event_type": "call_completed",
                    "duration_ms": outcome.duration_ms,
                    "queue_wait_ms": outcome.queue_wait_ms,
                    "call_started_offset_ms": (
                        outcome.call_started_at - start
                    ) * 1000.0,
                    "call_finished_offset_ms": (
                        outcome.call_finished_at - start
                    ) * 1000.0,
                    "raw_completion": report.raw_response,
                    "prompt_tokens": report.prompt_tokens,
                    "completion_tokens": report.completion_tokens,
                    "token_count_source": report.token_count_source,
                    "provider_token_usage": report.provider_token_usage,
                    "attempt_count": outcome.attempt_count,
                    "retry_count": max(0, outcome.attempt_count - 1),
                    "retry_policy_version": RETRY_POLICY_VERSION,
                    "reserved_prompt_tokens": plan.estimated_prompt_tokens,
                    "reserved_completion_tokens": plan.reserved_completion_tokens,
                    "over_budget": over_budget,
                }
                if call_logger is not None:
                    call_logger(completion_event)
                _append_event(store, "worker_call_completed", completion_event)
                calls_this_round += 1
                step = max(step, planned_step + 1)
                if not over_budget:
                    pending.append(
                        (node_id, visible_records, report, planned_step, phase)
                    )
            cursor += wave_size
            if wave_over_budget:
                break

        _append_event(
            store,
            "worker_round_calls_completed",
            {
                "round": round_index,
                "phase": phase,
                "duration_ms": (time.perf_counter() - round_call_start) * 1000.0,
                "calls_started": token_usage["calls_started"] - round_calls_started,
                "calls_completed": token_usage["calls_completed"] - round_calls_completed,
                "calls_failed": token_usage["calls_failed"] - round_calls_failed,
                "same_round_worker_limit": worker_concurrency_limit,
                "global_request_limit": active_request_limiter.limit,
            },
        )

        for node_id, visible_records, report, record_step, record_phase in pending:
            parsed = parse_type2_completion(report.raw_response, problem=problem)
            content = (
                parsed.answer.model_dump(mode="json")
                if parsed.answer is not None
                else {"raw_response": report.raw_response, "parse_payload": parsed.payload}
            )
            record = BlackboardRecord(
                record_id=f"{run_id}_r{round_index}_s{record_step}_{node_id}",
                parent_ids=[item.record_id for item in visible_records],
                creator_node_id=node_id,
                artifact_type="type2_provisional_answer",
                content=content,
                evidence_status=EvidenceStatus.DRAFT,
                dependencies=[
                    item.record_id
                    for item in visible_records
                    if item.evidence_status != EvidenceStatus.REJECTED
                ],
                confidence=parsed.answer.confidence if parsed.answer is not None else 0.0,
                timestamp=float(record_step),
                invalidation_rules={},
                problem_family=spec.family,
                problem_id=spec.problem_id,
                validation_state=parsed.validation_report.model_dump(mode="json"),
                failed_attempt_metadata=(
                    {}
                    if parsed.validation_report.is_syntactically_valid
                    else {"raw_response": report.raw_response}
                ),
                unresolved_dependency_metadata={
                    "negative_context_ids": [
                        item.record_id
                        for item in visible_records
                        if item.evidence_status == EvidenceStatus.REJECTED
                    ]
                },
            )
            store.add_record(record)
            _append_event(
                store,
                "validation_completed",
                {
                    "record_id": record.record_id,
                    "phase": record_phase,
                    "validation_report": parsed.validation_report.model_dump(mode="json"),
                },
            )
            store.transition(
                record.record_id,
                EvidenceStatus.FORMAT_VALID
                if parsed.validation_report.is_syntactically_valid
                else EvidenceStatus.REJECTED,
            )
        if (
            budget_exhausted
            or token_usage["calls_failed"] > 0
            or (max_tokens is not None and token_usage["total"] >= max_tokens)
            or calls_this_round == 0
        ):
            break
    package, event = aggregate_type2_resolution(store, problem_id=spec.problem_id, run_id=run_id)
    package = package.model_copy(
        update={
            "token_cost": token_usage["total"],
            "coordination_metadata": {
                "round_limit": round_limit,
                "calls_started": token_usage["calls_started"],
                "calls_completed": token_usage["calls_completed"],
                "calls_failed": token_usage["calls_failed"],
                "calls_skipped_budget": token_usage["calls_skipped_budget"],
                "transitive_visibility": transitive_visibility,
                "same_round_worker_limit": worker_concurrency_limit,
                "global_request_limit": active_request_limiter.limit,
            },
        }
    )
    store.events.append(event)
    package_record = BlackboardRecord(
        record_id=package.resolution_id,
        parent_ids=package.provenance_records,
        creator_node_id="system_type2_aggregator",
        artifact_type="type2_resolution_package",
        content=package.model_dump(mode="json"),
        evidence_status=(
            EvidenceStatus.FORMAT_VALID
            if package.primary_claim is not None
            else EvidenceStatus.INCOMPLETE
        ),
        dependencies=package.provenance_records,
        confidence=package.primary_claim.confidence_summary.get("mean", 0.0) if package.primary_claim else 0.0,
        timestamp=float(step),
        invalidation_rules={},
        problem_family=spec.family,
        problem_id=spec.problem_id,
        validation_state={
            "is_syntactically_valid": package.primary_claim is not None,
            "errors": [] if package.primary_claim is not None else ["no valid provisional answers"],
        },
    )
    store.add_record(package_record)
    token_usage["budget_compliant"] = int(budget_compliant)
    if token_usage["budget_overruns"]:
        termination_reason = "token_budget_overrun"
    elif token_usage["calls_failed"]:
        termination_reason = "worker_call_failed"
    elif budget_exhausted or (max_tokens is not None and token_usage["total"] >= max_tokens):
        termination_reason = "token_budget_exhausted"
    elif package.primary_claim is None:
        termination_reason = "no_valid_provisional_answer"
    else:
        termination_reason = "max_rounds_exhausted"
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return RunTrace(
        run_id=run_id,
        seed=manifest.seed,
        genome=genome,
        problem=spec,
        records=list(store.records.values()),
        token_usage=token_usage,
        execution_time_ms=elapsed_ms,
        worker_manifest=manifest_for_recording(manifest),
        completion_mode=completion_mode,
        worker_client_config=client_config,
        token_count_source="provider" if all_token_counts_from_provider and token_usage["total"] > 0 else "estimated",
        provider_metadata=runtime_provider_metadata(
            manifest,
            completion_mode,
            token_budget=max_tokens,
            availability_checked=completion_mode != "fake",
        ),
        concurrency=ConcurrencyRuntimeMetadata(
            same_round_worker_limit=worker_concurrency_limit,
            effective_same_round_worker_limit=min(
                worker_concurrency_limit,
                len(genome.node_ids),
                active_request_limiter.limit,
            ),
            global_request_limit=active_request_limiter.limit,
            global_peak_in_flight=active_request_limiter.peak,
        ),
        run_status=RunStatusSnapshot(
            current_phase=(
                "trace_failed"
                if token_usage["calls_failed"] and package.primary_claim is None
                else "trace_completed"
            ),
            completed_problem_count=1,
            total_problem_count=1,
            provider_mode=completion_mode,
            elapsed_ms=elapsed_ms,
            output_dir="trace",
            completion_status=(
                "failed"
                if token_usage["calls_failed"] and package.primary_claim is None
                else "completed"
            ),
        ),
        events=store.events,
        final_candidate=None,
        type2_resolution=package,
        baseline_budget=max_tokens,
        requested_token_budget=max_tokens,
        token_budget_exceeded=not budget_compliant,
        token_budget_overrun=max(
            0,
            token_usage["total"] - max_tokens,
        ) if max_tokens is not None else 0,
        termination_reason=termination_reason,
    )


def _render_prompt(
    problem: Any,
    visible: list[dict[str, Any]],
    *,
    node_id: str,
    step: int,
    prompt_version: str,
    graph_coloring_task_prompt_version: str = GRAPH_COLORING_TASK_PROMPT_VERSION,
    graph_coloring_additional_instructions: str = "",
    graph_coloring_self_validation_feedback: dict[str, Any] | None = None,
    graph_coloring_proposal_mode: Literal["full_colors", "moves"] | None = None,
    graph_coloring_search_stage: str = "initial",
    graph_coloring_move_min: int = 1,
    graph_coloring_move_max: int | None = None,
    graph_coloring_institutional_strategy: dict[str, Any] | None = None,
    graph_coloring_restart_min_hamming_distance: int = 0,
) -> str:
    task_prompt = render_benchmark_prompt(
        problem,
        visible,
        graph_coloring_prompt_version=graph_coloring_task_prompt_version,
        graph_coloring_additional_instructions=(
            graph_coloring_additional_instructions
        ),
        graph_coloring_self_validation_feedback=(
            graph_coloring_self_validation_feedback
        ),
        graph_coloring_proposal_mode=graph_coloring_proposal_mode,
        graph_coloring_search_stage=graph_coloring_search_stage,
        graph_coloring_move_min=graph_coloring_move_min,
        graph_coloring_move_max=graph_coloring_move_max,
        graph_coloring_institutional_strategy=(
            graph_coloring_institutional_strategy
        ),
        graph_coloring_restart_min_hamming_distance=(
            graph_coloring_restart_min_hamming_distance
        ),
    )
    return render_fixed_worker_prompt(
        task_prompt,
        prompt_version=prompt_version,
        node_id=node_id,
        step=step,
    )


def _validate_worker_contract(
    genome: Genome,
    manifest: WorkerManifest,
    *,
    parser_version: str,
    verifier_version: str,
) -> None:
    expected_hash = prompt_content_hash(manifest.prompt_version)
    if (
        manifest.prompt_content_hash is not None
        and manifest.prompt_content_hash != expected_hash
    ):
        raise ValueError(
            "worker manifest prompt_content_hash does not match its prompt_version"
        )
    mismatched_nodes = sorted(
        node_id
        for node_id, node in genome.nodes.items()
        if node.system_prompt_version != manifest.prompt_version
    )
    if mismatched_nodes:
        raise ValueError(
            "genome node prompt versions do not match the frozen worker manifest: "
            f"{mismatched_nodes}"
        )
    if manifest.parser_version != parser_version:
        raise ValueError(
            f"worker manifest parser version must be {parser_version!r}, "
            f"got {manifest.parser_version!r}"
        )
    if manifest.verifier_version != verifier_version:
        raise ValueError(
            f"worker manifest verifier version must be {verifier_version!r}, "
            f"got {manifest.verifier_version!r}"
        )


def _latest_other_proposal(
    records: list[BlackboardRecord],
    *,
    node_id: str,
) -> list[BlackboardRecord]:
    candidates = [
        record
        for record in records
        if record.creator_node_id != node_id
    ]
    if not candidates:
        return []
    return [
        max(
            candidates,
            key=lambda record: (record.timestamp, record.record_id),
        )
    ]


def _global_best_coloring_proposal(
    records: list[BlackboardRecord],
    verification_results_by_record_id: dict[str, dict[str, Any]],
) -> list[BlackboardRecord]:
    """Route the deterministic best comparable coloring from the whole run."""

    ranked: list[tuple[int, float, str, BlackboardRecord]] = []
    for record in records:
        verification = verification_results_by_record_id.get(record.record_id)
        conflicts = (
            verification.get("feedback_details", {}).get("conflicts")
            if isinstance(verification, dict)
            else None
        )
        if not isinstance(conflicts, list):
            continue
        ranked.append(
            (
                len(conflicts),
                record.timestamp,
                record.record_id,
                record,
            )
        )
    if not ranked:
        return []
    return [min(ranked, key=lambda item: item[:3])[3]]


def _select_v10f_causal_context(
    records: list[BlackboardRecord],
    verification_results_by_record_id: dict[str, dict[str, Any]],
) -> list[BlackboardRecord]:
    """Preserve V10F's primary-first, otherwise unbounded merge context."""

    primary_records = _global_best_coloring_proposal(
        records,
        verification_results_by_record_id,
    )
    primary_record_id = (
        primary_records[0].record_id if primary_records else None
    )
    return primary_records + sorted(
        (
            record
            for record in records
            if record.record_id != primary_record_id
        ),
        key=lambda record: (record.timestamp, record.record_id),
    )


def _select_v10g_causal_context(
    records: list[BlackboardRecord],
    verification_results_by_record_id: dict[str, dict[str, Any]],
) -> list[BlackboardRecord]:
    """Select best parent plus at most one maximally diverse alternative."""

    primary_records = _global_best_coloring_proposal(
        records,
        verification_results_by_record_id,
    )
    if not primary_records:
        return []
    primary = primary_records[0]
    primary_colors = primary.content.get("colors")
    alternatives = [
        record for record in records if record.record_id != primary.record_id
    ]
    if not alternatives or not isinstance(primary_colors, dict):
        return [primary]

    def alternative_key(record: BlackboardRecord) -> tuple[int, int, float, str]:
        colors = record.content.get("colors")
        distance = (
            _coloring_hamming_distance(primary_colors, colors)
            if isinstance(colors, dict)
            else -1
        )
        verification = verification_results_by_record_id.get(record.record_id)
        conflicts = (
            verification.get("feedback_details", {}).get("conflicts")
            if isinstance(verification, dict)
            else None
        )
        conflict_count = len(conflicts) if isinstance(conflicts, list) else 10**9
        return (-distance, conflict_count, record.timestamp, record.record_id)

    return [primary, min(alternatives, key=alternative_key)]


def _is_syntax_valid_coloring_record(record: BlackboardRecord) -> bool:
    """Return whether a record can serve as a comparable coloring parent."""

    return (
        record.validation_state.get("is_syntactically_valid") is True
        and isinstance(record.content.get("colors"), dict)
    )


def _format_verified_visible_record(
    record: BlackboardRecord,
    *,
    checker_result: dict[str, Any] | None = None,
    typed_only: bool = False,
    compact: bool = False,
) -> dict[str, Any]:
    if record.evidence_status == EvidenceStatus.VERIFIED_CERTIFIED:
        label = "VERIFIED_CERTIFIED_GROUND_TRUTH"
    elif record.evidence_status == EvidenceStatus.REJECTED:
        label = "NEGATIVE_REJECTED_RECORD_NOT_GROUND_TRUTH"
    else:
        label = "UNVERIFIED_PROPOSAL_NOT_GROUND_TRUTH"
    content = record.content
    if typed_only:
        allowed_content_fields = (
            "message_to_agents",
            "colors",
            "validation_error_code",
            "validation_errors",
        )
        if not compact:
            allowed_content_fields = (
                "work_log",
                "message_to_agents",
                "colors",
                "changes",
                "moves",
                "validation_error_code",
                "validation_errors",
            )
        content = {
            field: record.content[field]
            for field in allowed_content_fields
            if field in record.content
        }
    visible_record = {
        "record_id": record.record_id,
        "creator_node_id": record.creator_node_id,
        "artifact_type": record.artifact_type,
        "evidence_status": record.evidence_status.value,
        "label": label,
        "content": content,
        "confidence": record.confidence,
    }
    if checker_result is not None:
        visible_record["checker_result"] = (
            {
                "is_semantically_correct": checker_result.get(
                    "is_semantically_correct"
                ),
                "score": checker_result.get("score"),
                "feedback_details": {
                    "conflicts": checker_result.get(
                        "feedback_details",
                        {},
                    ).get("conflicts", []),
                },
            }
            if compact
            else checker_result
        )
    return visible_record


def _append_event(store: BlackboardStore, event_type: str, payload: dict[str, Any]) -> None:
    index = len(store.events)
    store.events.append(
        TraceEvent(
            event_id=f"trace_{index:06d}",
            step=index,
            event_type=event_type,
            payload=payload,
        )
    )


def _safe_exception_text(exc: Exception, manifest: WorkerManifest) -> str:
    message = str(exc)
    if manifest.endpoint:
        message = message.replace(
            manifest.endpoint,
            redact_url(manifest.endpoint) or "<redacted-url>",
        )
    if manifest.api_key_env:
        secret = os.environ.get(manifest.api_key_env, "")
        if secret:
            message = message.replace(secret, "REDACTED")
    return message


def _budget_prompt_estimate(
    prompt: str,
    estimator: Literal["legacy_whitespace", "conservative_bytes_v1"],
) -> int:
    if estimator == "legacy_whitespace":
        return estimate_tokens(prompt)
    if estimator == "conservative_bytes_v1":
        return estimate_prompt_tokens_for_budget(prompt)
    raise ValueError(f"unsupported budget prompt estimator: {estimator!r}")


def _parse_validate_verify(
    problem: Any,
    raw_response: str,
    *,
    graph_coloring_task_prompt_version: str = GRAPH_COLORING_TASK_PROMPT_VERSION,
    parent_colors: dict[str, int] | None = None,
    proposal_mode: Literal["full_colors", "moves"] | None = None,
    move_min: int = 1,
    move_max: int | None = None,
):
    if isinstance(problem, GPQAQuestion):
        answer = extract_gpqa_answer(raw_response)
        content = {"answer": answer} if answer is not None else {"raw_response": raw_response}
        validation = validate_gpqa_answer(answer)
        verification = verify_gpqa_answer(problem, answer) if validation.is_syntactically_valid else verify_gpqa_answer(problem, None)
        return content, validation, verification
    structured_prompt = graph_coloring_task_prompt_version in {
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
    }
    require_moves = (
        (
            proposal_mode == "moves"
            or (
                proposal_mode is None
                and graph_coloring_task_prompt_version
                == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION
            )
        )
        and parent_colors is not None
    )
    candidate = parse_graph_coloring_candidate(
        raw_response,
        problem,
        require_collaboration_output=(
            graph_coloring_task_prompt_version in {
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
            }
        ),
        require_changes_output=(
            graph_coloring_task_prompt_version
            == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION
        ),
        require_moves_output=require_moves,
        minimal_output=(
            graph_coloring_task_prompt_version
            in {
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
            }
        ),
        single_action_output=(
            require_moves
            and graph_coloring_task_prompt_version
            in {
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
            }
            and move_min == 1
            and move_max == 1
        ),
        strict_json_output=structured_prompt,
    )
    if require_moves and candidate is not None:
        colors, move_validation = apply_color_moves(
            parent_colors,
            candidate.get("moves"),
            color_count=problem.color_count,
            min_moves=move_min,
            max_moves=move_max,
        )
        if not move_validation.is_syntactically_valid:
            return (
                {
                    **candidate,
                    "validation_error_code": "INVALID_PARENTED_MOVES",
                },
                move_validation,
                verify_color_assignment(problem, None),
            )
        candidate["colors"] = colors
    colors = candidate.get("colors") if candidate is not None else None
    content = (
        candidate
        if candidate is not None
        else (
            {
                "validation_error_code": (
                    "MALFORMED_JSON"
                    if _strict_json_load_failed(raw_response)
                    else "INVALID_OUTPUT_SCHEMA"
                )
            }
            if structured_prompt
            else {"raw_response": raw_response}
        )
    )
    validation = validate_color_assignment(problem, colors)
    verification = verify_color_assignment(problem, colors) if validation.is_syntactically_valid else verify_color_assignment(problem, None)
    return content, validation, verification


def _strict_json_load_failed(raw_response: str) -> bool:
    try:
        json.loads(raw_response.strip())
    except (ValueError, TypeError, RecursionError):
        return True
    return False


def _coloring_fingerprint(colors: dict[str, Any]) -> str:
    canonical = json.dumps(
        colors,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _coloring_hamming_distance(
    parent_colors: dict[str, Any],
    candidate_colors: dict[str, Any],
) -> int:
    return sum(
        candidate_colors.get(node_id) != color
        for node_id, color in parent_colors.items()
    )


def _v10c_institutional_strategy(node_id: str) -> dict[str, Any]:
    if node_id == "worker_001":
        return {
            "strategy_id": "exploit_sparse_v1",
            "sparsity_bias": 1.0,
            "diversification_bias": 0.0,
        }
    return {
        "strategy_id": "explore_bounded_v1",
        "sparsity_bias": 0.0,
        "diversification_bias": 1.0,
    }


def _v10c_search_contract(
    *,
    node_id: str,
    has_parent: bool,
    exhaustion_count: int,
) -> tuple[str, Literal["full_colors", "moves"], int, int | None]:
    if not has_parent:
        return "initial", "full_colors", 1, None
    if exhaustion_count == 0:
        return (
            "sparse_primary",
            "moves",
            1 if node_id == "worker_001" else 2,
            2 if node_id == "worker_001" else 4,
        )
    if exhaustion_count == 1:
        return (
            "alternate_conflict_endpoint",
            "moves",
            1 if node_id == "worker_001" else 2,
            2 if node_id == "worker_001" else 4,
        )
    if exhaustion_count == 2:
        return "expanded_sparse", "moves", 2, 4
    return "full_restart", "full_colors", 1, None


def _v10e_search_contract(
    *,
    has_parent: bool,
    exhaustion_count: int,
) -> tuple[str, Literal["full_colors", "moves"], int, int | None]:
    """Return V10E's bootstrap-or-one-action contract.

    V10E deliberately removes V10C/D's multi-move and full-restart outputs.
    Exhaustion can change which conflict endpoint Python requires, but it
    never expands the worker response beyond one recoloring.
    """

    if not has_parent:
        return "initial", "full_colors", 1, None
    if exhaustion_count == 0:
        return "single_action_primary", "moves", 1, 1
    return "alternate_conflict_endpoint", "moves", 1, 1


def _v10g_search_contract(
    *,
    has_parent: bool,
    exhaustion_count: int,
) -> tuple[str, Literal["full_colors", "moves"], int, int | None]:
    """Return V10G's deterministic minimal-to-restart escalation contract."""

    if not has_parent:
        return "initial", "full_colors", 1, None
    if exhaustion_count == 0:
        return "single_action_primary", "moves", 1, 1
    if exhaustion_count == 1:
        return "alternate_conflict_endpoint", "moves", 1, 1
    if exhaustion_count == 2:
        return "expanded_sparse", "moves", 2, 4
    return "full_restart", "full_colors", 1, None


def _fully_attempted_move_nodes(
    parent_colors: dict[str, int],
    attempted_moves: set[tuple[str, int]],
    *,
    color_count: int,
) -> set[str]:
    """Return nodes whose every legal recoloring has already been attempted."""

    return {
        node_id
        for node_id, parent_color in parent_colors.items()
        if all(
            (node_id, color) in attempted_moves
            for color in range(color_count)
            if color != parent_color
        )
    }


def _v10g_move_space_exhausted(
    parent_colors: dict[str, int],
    attempted_moves: set[tuple[str, int]],
    *,
    color_count: int,
) -> bool:
    """Return whether every legal recoloring of one parent was attempted."""

    return bool(parent_colors) and _fully_attempted_move_nodes(
        parent_colors,
        attempted_moves,
        color_count=color_count,
    ) == set(parent_colors)


def _graph_coloring_alias(
    problem: GraphColoringProblem,
    node_id: str,
) -> str:
    return f"v{problem.nodes.index(node_id) + 1}"


def _select_required_change_node(
    parent_conflicts: Any,
    parent_colors: dict[str, int],
    *,
    retry_index: int,
    excluded_nodes: set[str] | None = None,
) -> str:
    candidates: list[str] = []
    if isinstance(parent_conflicts, list):
        for conflict in parent_conflicts:
            if not isinstance(conflict, (list, tuple)):
                continue
            for node_id in conflict:
                if (
                    isinstance(node_id, str)
                    and node_id in parent_colors
                    and node_id not in candidates
                ):
                    candidates.append(node_id)
    if not candidates:
        candidates = sorted(parent_colors)
    excluded = excluded_nodes or set()
    fresh_candidates = [
        node_id for node_id in candidates if node_id not in excluded
    ]
    active_candidates = fresh_candidates or candidates
    return active_candidates[retry_index % len(active_candidates)]


def _typed_validation_feedback(
    errors: list[str],
    *,
    raw_response: str,
    error_code: str | None = None,
) -> dict[str, Any]:
    return {
        "error_code": error_code or (
            "MALFORMED_JSON"
            if _strict_json_load_failed(raw_response)
            else "INVALID_OUTPUT_SCHEMA"
        ),
        "errors": list(errors),
        "retry_exhausted": False,
    }


def _typed_failed_content(
    content: dict[str, Any],
    feedback: dict[str, Any],
) -> dict[str, Any]:
    safe_fields = (
        "work_log",
        "message_to_agents",
        "colors",
        "changes",
        "moves",
    )
    return {
        **{
            field: content[field]
            for field in safe_fields
            if field in content
        },
        "validation_error_code": feedback["error_code"],
        "validation_errors": list(feedback["errors"]),
    }
