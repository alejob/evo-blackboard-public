from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from evo_blackboard.agents.local_model import (
    CompletionClient,
    DEFAULT_PARSER_VERSION,
    DEFAULT_VERIFIER_VERSION,
    FixedWorker,
    client_from_manifest,
    manifest_for_recording,
    redact_client_config,
    render_fixed_worker_prompt,
    runtime_provider_metadata,
)
from evo_blackboard.benchmarks.graph_coloring import (
    GraphColoringProblem,
    apply_color_moves,
    derive_color_changes,
    graph_coloring_agent_action_schema,
    parse_graph_coloring_agent_action,
    validate_color_assignment,
    verify_color_assignment,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION,
)
from evo_blackboard.benchmarks.rendering import (
    benchmark_prompt_identity,
    render_benchmark_prompt,
)
from evo_blackboard.blackboard.store import BlackboardStore
from evo_blackboard.genomes.contracts import (
    BlackboardRecord,
    ConcurrencyRuntimeMetadata,
    EvidenceStatus,
    Genome,
    GraphColoringAgentAction,
    RunStatusSnapshot,
    RunTrace,
    ValidationReport,
    WorkerManifest,
)
from evo_blackboard.orchestration.aggregation import aggregate_first_verified
from evo_blackboard.orchestration.concurrency import RequestConcurrencyLimiter
from evo_blackboard.orchestration.retry import RETRY_POLICY_VERSION


@dataclass(frozen=True)
class AgentOrganizedPolicy:
    arm: Literal["v11a", "v11b", "v11c", "v11d"]
    prompt_version: str
    structured_output_policy: str
    agent_selects_parent: bool
    permits_branching: bool
    rejects_repeated_coloring: bool
    static_move_limit: int | None


V11_POLICIES: dict[str, AgentOrganizedPolicy] = {
    "causal_frontier_agent_organized_v11a_static_schema_v1": (
        AgentOrganizedPolicy(
            arm="v11a",
            prompt_version=GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION,
            structured_output_policy="graph_coloring_v11a_static_agent_action_v1",
            agent_selects_parent=False,
            permits_branching=False,
            rejects_repeated_coloring=True,
            static_move_limit=4,
        )
    ),
    "causal_frontier_agent_organized_v11b_parent_choice_v1": (
        AgentOrganizedPolicy(
            arm="v11b",
            prompt_version=GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION,
            structured_output_policy="graph_coloring_v11b_agent_parent_action_v1",
            agent_selects_parent=True,
            permits_branching=False,
            rejects_repeated_coloring=True,
            static_move_limit=4,
        )
    ),
    "causal_frontier_agent_organized_v11c_branching_v1": AgentOrganizedPolicy(
        arm="v11c",
        prompt_version=GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION,
        structured_output_policy="graph_coloring_v11c_branching_action_v1",
        agent_selects_parent=True,
        permits_branching=True,
        rejects_repeated_coloring=True,
        static_move_limit=4,
    ),
    "causal_frontier_agent_organized_v11d_minimal_v1": AgentOrganizedPolicy(
        arm="v11d",
        prompt_version=GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION,
        structured_output_policy="graph_coloring_v11d_minimal_action_v1",
        agent_selects_parent=True,
        permits_branching=True,
        rejects_repeated_coloring=False,
        static_move_limit=None,
    ),
}


def is_agent_organized_policy(context_policy: str) -> bool:
    return context_policy in V11_POLICIES


def run_agent_organized_graph_coloring(
    *,
    genome: Genome,
    problem: GraphColoringProblem,
    manifest: WorkerManifest,
    completion_fn: Callable[[str], str] | None,
    client: CompletionClient | None,
    completion_mode: Literal["fake", "live_ollama", "live_api"],
    run_id: str,
    max_rounds: int,
    max_tokens: int | None,
    execution_protocol: str,
    transitive_visibility: bool,
    budget_prompt_estimator: Literal[
        "legacy_whitespace",
        "conservative_bytes_v1",
    ],
    worker_concurrency_limit: int,
    request_limiter: RequestConcurrencyLimiter | None,
    graph_coloring_additional_instructions: str,
    continue_after_verified: bool,
    no_change_retry_limit: int,
    same_parent_stall_exhaustion_limit: int,
    terminate_on_stalled_parents: bool,
    restart_equal_conflict_min_hamming_distance: int,
    temporary_regression_conflict_limit: int,
) -> RunTrace:
    """Run one V11 arm without importing V10G's trajectory decisions."""

    # Imported lazily by synchronous.run_synchronous_problem. Reusing these
    # mechanical helpers preserves provider retries, stable concurrency, budget
    # accounting, and trace conventions without sharing V10 search logic.
    from evo_blackboard.orchestration.synchronous import (
        PARALLEL_BUDGET_RESERVATION_POLICY,
        _WorkerCallPlan,
        _append_event,
        _budget_prompt_estimate,
        _completion_reservations,
        _execute_worker_wave,
        _resolve_request_limiter,
        _retry_failure_payloads,
        _safe_exception_text,
        _select_v10g_causal_context,
        _validate_worker_contract,
    )

    context_policy = str(genome.aggregation_rules.get("worker_context_selection"))
    try:
        policy = V11_POLICIES[context_policy]
    except KeyError as exc:
        raise ValueError(f"unsupported V11 context policy: {context_policy!r}") from exc
    _validate_agent_organized_configuration(
        genome=genome,
        manifest=manifest,
        policy=policy,
        execution_protocol=execution_protocol,
        transitive_visibility=transitive_visibility,
        worker_concurrency_limit=worker_concurrency_limit,
        no_change_retry_limit=no_change_retry_limit,
        same_parent_stall_exhaustion_limit=same_parent_stall_exhaustion_limit,
        terminate_on_stalled_parents=terminate_on_stalled_parents,
        restart_equal_conflict_min_hamming_distance=(
            restart_equal_conflict_min_hamming_distance
        ),
        temporary_regression_conflict_limit=(
            temporary_regression_conflict_limit
        ),
    )
    _validate_worker_contract(
        genome,
        manifest,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
    )

    started = time.perf_counter()
    task_identity = benchmark_prompt_identity(
        problem,
        graph_coloring_prompt_version=policy.prompt_version,
        graph_coloring_additional_instructions=(
            graph_coloring_additional_instructions
        ),
    )
    base_spec = problem.to_problem_specification()
    raw_input = dict(base_spec.raw_input)
    raw_input.update(
        {
            "additional_task_instructions": graph_coloring_additional_instructions,
            "v11_arm": policy.arm,
            "v11_context_policy": context_policy,
            "temporary_regression_conflict_limit": (
                temporary_regression_conflict_limit
            ),
        }
    )
    spec = base_spec.model_copy(
        update={
            "task_prompt_version": task_identity.version,
            "task_prompt_content_hash": task_identity.content_hash,
            "raw_input": raw_input,
        }
    )
    store = BlackboardStore(genome, transitive_visibility=transitive_visibility)
    worker = FixedWorker(manifest, completion_fn=completion_fn, client=client)
    limiter = _resolve_request_limiter(manifest, request_limiter)
    active_client = client or client_from_manifest(manifest)
    client_config = redact_client_config(active_client.config_snapshot())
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
    all_provider_counts = True
    budget_compliant = True
    budget_exhausted = False
    final_candidate = None
    step = 0
    verification_by_record_id: dict[str, dict[str, Any]] = {}
    seen_coloring_fingerprints: set[str] = set()
    seen_move_fingerprints: set[str] = set()
    branch_ids: set[str] = set()
    branch_best_conflicts: dict[str, int] = {}
    branch_has_regressed: set[str] = set()
    last_feedback: dict[str, dict[str, Any]] = {}
    initiator = str(
        genome.aggregation_rules.get("frontier_initiator_node_id", genome.node_ids[0])
    )
    frontier_inboxes: dict[str, dict[str, str | None]] = {initiator: {}}
    max_moves = min(
        policy.static_move_limit or len(problem.nodes),
        len(problem.nodes),
    )
    response_schema = graph_coloring_agent_action_schema(
        problem,
        max_moves=max_moves,
    )

    _append_event(
        store,
        "v11_policy_configured",
        {
            "arm": policy.arm,
            "context_policy": context_policy,
            "prompt_version": policy.prompt_version,
            "structured_output_policy": policy.structured_output_policy,
            "parent_selection": (
                "agent_selected_visible_parent"
                if policy.agent_selects_parent
                else "v10g_best_plus_hamming_reference"
            ),
            "provider_schema_semantics": "static_structure_and_domain_only_v1",
            "action_selection": "worker_selected_moves_or_restart",
            "max_moves": max_moves,
            "temporary_regression_conflict_limit": (
                temporary_regression_conflict_limit
            ),
            "repeated_coloring_policy": (
                "reject_and_record_negative"
                if policy.rejects_repeated_coloring
                else "measure_only_agent_avoids"
            ),
            "branching": "agent_controlled" if policy.permits_branching else "flat",
        },
    )
    _append_event(
        store,
        "concurrency_configured",
        {
            "execution_protocol": execution_protocol,
            "same_round_worker_limit": worker_concurrency_limit,
            "global_request_limit": limiter.limit,
            "concurrency_scope": "experiment_outbound_model_calls",
            "budget_reservation_policy": PARALLEL_BUDGET_RESERVATION_POLICY,
        },
    )

    round_limit = min(max_rounds, spec.max_steps)
    for round_index in range(round_limit):
        if not frontier_inboxes:
            break
        active_node_ids = sorted(frontier_inboxes)
        current_inboxes = frontier_inboxes
        frontier_inboxes = {}
        round_inputs: list[
            tuple[str, list[BlackboardRecord], list[BlackboardRecord], str, int]
        ] = []
        automatic_parent_by_call: dict[tuple[str, int], BlackboardRecord | None] = {}
        for node_id in active_node_ids:
            readable = [
                record
                for record in store.worker_readable_records(
                    node_id,
                    read_policy="agent_organized_coordination",
                )
                if record.problem_id == spec.problem_id
            ]
            valid_parents = [
                record
                for record in readable
                if _valid_parent_record(record)
            ]
            if policy.agent_selects_parent:
                visible_records = sorted(
                    readable,
                    key=lambda record: (record.timestamp, record.record_id),
                )
                automatic_parent = None
                selection_order = "neutral_timestamp_then_record_id"
            else:
                selected_parents = _select_v10g_causal_context(
                    valid_parents,
                    verification_by_record_id,
                )
                selected_ids = {record.record_id for record in selected_parents}
                visible_records = selected_parents + [
                    record
                    for record in sorted(
                        readable,
                        key=lambda item: (item.timestamp, item.record_id),
                    )
                    if record.record_id not in selected_ids
                    and (
                        record.artifact_type == "coordination_intent"
                        or record.evidence_status == EvidenceStatus.REJECTED
                    )
                ]
                automatic_parent = selected_parents[0] if selected_parents else None
                selection_order = "v10g_best_then_hamming_reference"
            visible = [
                _format_v11_visible_record(
                    record,
                    verification_by_record_id.get(record.record_id),
                )
                for record in visible_records
            ]
            planned_step = step + len(round_inputs)
            task_prompt = render_benchmark_prompt(
                problem,
                visible,
                graph_coloring_prompt_version=policy.prompt_version,
                graph_coloring_additional_instructions=(
                    graph_coloring_additional_instructions
                ),
                graph_coloring_self_validation_feedback=last_feedback.get(node_id),
                graph_coloring_temporary_regression_conflict_limit=(
                    temporary_regression_conflict_limit
                ),
                graph_coloring_agent_action_max_moves=max_moves,
            )
            prompt = render_fixed_worker_prompt(
                task_prompt,
                prompt_version=manifest.prompt_version,
                node_id=node_id,
                step=planned_step,
            )
            round_inputs.append(
                (node_id, visible_records, valid_parents, prompt, planned_step)
            )
            automatic_parent_by_call[(node_id, planned_step)] = automatic_parent
            _append_event(
                store,
                "v11_context_selected",
                {
                    "arm": policy.arm,
                    "wave": round_index,
                    "node_id": node_id,
                    "incoming_packets": current_inboxes.get(node_id, {}),
                    "visible_record_ids": [record.record_id for record in visible_records],
                    "valid_parent_record_ids": [
                        record.record_id for record in valid_parents
                    ],
                    "automatic_parent_record_id": (
                        automatic_parent.record_id if automatic_parent else None
                    ),
                    "selection_order": selection_order,
                },
            )

        prompt_estimates = [
            _budget_prompt_estimate(item[3], budget_prompt_estimator)
            for item in round_inputs
        ]
        remaining = None if max_tokens is None else max_tokens - token_usage["total"]
        reservations, admitted = _completion_reservations(
            prompt_estimates,
            remaining_tokens=remaining,
            configured_completion_limit=manifest.num_predict,
        )
        admitted_inputs = round_inputs[:admitted]
        for node_id, visible, _parents, _prompt, planned_step in round_inputs[admitted:]:
            token_usage["calls_skipped_budget"] += 1
            budget_exhausted = True
            _append_event(
                store,
                "worker_call_skipped_budget",
                {
                    "node_id": node_id,
                    "round": round_index,
                    "step": planned_step,
                    "visible_record_ids": [record.record_id for record in visible],
                    "remaining_tokens": max(0, remaining or 0),
                },
            )
        plans = [
            _WorkerCallPlan(
                node_id=item[0],
                prompt=item[3],
                max_completion_tokens=reservations[index],
                estimated_prompt_tokens=prompt_estimates[index],
                reserved_completion_tokens=reservations[index],
                response_format=response_schema,
            )
            for index, item in enumerate(admitted_inputs)
        ]
        for plan, (_node, visible, _parents, _prompt, planned_step) in zip(
            plans,
            admitted_inputs,
            strict=True,
        ):
            token_usage["calls_started"] += 1
            _append_event(
                store,
                "worker_call_started",
                {
                    "node_id": plan.node_id,
                    "round": round_index,
                    "step": planned_step,
                    "rendered_prompt": plan.prompt,
                    "visible_record_ids": [record.record_id for record in visible],
                    "response_format": response_schema,
                    "estimated_prompt_tokens": plan.estimated_prompt_tokens,
                    "reserved_completion_tokens": plan.reserved_completion_tokens,
                },
            )
        call_phase_started = time.perf_counter()
        outcomes = _execute_worker_wave(
            worker,
            plans,
            worker_concurrency_limit=worker_concurrency_limit,
            request_limiter=limiter,
        )
        accepted_record_by_node: dict[str, str] = {}
        selected_parent_by_node: dict[str, str | None] = {}
        calls_this_round = 0
        for plan, outcome, (
            node_id,
            visible_records,
            valid_parents,
            _prompt,
            planned_step,
        ) in zip(plans, outcomes, admitted_inputs, strict=True):
            token_usage["call_attempts"] += outcome.attempt_count
            token_usage["retry_attempts"] += max(0, outcome.attempt_count - 1)
            if outcome.attempt_count > 1:
                token_usage["calls_retried"] += 1
            failures = _retry_failure_payloads(
                outcome,
                node_id=node_id,
                round_index=round_index,
                planned_step=planned_step,
                run_start=started,
                manifest=manifest,
            )
            for failure in failures if outcome.error is None else failures[:-1]:
                _append_event(store, "worker_call_retry", failure)
            if outcome.error is not None:
                token_usage["calls_failed"] += 1
                if worker.completion_fn is None:
                    token_usage["api_attempts"] += outcome.attempt_count
                failure = failures[-1] if failures else {}
                _append_event(
                    store,
                    "worker_call_failed",
                    {
                        **failure,
                        "node_id": node_id,
                        "round": round_index,
                        "step": planned_step,
                        "error_type": type(outcome.error).__name__,
                        "error": _safe_exception_text(outcome.error, manifest),
                    },
                )
                continue
            report = outcome.report
            if report is None:  # pragma: no cover - retry contract guards this
                raise RuntimeError("successful V11 worker call has no report")
            calls_this_round += 1
            token_usage["calls_completed"] += 1
            token_usage["prompt"] += report.prompt_tokens
            token_usage["completion"] += report.completion_tokens
            token_usage["total"] = token_usage["prompt"] + token_usage["completion"]
            if worker.completion_fn is None:
                token_usage["api_attempts"] += len(outcome.failed_attempts)
                token_usage["api_attempts"] += report.provider_token_usage.get(
                    "api_attempts", 1
                )
            all_provider_counts = (
                all_provider_counts and report.token_count_source == "provider"
            )
            over_budget = max_tokens is not None and token_usage["total"] > max_tokens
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
                    "step": planned_step,
                    "duration_ms": outcome.duration_ms,
                    "queue_wait_ms": outcome.queue_wait_ms,
                    "call_started_offset_ms": (outcome.call_started_at - started) * 1000.0,
                    "call_finished_offset_ms": (outcome.call_finished_at - started) * 1000.0,
                    "rendered_prompt": report.rendered_prompt,
                    "raw_completion": report.raw_response,
                    "prompt_tokens": report.prompt_tokens,
                    "completion_tokens": report.completion_tokens,
                    "token_count_source": report.token_count_source,
                    "provider_token_usage": report.provider_token_usage,
                    "attempt_count": outcome.attempt_count,
                    "retry_count": max(0, outcome.attempt_count - 1),
                    "retry_policy_version": RETRY_POLICY_VERSION,
                    "response_format": response_schema,
                    "over_budget": over_budget,
                },
            )
            step = max(step, planned_step + 1)
            if over_budget:
                continue

            parsed, syntax_validation = parse_graph_coloring_agent_action(
                report.raw_response,
                problem,
                max_moves=max_moves,
            )
            evaluation = _evaluate_agent_action(
                parsed=parsed,
                syntax_validation=syntax_validation,
                problem=problem,
                policy=policy,
                node_id=node_id,
                visible_records=visible_records,
                valid_parents=valid_parents,
                automatic_parent=automatic_parent_by_call[(node_id, planned_step)],
                verification_by_record_id=verification_by_record_id,
                seen_coloring_fingerprints=seen_coloring_fingerprints,
                seen_move_fingerprints=seen_move_fingerprints,
                temporary_regression_conflict_limit=(
                    temporary_regression_conflict_limit
                ),
                branch_ids=branch_ids,
                branch_best_conflicts=branch_best_conflicts,
                branch_has_regressed=branch_has_regressed,
            )
            selected_parent_by_node[node_id] = (
                evaluation.parent.record_id if evaluation.parent else None
            )
            coordination_record = _record_coordination(
                store=store,
                run_id=run_id,
                round_index=round_index,
                step=planned_step,
                node_id=node_id,
                problem=problem,
                parsed=parsed,
                visible_records=visible_records,
                reference_errors=evaluation.reference_errors,
            )
            content = evaluation.content
            if coordination_record is not None:
                content["coordination_record_id"] = coordination_record.record_id
            parent_ids = [
                item
                for item in [
                    evaluation.parent.record_id if evaluation.parent else None,
                    coordination_record.record_id if coordination_record else None,
                ]
                if item is not None
            ]
            dependency_ids = [
                record_id
                for record_id in evaluation.dependency_record_ids
                if record_id in store.records
                and store.get_record(record_id).evidence_status
                == EvidenceStatus.VERIFIED_CERTIFIED
            ]
            if (
                evaluation.parent is not None
                and evaluation.parent.evidence_status
                == EvidenceStatus.VERIFIED_CERTIFIED
                and evaluation.parent.record_id not in dependency_ids
            ):
                dependency_ids.append(evaluation.parent.record_id)
            record = BlackboardRecord(
                record_id=f"{run_id}_r{round_index}_s{planned_step}_{node_id}",
                parent_ids=parent_ids,
                creator_node_id=node_id,
                artifact_type="color_assignment",
                content=content,
                evidence_status=EvidenceStatus.DRAFT,
                dependencies=dependency_ids,
                confidence=(
                    parsed.coordination.confidence if parsed is not None else 0.0
                ),
                timestamp=float(planned_step),
                invalidation_rules={},
                problem_family="graph_coloring",
                problem_id=problem.problem_id,
                validation_state={
                    **syntax_validation.model_dump(mode="json"),
                    "institutionally_valid": evaluation.accepted,
                    "institutional_errors": evaluation.rejection_errors,
                },
                failed_attempt_metadata=(
                    {}
                    if evaluation.accepted
                    else {
                        "raw_response": report.raw_response,
                        "rejection_codes": evaluation.rejection_codes,
                    }
                ),
                unresolved_dependency_metadata={
                    "negative_evidence_record_ids": evaluation.negative_record_ids,
                    "unverified_parent_record_id": (
                        evaluation.parent.record_id
                        if evaluation.parent is not None
                        and evaluation.parent.evidence_status
                        != EvidenceStatus.VERIFIED_CERTIFIED
                        else None
                    ),
                },
            )
            store.add_record(record)
            _append_event(
                store,
                "validation_completed",
                {
                    "record_id": record.record_id,
                    "validation_report": record.validation_state,
                },
            )
            _append_event(
                store,
                "verification_completed",
                {
                    "record_id": record.record_id,
                    "verification_result": evaluation.verification.model_dump(mode="json"),
                },
            )
            verification_by_record_id[record.record_id] = (
                evaluation.verification.model_dump(mode="json")
            )
            _append_event(
                store,
                "v11_action_evaluated",
                {
                    "arm": policy.arm,
                    "record_id": record.record_id,
                    "node_id": node_id,
                    "round": round_index,
                    "step": planned_step,
                    "branch_id": evaluation.branch_id,
                    "branch_created": evaluation.branch_created,
                    "parent_record_id": (
                        evaluation.parent.record_id if evaluation.parent else None
                    ),
                    "parent_selected_by": (
                        "worker" if policy.agent_selects_parent else "python_reference"
                    ),
                    "cross_worker_parent_adoption": evaluation.cross_worker_adoption,
                    "rollback": evaluation.rollback,
                    "action_kind": evaluation.action_kind,
                    "move_fingerprint": evaluation.move_fingerprint,
                    "repeated_move": evaluation.repeated_move,
                    "coloring_fingerprint": evaluation.coloring_fingerprint,
                    "repeated_coloring": evaluation.repeated_coloring,
                    "parent_conflict_count": evaluation.parent_conflict_count,
                    "candidate_conflict_count": evaluation.candidate_conflict_count,
                    "conflict_delta": evaluation.conflict_delta,
                    "temporary_regression": evaluation.temporary_regression,
                    "recovered_after_regression": evaluation.recovered_after_regression,
                    "accepted": evaluation.accepted,
                    "rejection_codes": evaluation.rejection_codes,
                    "negative_evidence_record_ids": evaluation.negative_record_ids,
                    "dependency_record_ids": evaluation.dependency_record_ids,
                    "avoidance_followed": evaluation.avoidance_followed,
                },
            )
            if evaluation.accepted:
                store.transition(record.record_id, EvidenceStatus.FORMAT_VALID)
                accepted_record_by_node[node_id] = record.record_id
                last_feedback.pop(node_id, None)
                if evaluation.verification.is_semantically_correct:
                    store.transition(
                        record.record_id,
                        EvidenceStatus.VERIFIED_CERTIFIED,
                    )
            else:
                store.transition(record.record_id, EvidenceStatus.REJECTED)
                last_feedback[node_id] = {
                    "error_codes": evaluation.rejection_codes,
                    "errors": evaluation.rejection_errors,
                    "parent_record_id": (
                        evaluation.parent.record_id if evaluation.parent else None
                    ),
                }

        _append_event(
            store,
            "worker_round_calls_completed",
            {
                "round": round_index,
                "execution_protocol": execution_protocol,
                "duration_ms": (time.perf_counter() - call_phase_started) * 1000.0,
                "calls_started": len(plans),
                "calls_completed": calls_this_round,
                "same_round_worker_limit": worker_concurrency_limit,
                "global_request_limit": limiter.limit,
            },
        )
        routed_packets: list[dict[str, Any]] = []
        for source_node_id in active_node_ids:
            routed_record_id = accepted_record_by_node.get(source_node_id) or (
                selected_parent_by_node.get(source_node_id)
            )
            for target_node_id in sorted(
                genome.visibility_graph.adjacency.get(source_node_id, {})
            ):
                frontier_inboxes.setdefault(target_node_id, {})[
                    source_node_id
                ] = routed_record_id
                packet = {
                    "wave": round_index,
                    "source_node_id": source_node_id,
                    "target_node_id": target_node_id,
                    "record_id": routed_record_id,
                    "accepted_new_record": source_node_id in accepted_record_by_node,
                    "pass_through": source_node_id not in accepted_record_by_node,
                }
                routed_packets.append(packet)
                _append_event(store, "causal_frontier_packet_routed", packet)
        _append_event(
            store,
            "causal_frontier_wave_committed",
            {
                "wave": round_index,
                "active_node_ids": active_node_ids,
                "accepted_record_ids": accepted_record_by_node,
                "routed_packets": routed_packets,
                "next_active_node_ids": sorted(frontier_inboxes),
                "frontier_exhausted": not frontier_inboxes,
            },
        )
        final_candidate, aggregation_event = aggregate_first_verified(
            store,
            problem_id=problem.problem_id,
            artifact_type="color_assignment",
            run_id=run_id,
        )
        store.events.append(aggregation_event)
        if (
            (final_candidate is not None and not continue_after_verified)
            or token_usage["calls_failed"] > 0
            or budget_exhausted
            or (max_tokens is not None and token_usage["total"] >= max_tokens)
            or calls_this_round == 0
        ):
            break

    token_usage["budget_compliant"] = int(budget_compliant)
    if final_candidate is not None and not continue_after_verified:
        termination_reason = "verified_candidate"
    elif token_usage["budget_overruns"]:
        termination_reason = "token_budget_overrun"
    elif token_usage["calls_failed"]:
        termination_reason = "worker_call_failed"
    elif budget_exhausted or (
        max_tokens is not None and token_usage["total"] >= max_tokens
    ):
        termination_reason = "token_budget_exhausted"
    elif not frontier_inboxes:
        termination_reason = "causal_frontier_exhausted"
    elif final_candidate is not None:
        termination_reason = "max_rounds_exhausted_after_verified"
    else:
        termination_reason = "max_rounds_exhausted"
    elapsed_ms = (time.perf_counter() - started) * 1000.0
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
        token_count_source=(
            "provider"
            if all_provider_counts and token_usage["total"] > 0
            else "estimated"
        ),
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
                limiter.limit,
            ),
            global_request_limit=limiter.limit,
            global_peak_in_flight=limiter.peak,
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
        token_budget_overrun=(
            max(0, token_usage["total"] - max_tokens)
            if max_tokens is not None
            else 0
        ),
        termination_reason=termination_reason,
    )


def _validate_agent_organized_configuration(
    *,
    genome: Genome,
    manifest: WorkerManifest,
    policy: AgentOrganizedPolicy,
    execution_protocol: str,
    transitive_visibility: bool,
    worker_concurrency_limit: int,
    no_change_retry_limit: int,
    same_parent_stall_exhaustion_limit: int,
    terminate_on_stalled_parents: bool,
    restart_equal_conflict_min_hamming_distance: int,
    temporary_regression_conflict_limit: int,
) -> None:
    if manifest.structured_output_policy != policy.structured_output_policy:
        raise ValueError(
            "V11 structured_output_policy does not match context policy: "
            f"expected {policy.structured_output_policy!r}"
        )
    if execution_protocol != "causal_frontier_rounds":
        raise ValueError("V11 requires causal_frontier_rounds")
    if not transitive_visibility:
        raise ValueError("V11 requires transitive_visibility=True")
    if worker_concurrency_limit != len(genome.node_ids):
        raise ValueError("V11 worker concurrency must equal worker count")
    if manifest.concurrency_limit != len(genome.node_ids):
        raise ValueError("V11 manifest concurrency must equal worker count")
    if terminate_on_stalled_parents:
        raise ValueError("V11 requires terminate_on_stalled_parents=False")
    if no_change_retry_limit or same_parent_stall_exhaustion_limit:
        raise ValueError(
            "V11 records rejected actions as negative evidence and disables "
            "same-parent proposal retries/stage exhaustion"
        )
    if restart_equal_conflict_min_hamming_distance:
        raise ValueError("V11 does not use Python restart-distance selection")
    if policy.arm in {"v11a", "v11b"} and temporary_regression_conflict_limit:
        raise ValueError("V11A/V11B require zero temporary regression allowance")
    if policy.arm in {"v11c", "v11d"} and temporary_regression_conflict_limit < 1:
        raise ValueError("V11C/V11D require a positive temporary regression bound")
    scheduled = [node for group in genome.schedule.execution_order for node in group]
    if len(scheduled) != len(genome.node_ids) or set(scheduled) != set(genome.node_ids):
        raise ValueError("V11 schedule must contain every worker exactly once")
    if "coordination_intent" not in {
        artifact
        for node_id in genome.node_ids
        for artifact in genome.read_permissions.get(node_id, [])
    }:
        raise ValueError("V11 genome must expose coordination_intent read permissions")


@dataclass
class _ActionEvaluation:
    content: dict[str, Any]
    verification: Any
    accepted: bool
    rejection_codes: list[str]
    rejection_errors: list[str]
    reference_errors: list[str]
    parent: BlackboardRecord | None
    dependency_record_ids: list[str]
    negative_record_ids: list[str]
    branch_id: str | None
    branch_created: bool
    action_kind: str | None
    move_fingerprint: str | None
    repeated_move: bool
    coloring_fingerprint: str | None
    repeated_coloring: bool
    parent_conflict_count: int | None
    candidate_conflict_count: int | None
    conflict_delta: int | None
    temporary_regression: bool
    recovered_after_regression: bool
    cross_worker_adoption: bool
    rollback: bool
    avoidance_followed: bool | None


def _evaluate_agent_action(
    *,
    parsed: GraphColoringAgentAction | None,
    syntax_validation: ValidationReport,
    problem: GraphColoringProblem,
    policy: AgentOrganizedPolicy,
    node_id: str,
    visible_records: list[BlackboardRecord],
    valid_parents: list[BlackboardRecord],
    automatic_parent: BlackboardRecord | None,
    verification_by_record_id: dict[str, dict[str, Any]],
    seen_coloring_fingerprints: set[str],
    seen_move_fingerprints: set[str],
    temporary_regression_conflict_limit: int,
    branch_ids: set[str],
    branch_best_conflicts: dict[str, int],
    branch_has_regressed: set[str],
) -> _ActionEvaluation:
    if parsed is None:
        verification = verify_color_assignment(problem, None)
        return _ActionEvaluation(
            content={
                "validation_error_code": "INVALID_V11_ACTION_SCHEMA",
                "validation_errors": syntax_validation.errors,
            },
            verification=verification,
            accepted=False,
            rejection_codes=["INVALID_V11_ACTION_SCHEMA"],
            rejection_errors=list(syntax_validation.errors),
            reference_errors=list(syntax_validation.errors),
            parent=None,
            dependency_record_ids=[],
            negative_record_ids=[],
            branch_id=None,
            branch_created=False,
            action_kind=None,
            move_fingerprint=None,
            repeated_move=False,
            coloring_fingerprint=None,
            repeated_coloring=False,
            parent_conflict_count=None,
            candidate_conflict_count=None,
            conflict_delta=None,
            temporary_regression=False,
            recovered_after_regression=False,
            cross_worker_adoption=False,
            rollback=False,
            avoidance_followed=None,
        )

    coordination = parsed.coordination
    visible_by_id = {record.record_id: record for record in visible_records}
    valid_parent_by_id = {record.record_id: record for record in valid_parents}
    reference_errors: list[str] = []
    rejection_codes: list[str] = []
    rejection_errors: list[str] = []
    requested_parent_id = coordination.parent_record_id
    if policy.agent_selects_parent:
        parent = (
            valid_parent_by_id.get(requested_parent_id)
            if requested_parent_id is not None
            else None
        )
        if valid_parents and parent is None:
            rejection_codes.append("INVALID_OR_INVISIBLE_PARENT")
            rejection_errors.append(
                "parent_record_id must name a visible syntax-valid non-rejected coloring"
            )
        if not valid_parents and requested_parent_id is not None:
            rejection_codes.append("INVALID_OR_INVISIBLE_PARENT")
            rejection_errors.append("no visible valid parent exists")
    else:
        parent = automatic_parent
        expected_parent_id = parent.record_id if parent is not None else None
        if requested_parent_id != expected_parent_id:
            rejection_codes.append("AUTOMATIC_PARENT_MISMATCH")
            rejection_errors.append("V11A action did not reference PRIMARY_PARENT")

    dependency_ids = list(coordination.dependency_record_ids)
    negative_ids = list(coordination.negative_evidence_record_ids)
    for record_id in dependency_ids:
        record = visible_by_id.get(record_id)
        if record is None:
            reference_errors.append(f"dependency {record_id!r} is not visible")
        elif record.evidence_status == EvidenceStatus.REJECTED:
            reference_errors.append(f"dependency {record_id!r} is rejected")
    for record_id in negative_ids:
        record = visible_by_id.get(record_id)
        if record is None:
            reference_errors.append(f"negative evidence {record_id!r} is not visible")
        elif record.evidence_status != EvidenceStatus.REJECTED:
            reference_errors.append(
                f"negative evidence {record_id!r} is not a rejected record"
            )
    if "INVALID_OR_INVISIBLE_PARENT" in rejection_codes or (
        "AUTOMATIC_PARENT_MISMATCH" in rejection_codes
    ):
        reference_errors.append("parent_record_id is not an eligible visible parent")
    invalid_focus = sorted(set(coordination.focus_nodes) - set(problem.nodes))
    if invalid_focus:
        reference_errors.append(f"focus_nodes contains unknown nodes: {invalid_focus}")
    if reference_errors:
        rejection_codes.append("INVALID_COORDINATION_REFERENCES")
        rejection_errors.extend(reference_errors)
    if not policy.permits_branching and coordination.requested_action in {
        "create_branch",
        "rollback",
    }:
        rejection_codes.append("BRANCH_ACTION_NOT_ENABLED")
        rejection_errors.append(
            f"{coordination.requested_action} is enabled only in V11C/V11D"
        )

    colors: dict[str, int] | None
    action_validation: ValidationReport
    if parsed.action_kind == "moves":
        colors, action_validation = apply_color_moves(
            parent.content.get("colors") if parent is not None else None,
            [move.model_dump(mode="json") for move in parsed.moves],
            color_count=problem.color_count,
            min_moves=1,
            max_moves=len(problem.nodes),
        )
    else:
        colors = parsed.colors
        action_validation = validate_color_assignment(problem, colors)
    if not action_validation.is_syntactically_valid:
        rejection_codes.append("INVALID_ACTION_DOMAIN")
        rejection_errors.extend(action_validation.errors)
    colors_validation = validate_color_assignment(problem, colors)
    if not colors_validation.is_syntactically_valid:
        if "INVALID_ACTION_DOMAIN" not in rejection_codes:
            rejection_codes.append("INVALID_ACTION_DOMAIN")
            rejection_errors.extend(colors_validation.errors)
        verification = verify_color_assignment(problem, None)
    else:
        verification = verify_color_assignment(problem, colors)

    parent_conflict_count = _conflict_count(
        verification_by_record_id.get(parent.record_id) if parent else None
    )
    candidate_conflict_count = _conflict_count(
        verification.model_dump(mode="json")
    )
    conflict_delta = (
        candidate_conflict_count - parent_conflict_count
        if parent_conflict_count is not None and candidate_conflict_count is not None
        else None
    )
    unchanged = (
        parent is not None
        and isinstance(colors, dict)
        and colors == parent.content.get("colors")
    )
    if unchanged:
        rejection_codes.append("UNCHANGED_PARENT")
        rejection_errors.append("candidate coloring is identical to its parent")
    if (
        conflict_delta is not None
        and conflict_delta > temporary_regression_conflict_limit
    ):
        rejection_codes.append("REGRESSION_BOUND_EXCEEDED")
        rejection_errors.append(
            "candidate exceeds the parent conflict count by "
            f"{conflict_delta}; limit={temporary_regression_conflict_limit}"
        )
    coloring_fingerprint = (
        _coloring_fingerprint(colors) if isinstance(colors, dict) else None
    )
    repeated_coloring = (
        coloring_fingerprint in seen_coloring_fingerprints
        if coloring_fingerprint is not None
        else False
    )
    if coloring_fingerprint is not None:
        seen_coloring_fingerprints.add(coloring_fingerprint)
    if policy.rejects_repeated_coloring and repeated_coloring:
        rejection_codes.append("REPEATED_COLORING")
        rejection_errors.append("candidate coloring was already attempted")
    move_fingerprint = _move_fingerprint(parsed, parent)
    repeated_move = (
        move_fingerprint in seen_move_fingerprints
        if move_fingerprint is not None
        else False
    )
    if move_fingerprint is not None:
        seen_move_fingerprints.add(move_fingerprint)
    attempted_moves = {
        (move.node, move.new_color) for move in parsed.moves
    }
    avoided_moves = {
        (move.node, move.new_color) for move in coordination.avoid_moves
    }
    avoidance_followed = (
        not bool(attempted_moves & avoided_moves)
        if parsed.action_kind == "moves"
        else None
    )
    branch_id = coordination.branch_id
    branch_created = branch_id not in branch_ids
    branch_ids.add(branch_id)
    latest_valid_timestamp = max(
        (record.timestamp for record in valid_parents),
        default=None,
    )
    rollback = (
        coordination.requested_action == "rollback"
        and parent is not None
        and latest_valid_timestamp is not None
        and parent.timestamp < latest_valid_timestamp
    )
    temporary_regression = conflict_delta is not None and conflict_delta > 0
    previous_branch_best = branch_best_conflicts.get(branch_id)
    recovered_after_regression = (
        branch_id in branch_has_regressed
        and candidate_conflict_count is not None
        and previous_branch_best is not None
        and candidate_conflict_count <= previous_branch_best
    )
    accepted = not rejection_codes
    if accepted and candidate_conflict_count is not None:
        if temporary_regression:
            branch_has_regressed.add(branch_id)
        branch_best_conflicts[branch_id] = min(
            previous_branch_best
            if previous_branch_best is not None
            else candidate_conflict_count,
            candidate_conflict_count,
        )
    content = {
        "colors": colors,
        "changes": derive_color_changes(
            parent.content.get("colors") if parent is not None else None,
            colors,
        )
        if isinstance(colors, dict)
        else [],
        "moves": [move.model_dump(mode="json") for move in parsed.moves],
        "action_kind": parsed.action_kind,
        "coordination": coordination.model_dump(mode="json"),
        "branch_id": branch_id,
        "parent_record_id": parent.record_id if parent is not None else None,
        "parent_conflict_count": parent_conflict_count,
        "candidate_conflict_count": candidate_conflict_count,
        "temporary_regression": temporary_regression,
        "repeated_coloring": repeated_coloring,
        "repeated_move": repeated_move,
    }
    if rejection_codes:
        content.update(
            {
                "validation_error_code": rejection_codes[0],
                "validation_errors": rejection_errors,
            }
        )
    return _ActionEvaluation(
        content=content,
        verification=verification,
        accepted=accepted,
        rejection_codes=rejection_codes,
        rejection_errors=rejection_errors,
        reference_errors=reference_errors,
        parent=parent,
        dependency_record_ids=dependency_ids,
        negative_record_ids=negative_ids,
        branch_id=branch_id,
        branch_created=branch_created,
        action_kind=parsed.action_kind,
        move_fingerprint=move_fingerprint,
        repeated_move=repeated_move,
        coloring_fingerprint=coloring_fingerprint,
        repeated_coloring=repeated_coloring,
        parent_conflict_count=parent_conflict_count,
        candidate_conflict_count=candidate_conflict_count,
        conflict_delta=conflict_delta,
        temporary_regression=temporary_regression,
        recovered_after_regression=recovered_after_regression,
        cross_worker_adoption=(
            parent is not None and parent.creator_node_id != node_id
        ),
        rollback=rollback,
        avoidance_followed=avoidance_followed,
    )


def _record_coordination(
    *,
    store: BlackboardStore,
    run_id: str,
    round_index: int,
    step: int,
    node_id: str,
    problem: GraphColoringProblem,
    parsed: GraphColoringAgentAction | None,
    visible_records: list[BlackboardRecord],
    reference_errors: list[str],
) -> BlackboardRecord | None:
    if parsed is None:
        return None
    visible_by_id = {record.record_id: record for record in visible_records}
    dependencies = (
        []
        if reference_errors
        else list(parsed.coordination.dependency_record_ids)
    )
    record = BlackboardRecord(
        record_id=f"{run_id}_r{round_index}_s{step}_{node_id}_coordination",
        parent_ids=[
            record_id
            for record_id in [parsed.coordination.parent_record_id, *dependencies]
            if record_id in visible_by_id
        ],
        creator_node_id=node_id,
        artifact_type="coordination_intent",
        content=parsed.coordination.model_dump(mode="json"),
        evidence_status=EvidenceStatus.DRAFT,
        dependencies=dependencies,
        confidence=parsed.coordination.confidence,
        timestamp=float(step) - 0.25,
        invalidation_rules={},
        problem_family="graph_coloring",
        problem_id=problem.problem_id,
        validation_state={
            "is_syntactically_valid": not reference_errors,
            "errors": reference_errors,
        },
        failed_attempt_metadata=(
            {} if not reference_errors else {"reference_errors": reference_errors}
        ),
        unresolved_dependency_metadata={
            "negative_evidence_record_ids": (
                parsed.coordination.negative_evidence_record_ids
            )
        },
    )
    store.add_record(record)
    store.transition(
        record.record_id,
        EvidenceStatus.PLAUSIBLE if not reference_errors else EvidenceStatus.REJECTED,
    )
    return store.get_record(record.record_id)


def _format_v11_visible_record(
    record: BlackboardRecord,
    verification: dict[str, Any] | None,
) -> dict[str, Any]:
    if record.evidence_status == EvidenceStatus.VERIFIED_CERTIFIED:
        label = "VERIFIED_CERTIFIED_GROUND_TRUTH"
    elif record.evidence_status == EvidenceStatus.REJECTED:
        label = "NEGATIVE_REJECTED_RECORD_NOT_GROUND_TRUTH"
    elif record.evidence_status == EvidenceStatus.PLAUSIBLE:
        label = "COORDINATION_INTENT_NOT_GROUND_TRUTH"
    else:
        label = "UNVERIFIED_PROPOSAL_NOT_GROUND_TRUTH"
    content_fields = (
        ("branch_id", "parent_record_id", "colors", "changes", "moves", "action_kind")
        if record.artifact_type == "color_assignment"
        else (
            "branch_id",
            "parent_record_id",
            "focus_nodes",
            "avoid_moves",
            "negative_evidence_record_ids",
            "requested_action",
            "branch_objective",
            "confidence",
            "dependency_record_ids",
        )
    )
    projection: dict[str, Any] = {
        "record_id": record.record_id,
        "creator_node_id": record.creator_node_id,
        "artifact_type": record.artifact_type,
        "evidence_status": record.evidence_status.value,
        "label": label,
        "content": {
            key: record.content[key] for key in content_fields if key in record.content
        },
        "confidence": record.confidence,
    }
    if verification is not None:
        projection["checker_result"] = {
            "is_semantically_correct": verification.get("is_semantically_correct"),
            "score": verification.get("score"),
            "feedback_details": {
                "conflicts": verification.get("feedback_details", {}).get(
                    "conflicts", []
                )
            },
        }
    return projection


def _valid_parent_record(record: BlackboardRecord) -> bool:
    return (
        record.artifact_type == "color_assignment"
        and record.evidence_status != EvidenceStatus.REJECTED
        and record.validation_state.get("is_syntactically_valid") is True
        and record.validation_state.get("institutionally_valid", True) is True
        and isinstance(record.content.get("colors"), dict)
    )


def _conflict_count(verification: dict[str, Any] | None) -> int | None:
    if not isinstance(verification, dict):
        return None
    conflicts = verification.get("feedback_details", {}).get("conflicts")
    return len(conflicts) if isinstance(conflicts, list) else None


def _coloring_fingerprint(colors: dict[str, int]) -> str:
    canonical = json.dumps(colors, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _move_fingerprint(
    action: GraphColoringAgentAction,
    parent: BlackboardRecord | None,
) -> str | None:
    if action.action_kind != "moves":
        return None
    payload = {
        "parent_record_id": parent.record_id if parent is not None else None,
        "moves": sorted(
            (move.node, move.new_color) for move in action.moves
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
