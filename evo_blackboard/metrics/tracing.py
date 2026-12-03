from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evo_blackboard.genomes.contracts import (
    BlackboardRecord,
    EvidenceStatus,
    Genome,
    RunTrace,
    Type2ResolutionPackage,
)


def trace_to_json(trace: RunTrace) -> str:
    return json.dumps(trace.model_dump(mode="json"), sort_keys=True, indent=2)


def write_trace(trace: RunTrace, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(trace_to_json(trace), encoding="utf-8")


def read_trace(path: str | Path) -> RunTrace:
    return RunTrace.model_validate_json(Path(path).read_text(encoding="utf-8"))


def reconstruct_records(trace: RunTrace) -> list[BlackboardRecord]:
    """Replay record lifecycle events and verify them against the final snapshot."""

    event_ids = [event.event_id for event in trace.events]
    event_steps = [event.step for event in trace.events]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("trace contains duplicate event IDs")
    if len(event_steps) != len(set(event_steps)):
        raise ValueError("trace contains duplicate event steps")

    record_events = [
        event
        for event in trace.events
        if event.event_type == "record_added" and isinstance(event.payload.get("record"), dict)
    ]
    if not record_events:
        # Backward-compatible read path for legacy snapshots. These traces are
        # readable but are not claimed to be replay-verified.
        return sorted(trace.records, key=lambda record: (record.timestamp, record.record_id))

    state: dict[str, BlackboardRecord] = {}
    for event in sorted(trace.events, key=lambda item: item.step):
        if event.event_type == "record_added":
            raw_record = event.payload.get("record")
            if not isinstance(raw_record, dict):
                raise ValueError(f"record_added event {event.event_id} lacks a full record")
            record = BlackboardRecord.model_validate(raw_record)
            if record.record_id in state:
                raise ValueError(f"duplicate record ID during replay: {record.record_id}")
            state[record.record_id] = record
        elif event.event_type == "evidence_transition":
            record_id = str(event.payload.get("record_id", ""))
            if record_id not in state:
                raise ValueError(f"transition references missing record: {record_id}")
            state[record_id] = state[record_id].model_copy(
                update={"evidence_status": EvidenceStatus(str(event.payload["to"]))}
            )
        elif event.event_type == "invalidation":
            record_id = str(event.payload.get("record_id", ""))
            if record_id not in state:
                raise ValueError(f"invalidation references missing record: {record_id}")
            state[record_id] = state[record_id].model_copy(
                update={"evidence_status": EvidenceStatus(str(event.payload["to"]))}
            )

    reconstructed = sorted(state.values(), key=lambda record: (record.timestamp, record.record_id))
    expected = sorted(trace.records, key=lambda record: (record.timestamp, record.record_id))
    if reconstructed != expected:
        raise ValueError("event replay does not match final blackboard snapshot")
    return reconstructed


def motif_summary(trace: RunTrace) -> dict[str, Any]:
    edges = trace.genome.visibility_graph.edges()
    return {
        "node_count": len(trace.genome.node_ids),
        "directed_edge_count": len(edges),
        "has_cycle_hint": any((target, source) in edges for source, target in edges),
    }


def genome_distance(left: Genome, right: Genome) -> float:
    node_count_distance = abs(len(left.node_ids) - len(right.node_ids)) / max(
        len(left.node_ids),
        len(right.node_ids),
        1,
    )
    left_edges = set(left.visibility_graph.edges())
    right_edges = set(right.visibility_graph.edges())
    edge_union = left_edges | right_edges
    edge_distance = 0.0 if not edge_union else 1.0 - (len(left_edges & right_edges) / len(edge_union))
    return max(0.0, min(1.0, (node_count_distance + edge_distance) / 2.0))


def population_genomic_diversity(population: list[Genome]) -> float:
    if len(population) < 2:
        return 0.0
    ordered = sorted(population, key=lambda genome: genome.genome_id)
    distances: list[float] = []
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            distances.append(genome_distance(left, right))
    return sum(distances) / len(distances) if distances else 0.0


def compute_type2_resolution_metrics(package: Type2ResolutionPackage) -> dict[str, Any]:
    source_ids = {
        source_id
        for entry in package.evidence_ledger
        for source_id in entry.source_ids
    }
    evidence_count = len(package.evidence_ledger)
    primary_count = package.primary_claim.agreement_count if package.primary_claim else 0
    alternative_count = sum(item.agreement_count for item in package.alternatives)
    total_claim_count = primary_count + alternative_count
    disagreement_rate = alternative_count / total_claim_count if total_claim_count else 0.0
    metrics = {
        "provisional_consensus_stability": primary_count / total_claim_count if total_claim_count else 0.0,
        "disagreement_rate": disagreement_rate,
        "unresolved_uncertainty_count": len(package.unresolved_uncertainties),
        "provenance_diversity": (
            len({entry.creator_node_id for entry in package.evidence_ledger}) / evidence_count
            if evidence_count
            else 0.0
        ),
        "source_coverage": len([entry for entry in package.evidence_ledger if entry.source_ids]) / evidence_count if evidence_count else 0.0,
        "source_id_count": len(source_ids),
        "resolution_completeness": _resolution_completeness(package),
        "counterargument_coverage": len(package.counterarguments) / evidence_count if evidence_count else 0.0,
        "suggested_check_coverage": len(package.suggested_checks) / evidence_count if evidence_count else 0.0,
        "adjudication_status": package.status.value,
    }
    metrics.update(package.metrics)
    return metrics


def _resolution_completeness(package: Type2ResolutionPackage) -> float:
    checks = [
        package.primary_claim is not None,
        bool(package.evidence_ledger),
        bool(package.counterarguments),
        bool(package.unresolved_uncertainties),
        bool(package.suggested_checks),
        bool(package.upgrade_path),
    ]
    return sum(1.0 for item in checks if item) / len(checks)


def compute_trace_metrics(trace: RunTrace) -> dict[str, Any]:
    if trace.type2_resolution is not None:
        metrics = compute_type2_resolution_metrics(trace.type2_resolution)
        first_provisional = min(
            (
                record.timestamp
                for record in trace.records
                if record.problem_family == "open_ended"
                and record.artifact_type == "type2_provisional_answer"
                and record.evidence_status
                in {
                    EvidenceStatus.PLAUSIBLE,
                    EvidenceStatus.FORMAT_VALID,
                    EvidenceStatus.VALIDATED,
                }
            ),
            default=None,
        )
        metrics["time_to_provisional_answer"] = first_provisional
        metrics["token_cost"] = trace.token_usage.get("total", 0)
        metrics.update(_coordination_metrics(trace))
        metrics["invalid_evidence_reuse_rate"] = _invalid_evidence_reuse_rate(trace)
        return metrics
    records = trace.records
    candidate_records = [
        record
        for record in records
        if record.creator_node_id in trace.genome.node_ids
        and record.artifact_type in {"gpqa_answer", "color_assignment"}
    ]
    parse_failures = [
        record
        for record in candidate_records
        if not record.validation_state.get("is_syntactically_valid", False)
    ]
    verified = [
        record
        for record in candidate_records
        if record.evidence_status == EvidenceStatus.VERIFIED_CERTIFIED
    ]
    verification_by_record = {
        str(event.payload.get("record_id")): event.payload.get("verification_result")
        for event in trace.events
        if event.event_type == "verification_completed"
        and isinstance(event.payload.get("verification_result"), dict)
    }
    false_positive = [
        record
        for record in verified
        if not bool(
            (verification_by_record.get(record.record_id) or {}).get(
                "is_semantically_correct",
                False,
            )
        )
    ]
    first_verified = min((record.timestamp for record in verified), default=None)
    first_valid = min(
        (
            record.timestamp
            for record in candidate_records
            if record.validation_state.get("is_syntactically_valid", False)
        ),
        default=None,
    )
    split_label = str(trace.problem.raw_input.get("split_label", ""))
    result = {
        "held_out_accuracy": (1.0 if trace.final_candidate else 0.0) if split_label == "held_out" else None,
        "evolution_split_accuracy": (1.0 if trace.final_candidate else 0.0) if split_label == "evolution" else None,
        "token_cost": trace.token_usage.get("total", 0),
        "parse_failure_rate": len(parse_failures) / len(candidate_records) if candidate_records else 0.0,
        "false_positive_rate": len(false_positive) / len(verified) if verified else 0.0,
        "verification_success_rate": len(verified) / len(candidate_records) if candidate_records else 0.0,
        "invalid_evidence_reuse_rate": _invalid_evidence_reuse_rate(trace),
        "time_to_first_verified_candidate": first_verified,
        "time_to_first_valid_candidate": first_valid,
        "final_node_count": len(trace.genome.node_ids),
        "final_directed_edge_count": len(trace.genome.visibility_graph.edges()),
        "motif_summary": motif_summary(trace),
        "transfer_performance": (
            1.0 if trace.final_candidate else 0.0
        ) if "transfer" in trace.run_id else None,
        "budget_compliant": not bool(trace.token_usage.get("budget_overruns", 0)),
    }
    result.update(_agent_organized_graph_coloring_metrics(trace))
    result.update(_coordination_metrics(trace))
    return result


def _invalid_evidence_reuse_rate(trace: RunTrace) -> float:
    readable = 0
    untrusted = 0
    for event in trace.events:
        if event.event_type != "worker_read":
            continue
        labels = event.payload.get("record_labels", {})
        if not isinstance(labels, dict):
            continue
        readable += len(labels)
        untrusted += sum(
            1
            for label in labels.values()
            if "NOT_GROUND_TRUTH" in str(label).upper()
            or "REJECTED" in str(label).upper()
            or "UNVERIFIED" in str(label).upper()
        )
    return untrusted / readable if readable else 0.0


def _agent_organized_graph_coloring_metrics(trace: RunTrace) -> dict[str, Any]:
    actions = [
        event.payload
        for event in trace.events
        if event.event_type == "v11_action_evaluated"
    ]
    if not actions:
        return {}
    verification_events = [
        event.payload
        for event in trace.events
        if event.event_type == "verification_completed"
        and isinstance(event.payload.get("verification_result"), dict)
    ]
    scores = [
        float(payload["verification_result"].get("score", 0.0))
        for payload in verification_events
    ]
    accepted = [payload for payload in actions if payload.get("accepted") is True]
    rejected = [payload for payload in actions if payload.get("accepted") is not True]
    invalid_codes = {
        "INVALID_V11_ACTION_SCHEMA",
        "INVALID_ACTION_DOMAIN",
        "INVALID_COORDINATION_REFERENCES",
        "INVALID_OR_INVISIBLE_PARENT",
        "AUTOMATIC_PARENT_MISMATCH",
    }
    invalid = [
        payload
        for payload in actions
        if invalid_codes.intersection(payload.get("rejection_codes", []))
    ]
    worsening = [
        payload
        for payload in actions
        if isinstance(payload.get("conflict_delta"), int)
        and int(payload["conflict_delta"]) > 0
    ]
    improvements = [
        payload
        for payload in accepted
        if isinstance(payload.get("conflict_delta"), int)
        and int(payload["conflict_delta"]) < 0
    ]
    adoptions = [
        payload for payload in accepted if payload.get("cross_worker_parent_adoption")
    ]
    branch_actions: dict[str, list[dict[str, Any]]] = {}
    worker_actions: dict[str, list[dict[str, Any]]] = {}
    for payload in actions:
        branch_id = payload.get("branch_id")
        node_id = payload.get("node_id")
        if isinstance(branch_id, str):
            branch_actions.setdefault(branch_id, []).append(payload)
        if isinstance(node_id, str):
            worker_actions.setdefault(node_id, []).append(payload)
    final_fingerprint_by_branch = {
        branch_id: next(
            (
                str(payload["coloring_fingerprint"])
                for payload in reversed(payloads)
                if payload.get("accepted")
                and isinstance(payload.get("coloring_fingerprint"), str)
            ),
            None,
        )
        for branch_id, payloads in branch_actions.items()
    }
    converged_fingerprints = {
        fingerprint
        for fingerprint in final_fingerprint_by_branch.values()
        if fingerprint is not None
        and list(final_fingerprint_by_branch.values()).count(fingerprint) > 1
    }
    move_fingerprints = [
        str(payload["move_fingerprint"])
        for payload in actions
        if isinstance(payload.get("move_fingerprint"), str)
    ]
    coloring_fingerprints = [
        str(payload["coloring_fingerprint"])
        for payload in actions
        if isinstance(payload.get("coloring_fingerprint"), str)
    ]
    workers_by_move: dict[str, set[str]] = {}
    workers_by_coloring: dict[str, set[str]] = {}
    for payload in actions:
        node_id = payload.get("node_id")
        move_fingerprint = payload.get("move_fingerprint")
        coloring_fingerprint = payload.get("coloring_fingerprint")
        if isinstance(node_id, str) and isinstance(move_fingerprint, str):
            workers_by_move.setdefault(move_fingerprint, set()).add(node_id)
        if isinstance(node_id, str) and isinstance(coloring_fingerprint, str):
            workers_by_coloring.setdefault(coloring_fingerprint, set()).add(node_id)
    first_certified = min(
        (
            record
            for record in trace.records
            if record.artifact_type == "color_assignment"
            and record.evidence_status == EvidenceStatus.VERIFIED_CERTIFIED
        ),
        key=lambda record: (record.timestamp, record.record_id),
        default=None,
    )
    first_step = int(first_certified.timestamp) if first_certified is not None else None
    calls_to_first = [
        event.payload
        for event in trace.events
        if event.event_type == "worker_call_completed"
        and first_step is not None
        and isinstance(event.payload.get("step"), int)
        and int(event.payload["step"]) <= first_step
    ]
    return {
        "v11_arm": str(actions[0].get("arm")),
        "best_partial_edge_score": max(scores, default=0.0),
        "tokens_to_first_certification": (
            sum(
                int(payload.get("prompt_tokens", 0))
                + int(payload.get("completion_tokens", 0))
                for payload in calls_to_first
            )
            if first_step is not None
            else None
        ),
        "wall_time_to_first_certification_ms": (
            max(
                (
                    float(payload.get("call_finished_offset_ms", 0.0))
                    for payload in calls_to_first
                ),
                default=0.0,
            )
            if first_step is not None
            else None
        ),
        "proposal_count": len(actions),
        "invalid_proposal_count": len(invalid),
        "rejected_proposal_count": len(rejected),
        "repeated_coloring_count": sum(
            1 for payload in actions if payload.get("repeated_coloring")
        ),
        "repeated_move_count": sum(
            1 for payload in actions if payload.get("repeated_move")
        ),
        "worsening_proposal_count": len(worsening),
        "accepted_temporary_regression_count": sum(
            1 for payload in accepted if payload.get("temporary_regression")
        ),
        "recovery_after_regression_count": sum(
            1 for payload in accepted if payload.get("recovered_after_regression")
        ),
        "unique_coloring_count": len(set(coloring_fingerprints)),
        "unique_move_count": len(set(move_fingerprints)),
        "unique_coloring_count_by_worker": {
            node_id: len(
                {
                    str(payload["coloring_fingerprint"])
                    for payload in payloads
                    if isinstance(payload.get("coloring_fingerprint"), str)
                }
            )
            for node_id, payloads in sorted(worker_actions.items())
        },
        "unique_move_count_by_worker": {
            node_id: len(
                {
                    str(payload["move_fingerprint"])
                    for payload in payloads
                    if isinstance(payload.get("move_fingerprint"), str)
                }
            )
            for node_id, payloads in sorted(worker_actions.items())
        },
        "unique_coloring_count_by_branch": {
            branch_id: len(
                {
                    str(payload["coloring_fingerprint"])
                    for payload in payloads
                    if isinstance(payload.get("coloring_fingerprint"), str)
                }
            )
            for branch_id, payloads in sorted(branch_actions.items())
        },
        "unique_move_count_by_branch": {
            branch_id: len(
                {
                    str(payload["move_fingerprint"])
                    for payload in payloads
                    if isinstance(payload.get("move_fingerprint"), str)
                }
            )
            for branch_id, payloads in sorted(branch_actions.items())
        },
        "cross_worker_move_overlap_count": sum(
            1 for workers in workers_by_move.values() if len(workers) > 1
        ),
        "cross_worker_coloring_overlap_count": sum(
            1 for workers in workers_by_coloring.values() if len(workers) > 1
        ),
        "cross_worker_adoption_count": len(adoptions),
        "cross_worker_adoption_improvement_count": sum(
            1
            for payload in adoptions
            if isinstance(payload.get("conflict_delta"), int)
            and int(payload["conflict_delta"]) < 0
        ),
        "branch_creation_count": sum(
            1 for payload in actions if payload.get("branch_created")
        ),
        "branch_survival_count": sum(
            1
            for payloads in branch_actions.values()
            if sum(1 for payload in payloads if payload.get("accepted")) > 1
        ),
        "rollback_count": sum(1 for payload in accepted if payload.get("rollback")),
        "converged_branch_count": sum(
            1
            for fingerprint in final_fingerprint_by_branch.values()
            if fingerprint in converged_fingerprints
        ),
        "move_duplication_rate": (
            1.0 - len(set(move_fingerprints)) / len(move_fingerprints)
            if move_fingerprints
            else 0.0
        ),
        "accepted_improvement_count": len(improvements),
        "accepted_improvements_per_token": (
            len(improvements) / int(trace.token_usage.get("total", 0))
            if int(trace.token_usage.get("total", 0))
            else 0.0
        ),
    }


def _coordination_metrics(trace: RunTrace) -> dict[str, float | int]:
    call_events = [
        event
        for event in trace.events
        if event.event_type in {"worker_call_completed", "worker_call_failed"}
    ]
    model_call_time_sum_ms = sum(
        float(event.payload.get("duration_ms", 0.0))
        for event in call_events
    )
    call_intervals = sorted(
        (
            float(event.payload["call_started_offset_ms"]),
            float(event.payload["call_finished_offset_ms"]),
        )
        for event in call_events
        if isinstance(event.payload.get("call_started_offset_ms"), (int, float))
        and isinstance(event.payload.get("call_finished_offset_ms"), (int, float))
    )
    model_generation_ms = 0.0
    if call_intervals:
        interval_start, interval_end = call_intervals[0]
        for next_start, next_end in call_intervals[1:]:
            if next_start <= interval_end:
                interval_end = max(interval_end, next_end)
                continue
            model_generation_ms += max(0.0, interval_end - interval_start)
            interval_start, interval_end = next_start, next_end
        model_generation_ms += max(0.0, interval_end - interval_start)
    else:
        # Backward compatibility for traces recorded before call intervals.
        model_generation_ms = model_call_time_sum_ms
    round_call_wall_times = [
        float(event.payload.get("duration_ms", 0.0))
        for event in trace.events
        if event.event_type == "worker_round_calls_completed"
    ]
    # The round phase includes global-gate queueing and small dispatch/logging
    # overhead. It is retained separately from actual provider-active time.
    round_call_phase_ms = (
        sum(round_call_wall_times)
        if round_call_wall_times
        else model_generation_ms
    )
    coordination_ms = max(0.0, trace.execution_time_ms - round_call_phase_ms)
    return {
        "coordination_overhead": len(
            [
                event
                for event in trace.events
                if event.event_type
                in {"worker_read", "aggregation", "type2_aggregation", "evidence_transition"}
            ]
        ),
        "model_generation_time_ms": model_generation_ms,
        "model_call_time_sum_ms": model_call_time_sum_ms,
        "round_call_phase_wall_time_ms": round_call_phase_ms,
        "request_queue_wait_time_sum_ms": sum(
            float(event.payload.get("queue_wait_ms", 0.0))
            for event in call_events
        ),
        "coordination_time_ms": coordination_ms,
        "coordination_overhead_ratio": (
            coordination_ms / trace.execution_time_ms if trace.execution_time_ms else 0.0
        ),
    }


def summarize_traces(traces: list[RunTrace]) -> dict[str, Any]:
    metrics = [compute_trace_metrics(trace) for trace in traces]
    count = len(metrics)
    type2 = any(trace.type2_resolution is not None for trace in traces)
    if type2:
        return {
            "run_ids": [trace.run_id for trace in traces],
            "accuracy_reported": False,
            "token_cost": sum(int(item.get("token_cost", 0)) for item in metrics),
            "mean_resolution_completeness": (
                sum(float(item.get("resolution_completeness", 0.0)) for item in metrics) / count
                if count
                else 0.0
            ),
        }
    return {
        "run_ids": [trace.run_id for trace in traces],
        "accuracy": sum(1.0 for trace in traces if trace.final_candidate) / count if count else 0.0,
        "token_cost": sum(item["token_cost"] for item in metrics),
        "verification_success_rate": (
            sum(float(item.get("verification_success_rate", 0.0)) for item in metrics) / count if count else 0.0
        ),
    }
