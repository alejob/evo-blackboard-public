from __future__ import annotations

import json

import pytest

from evo_blackboard.agents.local_model import default_gpqa_manifest, prompt_content_hash
from evo_blackboard.benchmarks.gpqa import load_smoke_gpqa
from evo_blackboard.benchmarks.open_ended import TYPE2_PARSER_VERSION, TYPE2_PROMPT_VERSION, TYPE2_VERIFIER_VERSION, load_smoke_type2_problems
from evo_blackboard.genomes.topology import (
    TYPE2_ARTIFACTS,
    make_genome,
    static_topology,
    with_artifact_permissions,
)
from evo_blackboard.metrics.tracing import reconstruct_records
from evo_blackboard.orchestration.synchronous import (
    run_synchronous_problem,
    run_type2_problem,
)


def test_round_snapshot_makes_topology_causally_useful_without_same_round_leakage() -> None:
    problem = load_smoke_gpqa()[0]
    manifest = default_gpqa_manifest(seed=41)
    prompts: list[str] = []

    def completion(prompt: str) -> str:
        prompts.append(prompt)
        if "Node ID: worker_001" in prompt:
            return "B"
        return "A" if "causal_r0_s0_worker_001" in prompt else "B"

    trace = run_synchronous_problem(
        genome=static_topology("chain", node_count=2, seed=41),
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        run_id="causal",
        max_rounds=2,
        max_tokens=4096,
    )

    assert trace.final_candidate is not None
    assert "causal_r0_s0_worker_001" not in prompts[1]
    assert "causal_r0_s0_worker_001" in prompts[3]
    assert "UNVERIFIED_PROPOSAL_NOT_GROUND_TRUTH" in prompts[3]
    assert "You are a fixed Evo-Blackboard worker." in prompts[0]

    disconnected = make_genome(
        genome_id="disconnected",
        node_ids=["worker_001", "worker_002"],
        edges=[],
        seed=42,
        node_count_bounds=(2, 2),
        fixed_node_count=True,
    )
    disconnected_trace = run_synchronous_problem(
        genome=disconnected,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        run_id="no_edges",
        max_rounds=2,
        max_tokens=4096,
    )
    assert disconnected_trace.final_candidate is None


def test_trace_events_are_unique_and_replay_to_final_snapshot() -> None:
    trace = run_synchronous_problem(
        genome=static_topology("chain", node_count=2, seed=43),
        problem=load_smoke_gpqa()[0],
        manifest=default_gpqa_manifest(seed=43),
        completion_fn=lambda _prompt: "B",
        run_id="replay",
        max_rounds=1,
        max_tokens=4096,
    )

    assert len({event.event_id for event in trace.events}) == len(trace.events)
    assert len({event.step for event in trace.events}) == len(trace.events)
    assert any(event.event_type == "worker_call_started" for event in trace.events)
    assert any(event.event_type == "worker_call_completed" for event in trace.events)
    assert reconstruct_records(trace) == sorted(
        trace.records,
        key=lambda record: (record.timestamp, record.record_id),
    )


def test_orchestrator_rejects_prompt_profile_or_hash_drift() -> None:
    problem = load_smoke_gpqa()[0]
    manifest = default_gpqa_manifest(seed=48)
    wrong_profile = static_topology(
        "fully_connected",
        node_count=1,
        seed=48,
        system_prompt_version="worker_prompt_v1",
    )
    with pytest.raises(ValueError, match="node prompt versions"):
        run_synchronous_problem(
            genome=wrong_profile,
            problem=problem,
            manifest=manifest,
            completion_fn=lambda _prompt: "A",
            run_id="prompt_profile_drift",
        )

    wrong_hash = manifest.model_copy(
        update={"prompt_content_hash": "sha256:" + ("0" * 64)}
    )
    with pytest.raises(ValueError, match="prompt_content_hash"):
        run_synchronous_problem(
            genome=static_topology("fully_connected", node_count=1, seed=48),
            problem=problem,
            manifest=wrong_hash,
            completion_fn=lambda _prompt: "A",
            run_id="prompt_hash_drift",
        )

    wrong_parser = manifest.model_copy(update={"parser_version": "parser_v1"})
    with pytest.raises(ValueError, match="parser version"):
        run_synchronous_problem(
            genome=static_topology("fully_connected", node_count=1, seed=48),
            problem=problem,
            manifest=wrong_parser,
            completion_fn=lambda _prompt: "A",
            run_id="parser_version_drift",
        )


def test_over_budget_completion_is_audited_but_not_scored() -> None:
    trace = run_synchronous_problem(
        genome=static_topology("chain", node_count=2, seed=44),
        problem=load_smoke_gpqa()[0],
        manifest=default_gpqa_manifest(seed=44),
        completion_fn=lambda _prompt: "A " * 500,
        run_id="overrun",
        max_rounds=1,
        max_tokens=200,
    )

    assert trace.final_candidate is None
    assert trace.token_usage["budget_overruns"] == 1
    assert trace.token_usage["budget_compliant"] == 0
    completed = [event for event in trace.events if event.event_type == "worker_call_completed"]
    assert completed and completed[0].payload["over_budget"] is True
    assert completed[0].payload["raw_completion"]


def test_type2_independent_generation_uses_round_start_snapshot() -> None:
    problem = load_smoke_type2_problems()[0]
    manifest = default_gpqa_manifest(seed=45).model_copy(
        update={
            "prompt_version": TYPE2_PROMPT_VERSION,
            "prompt_content_hash": prompt_content_hash(TYPE2_PROMPT_VERSION),
            "parser_version": TYPE2_PARSER_VERSION,
            "verifier_version": TYPE2_VERIFIER_VERSION,
        }
    )
    genome = with_artifact_permissions(
        static_topology(
            "fully_connected",
            node_count=2,
            seed=45,
            system_prompt_version=TYPE2_PROMPT_VERSION,
        ),
        TYPE2_ARTIFACTS,
        policy_name="type2",
    )
    prompts: list[str] = []

    def completion(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(
            {
                "claim": "Use deterministic fixtures and external review.",
                "answer_type": "provisional_strategy",
                "supporting_arguments": ["Fixtures make behavior reproducible."],
                "assumptions": ["No correctness oracle is available."],
                "counterarguments": ["Fixtures may be unrepresentative."],
                "uncertainties": ["External validity remains unknown."],
                "suggested_checks": ["Run a documented human review."],
                "source_ids": ["src_smoke_protocol"],
                "confidence": 0.6,
            }
        )

    trace = run_type2_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        run_id="type2_snapshot",
        max_rounds=1,
        max_tokens=4096,
    )

    assert trace.type2_resolution is not None
    assert len(prompts) == 2
    assert "type2_snapshot_r0" not in prompts[1]


def test_worker_failure_returns_an_auditable_failed_trace() -> None:
    def failing_completion(_prompt: str) -> str:
        raise RuntimeError("provider unavailable")

    trace = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=1, seed=46),
        problem=load_smoke_gpqa()[0],
        manifest=default_gpqa_manifest(seed=46),
        completion_fn=failing_completion,
        run_id="failed_call",
        max_rounds=2,
        max_tokens=4096,
    )

    assert trace.final_candidate is None
    assert trace.termination_reason == "worker_call_failed"
    assert trace.token_usage["calls_started"] == 1
    assert trace.token_usage["calls_failed"] == 1
    assert trace.token_usage["calls_completed"] == 0
    assert trace.run_status is not None
    assert trace.run_status.completion_status == "failed"
    failure_events = [
        event for event in trace.events if event.event_type == "worker_call_failed"
    ]
    assert len(failure_events) == 1
    assert failure_events[0].payload["error_type"] == "RuntimeError"
    assert reconstruct_records(trace) == []


def test_type2_worker_failure_preserves_call_log_and_incomplete_package() -> None:
    problem = load_smoke_type2_problems()[0]
    manifest = default_gpqa_manifest(seed=47).model_copy(
        update={
            "prompt_version": TYPE2_PROMPT_VERSION,
            "prompt_content_hash": prompt_content_hash(TYPE2_PROMPT_VERSION),
            "parser_version": TYPE2_PARSER_VERSION,
            "verifier_version": TYPE2_VERIFIER_VERSION,
        }
    )
    genome = with_artifact_permissions(
        static_topology(
            "fully_connected",
            node_count=1,
            seed=47,
            system_prompt_version=TYPE2_PROMPT_VERSION,
        ),
        TYPE2_ARTIFACTS,
        policy_name="type2",
    )
    call_log: list[dict] = []

    def failing_completion(_prompt: str) -> str:
        raise RuntimeError("provider unavailable")

    trace = run_type2_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=failing_completion,
        run_id="type2_failed_call",
        max_rounds=2,
        max_tokens=4096,
        call_logger=call_log.append,
    )

    assert trace.type2_resolution is not None
    assert trace.type2_resolution.primary_claim is None
    assert trace.termination_reason == "worker_call_failed"
    assert trace.run_status is not None
    assert trace.run_status.completion_status == "failed"
    assert [item["event_type"] for item in call_log] == ["call_started", "call_failed"]
    assert reconstruct_records(trace) == sorted(
        trace.records,
        key=lambda record: (record.timestamp, record.record_id),
    )
