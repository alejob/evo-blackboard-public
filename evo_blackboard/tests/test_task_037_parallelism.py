from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from pathlib import Path

import pytest
from pydantic import ValidationError

from evo_blackboard.experiments import smoke as smoke_module
from evo_blackboard.agents.local_model import (
    CompletionResponse,
    default_gpqa_manifest,
    prompt_content_hash,
)
from evo_blackboard.benchmarks.gpqa import load_smoke_gpqa
from evo_blackboard.benchmarks.open_ended import (
    TYPE2_PARSER_VERSION,
    TYPE2_PROMPT_VERSION,
    TYPE2_VERIFIER_VERSION,
    load_smoke_type2_problems,
)
from evo_blackboard.baselines.solo import SoloBaselineResult, run_solo_baseline
from evo_blackboard.experiments.graph_coloring_study import (
    DEFAULT_STUDY_CONFIG,
    build_study_plan,
    load_graph_coloring_study,
)
from evo_blackboard.experiments.smoke import (
    _map_population,
    _parallel_evaluation_limit,
    _run_matched_baselines,
    load_experiment_config,
    run_evolution_smoke,
    run_type2_experiment,
)
from evo_blackboard.genomes.contracts import (
    ExecutionProtocolConfig,
    WorkerBackendConfig,
)
from evo_blackboard.genomes.topology import (
    TYPE2_ARTIFACTS,
    static_topology,
    with_artifact_permissions,
)
from evo_blackboard.metrics.tracing import compute_trace_metrics
from evo_blackboard.orchestration.concurrency import RequestConcurrencyLimiter
from evo_blackboard.orchestration.synchronous import (
    run_synchronous_problem,
    run_type2_problem,
)


def _prompt_node_id(prompt: str) -> str:
    for node_id in ("worker_001", "worker_002"):
        if f"Node ID: {node_id}" in prompt or f"node_id={node_id}" in prompt:
            return node_id
    raise AssertionError("test prompt did not contain a known worker node ID")


def _gpqa_manifest(seed: int, concurrency_limit: int = 1):
    return default_gpqa_manifest(seed=seed).model_copy(
        update={"concurrency_limit": concurrency_limit}
    )


def _type2_manifest(seed: int, concurrency_limit: int = 1):
    return default_gpqa_manifest(seed=seed).model_copy(
        update={
            "concurrency_limit": concurrency_limit,
            "prompt_version": TYPE2_PROMPT_VERSION,
            "prompt_content_hash": prompt_content_hash(TYPE2_PROMPT_VERSION),
            "parser_version": TYPE2_PARSER_VERSION,
            "verifier_version": TYPE2_VERIFIER_VERSION,
        }
    )


def _type2_payload() -> str:
    return json.dumps(
        {
            "claim": "Use deterministic fixtures and independent review.",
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


def test_same_round_calls_overlap_but_commit_in_planned_node_order() -> None:
    barrier = threading.Barrier(2)
    worker_two_finished = threading.Event()
    lock = threading.Lock()
    active = 0
    peak = 0

    def completion(prompt: str) -> str:
        nonlocal active, peak
        node_id = _prompt_node_id(prompt)
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=2.0)
            if node_id == "worker_001":
                assert worker_two_finished.wait(timeout=2.0)
            else:
                worker_two_finished.set()
            return "B"
        finally:
            with lock:
                active -= 1

    limiter = RequestConcurrencyLimiter(2)
    trace = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=2, seed=3701),
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3701, 2),
        completion_fn=completion,
        run_id="parallel_order",
        max_rounds=1,
        max_tokens=4096,
        worker_concurrency_limit=2,
        request_limiter=limiter,
    )

    assert peak == limiter.peak == 2
    completed_events = [
        event
        for event in trace.events
        if event.event_type == "worker_call_completed"
    ]
    assert [event.payload["node_id"] for event in completed_events] == [
        "worker_001",
        "worker_002",
    ]
    assert max(
        float(event.payload["call_started_offset_ms"])
        for event in completed_events
    ) < min(
        float(event.payload["call_finished_offset_ms"])
        for event in completed_events
    )
    assert [record.creator_node_id for record in trace.records] == [
        "worker_001",
        "worker_002",
    ]
    assert trace.concurrency is not None
    assert trace.concurrency.same_round_worker_limit == 2
    assert trace.concurrency.effective_same_round_worker_limit == 2
    assert trace.concurrency.global_peak_in_flight == 2
    assert (
        trace.concurrency.global_peak_snapshot_scope
        == "shared_experiment_limiter_at_trace_completion"
    )
    metrics = compute_trace_metrics(trace)
    round_wall_ms = sum(
        float(event.payload["duration_ms"])
        for event in trace.events
        if event.event_type == "worker_round_calls_completed"
    )
    call_service_sum_ms = sum(
        float(event.payload["duration_ms"])
        for event in trace.events
        if event.event_type == "worker_call_completed"
    )
    assert metrics["round_call_phase_wall_time_ms"] == pytest.approx(round_wall_ms)
    provider_union_ms = max(
        float(event.payload["call_finished_offset_ms"])
        for event in completed_events
    ) - min(
        float(event.payload["call_started_offset_ms"])
        for event in completed_events
    )
    assert metrics["model_generation_time_ms"] == pytest.approx(provider_union_ms)
    assert metrics["model_call_time_sum_ms"] == pytest.approx(call_service_sum_ms)


def test_parallel_round_barrier_prevents_same_round_leakage() -> None:
    barriers = [threading.Barrier(2), threading.Barrier(2)]
    counts = {"worker_001": 0, "worker_002": 0}
    prompts: dict[tuple[str, int], str] = {}
    lock = threading.Lock()

    def completion(prompt: str) -> str:
        node_id = _prompt_node_id(prompt)
        with lock:
            call_index = counts[node_id]
            counts[node_id] += 1
            prompts[(node_id, call_index)] = prompt
        barriers[call_index].wait(timeout=2.0)
        if node_id == "worker_002" and call_index == 1:
            return "A"
        return "B"

    trace = run_synchronous_problem(
        genome=static_topology("chain", node_count=2, seed=3702),
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3702, 2),
        completion_fn=completion,
        run_id="parallel_barrier",
        max_rounds=2,
        max_tokens=4096,
        worker_concurrency_limit=2,
        request_limiter=RequestConcurrencyLimiter(2),
    )

    assert "parallel_barrier_r0_s0_worker_001" not in prompts[("worker_002", 0)]
    assert "parallel_barrier_r0_s0_worker_001" in prompts[("worker_002", 1)]
    assert trace.final_candidate is not None


def test_shared_global_limiter_caps_nested_genome_and_worker_parallelism() -> None:
    problem = load_smoke_gpqa()[0]
    manifest = _gpqa_manifest(3703, 2)
    limiter = RequestConcurrencyLimiter(2)
    barrier = threading.Barrier(2)
    first_wave_genomes: set[str] = set()
    first_wave_lock = threading.Lock()
    genomes = [
        static_topology("fully_connected", node_count=2, seed=seed).model_copy(
            update={"genome_id": f"nested_{index}"}
        )
        for index, seed in enumerate((3703, 3704))
    ]

    def evaluate(_index: int, genome) -> str:
        calls = 0

        def completion(_prompt: str) -> str:
            nonlocal calls
            with first_wave_lock:
                if calls == 0:
                    first_wave_genomes.add(genome.genome_id)
                calls += 1
            barrier.wait(timeout=2.0)
            return "B"

        trace = run_synchronous_problem(
            genome=genome,
            problem=problem,
            manifest=manifest,
            completion_fn=completion,
            run_id=f"nested_{genome.genome_id}",
            max_rounds=1,
            max_tokens=4096,
            worker_concurrency_limit=1,
            request_limiter=limiter,
        )
        return trace.genome.genome_id

    assert _map_population(
        genomes,
        max_workers=2,
        evaluate_genome=evaluate,
    ) == ["nested_0", "nested_1"]
    assert first_wave_genomes == {"nested_0", "nested_1"}
    assert limiter.peak == 2
    assert limiter.snapshot()["global_request_acquisitions"] == 4


def test_parallel_budget_admission_is_stable_and_bounded() -> None:
    genome = static_topology("fully_connected", node_count=2, seed=3705)
    problem = load_smoke_gpqa()[0]
    manifest = _gpqa_manifest(3705, 2)
    probe = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=lambda _prompt: "B",
        run_id="budget_probe",
        max_rounds=1,
        max_tokens=4096,
        worker_concurrency_limit=2,
        request_limiter=RequestConcurrencyLimiter(2),
    )
    estimates = [
        int(event.payload["reserved_prompt_tokens"])
        for event in probe.events
        if event.event_type == "worker_call_completed"
    ]
    budget = sum(estimates) + 1

    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=lambda _prompt: "B",
        run_id="budget_prefix",
        max_rounds=1,
        max_tokens=budget,
        worker_concurrency_limit=2,
        request_limiter=RequestConcurrencyLimiter(2),
    )

    assert trace.token_usage["calls_started"] == 1
    assert trace.token_usage["calls_skipped_budget"] == 1
    assert trace.token_usage["total"] <= budget
    started = [
        event for event in trace.events if event.event_type == "worker_call_started"
    ]
    assert len(started) == 1
    assert (
        int(started[0].payload["estimated_prompt_tokens"])
        + int(started[0].payload["reserved_completion_tokens"])
        == budget
    )


def test_parallel_overrun_is_fully_counted_and_never_committed() -> None:
    probe = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=2, seed=3706),
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3706, 2),
        completion_fn=lambda _prompt: "B",
        run_id="parallel_overrun_probe",
        max_rounds=1,
        max_tokens=4096,
        worker_concurrency_limit=2,
        request_limiter=RequestConcurrencyLimiter(2),
    )
    prompt_reservation = sum(
        int(event.payload["reserved_prompt_tokens"])
        for event in probe.events
        if event.event_type == "worker_call_completed"
    )
    trace = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=2, seed=3706),
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3706, 2),
        completion_fn=lambda _prompt: "A " * 500,
        run_id="parallel_overrun",
        max_rounds=1,
        max_tokens=prompt_reservation + 2,
        worker_concurrency_limit=2,
        request_limiter=RequestConcurrencyLimiter(2),
    )

    assert trace.token_usage["calls_completed"] == 2
    assert trace.token_usage["budget_overruns"] == 2
    assert trace.token_budget_exceeded is True
    assert trace.records == []
    assert trace.final_candidate is None


def test_parallel_provider_counts_and_completion_caps_are_aggregated_exactly() -> None:
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    completion_caps: list[int | None] = []

    class ProviderCountingClient:
        endpoint = "http://fixture.invalid/api"
        timeout = 1

        def assert_available(self, _model_tag: str) -> None:
            return None

        def complete_response(
            self,
            _prompt: str,
            *,
            model_tag: str,
            temperature: float = 0.0,
            top_p: float = 1.0,
            seed: int | None = None,
            num_predict: int | None = None,
            num_ctx: int | None = None,
        ) -> CompletionResponse:
            del model_tag, temperature, top_p, seed, num_ctx
            with lock:
                completion_caps.append(num_predict)
            barrier.wait(timeout=2.0)
            return CompletionResponse(
                text="B",
                prompt_tokens=11,
                completion_tokens=3,
                token_count_source="provider",
                provider_token_usage={
                    "prompt_tokens": 11,
                    "completion_tokens": 3,
                    "total_tokens": 14,
                    "api_attempts": 1,
                },
            )

        def config_snapshot(self) -> dict[str, object]:
            return {
                "backend": "fixture",
                "endpoint": self.endpoint,
                "timeout": self.timeout,
            }

    trace = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=2, seed=3712),
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3712, 2),
        client=ProviderCountingClient(),
        run_id="parallel_provider_counts",
        max_rounds=1,
        max_tokens=4096,
        worker_concurrency_limit=2,
        request_limiter=RequestConcurrencyLimiter(2),
    )

    assert trace.token_count_source == "provider"
    assert trace.token_usage["prompt"] == 22
    assert trace.token_usage["completion"] == 6
    assert trace.token_usage["total"] == 28
    assert trace.token_usage["api_attempts"] == 2
    assert len(completion_caps) == 2
    assert all(isinstance(cap, int) and cap > 0 for cap in completion_caps)


def test_parallel_failure_drains_sibling_and_releases_global_capacity() -> None:
    barrier = threading.Barrier(2)
    limiter = RequestConcurrencyLimiter(2)

    def completion(prompt: str) -> str:
        node_id = _prompt_node_id(prompt)
        barrier.wait(timeout=2.0)
        if node_id == "worker_001":
            raise RuntimeError("simulated provider failure")
        return "B"

    trace = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=2, seed=3707),
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3707, 2),
        completion_fn=completion,
        run_id="parallel_failure",
        max_rounds=1,
        max_tokens=4096,
        worker_concurrency_limit=2,
        request_limiter=limiter,
    )

    assert trace.termination_reason == "worker_call_failed"
    assert trace.token_usage["calls_failed"] == 1
    assert trace.token_usage["calls_completed"] == 1
    assert [record.creator_node_id for record in trace.records] == ["worker_002"]
    assert limiter.active == 0

    subsequent = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=1, seed=3707),
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3707, 2),
        completion_fn=lambda _prompt: "B",
        run_id="after_parallel_failure",
        max_rounds=1,
        max_tokens=4096,
        request_limiter=limiter,
    )
    assert subsequent.token_usage["calls_completed"] == 1
    assert limiter.active == 0
    assert limiter.snapshot()["global_request_acquisitions"] == 3


def test_transient_worker_failure_retries_three_attempt_policy_without_failing_trace() -> None:
    calls = 0
    manifest = _gpqa_manifest(3715, 1).model_copy(
        update={"max_call_attempts": 3, "retry_backoff_seconds": 0.0}
    )

    def transient_completion(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient provider failure")
        return "B"

    limiter = RequestConcurrencyLimiter(1)
    trace = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=1, seed=3715),
        problem=load_smoke_gpqa()[0],
        manifest=manifest,
        completion_fn=transient_completion,
        run_id="transient_retry_success",
        max_rounds=1,
        max_tokens=4096,
        request_limiter=limiter,
    )

    assert calls == 2
    assert trace.token_usage["calls_started"] == 1
    assert trace.token_usage["calls_completed"] == 1
    assert trace.token_usage["calls_failed"] == 0
    assert trace.token_usage["call_attempts"] == 2
    assert trace.token_usage["retry_attempts"] == 1
    assert trace.token_usage["calls_retried"] == 1
    assert trace.termination_reason != "worker_call_failed"
    retry_events = [
        event for event in trace.events if event.event_type == "worker_call_retry"
    ]
    assert len(retry_events) == 1
    assert retry_events[0].payload["attempt"] == 1
    assert retry_events[0].payload["max_attempts"] == 3
    assert retry_events[0].payload["retry_scheduled"] is True
    completed = next(
        event for event in trace.events if event.event_type == "worker_call_completed"
    )
    assert completed.payload["attempt_count"] == 2
    assert limiter.snapshot()["global_request_acquisitions"] == 2


def test_three_attempt_policy_reports_one_logical_failure_after_exhaustion() -> None:
    calls = 0
    manifest = _gpqa_manifest(3716, 1).model_copy(
        update={"max_call_attempts": 3, "retry_backoff_seconds": 0.0}
    )

    def failing_completion(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError("persistent provider failure")

    trace = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=1, seed=3716),
        problem=load_smoke_gpqa()[0],
        manifest=manifest,
        completion_fn=failing_completion,
        run_id="retry_exhausted",
        max_rounds=1,
        max_tokens=4096,
    )

    assert calls == 3
    assert trace.token_usage["calls_started"] == 1
    assert trace.token_usage["calls_completed"] == 0
    assert trace.token_usage["calls_failed"] == 1
    assert trace.token_usage["call_attempts"] == 3
    assert trace.token_usage["retry_attempts"] == 2
    assert trace.token_usage["calls_retried"] == 1
    assert trace.termination_reason == "worker_call_failed"
    assert len(
        [event for event in trace.events if event.event_type == "worker_call_retry"]
    ) == 2
    failed = next(
        event for event in trace.events if event.event_type == "worker_call_failed"
    )
    assert failed.payload["attempt_count"] == 3


def test_solo_baseline_uses_same_three_attempt_retry_policy() -> None:
    calls = 0
    manifest = _gpqa_manifest(3717, 1).model_copy(
        update={"max_call_attempts": 3, "retry_backoff_seconds": 0.0}
    )

    def transient_completion(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise RuntimeError("transient solo provider failure")
        return "A"

    limiter = RequestConcurrencyLimiter(1)
    result = run_solo_baseline(
        problem=load_smoke_gpqa()[0],
        manifest=manifest,
        token_budget=4096,
        completion_fn=transient_completion,
        request_limiter=limiter,
    )

    assert calls == 3
    assert result.attempts == 1
    assert result.attempt_records[0]["provider_call_attempts"] == 3
    assert result.attempt_records[0]["retry_count"] == 2
    assert len(result.attempt_records[0]["retry_failures"]) == 2
    assert limiter.snapshot()["global_request_acquisitions"] == 3


def test_solo_baseline_uses_the_same_experiment_request_gate() -> None:
    limiter = RequestConcurrencyLimiter(2)
    result = run_solo_baseline(
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3711, 2),
        token_budget=4096,
        completion_fn=lambda _prompt: "A",
        request_limiter=limiter,
    )

    assert result.attempts == 1
    assert result.attempt_records[0]["queue_wait_ms"] >= 0.0
    assert limiter.snapshot()["global_request_acquisitions"] == 1
    assert limiter.active == 0


def test_solo_held_out_problems_overlap_and_preserve_problem_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problems = load_smoke_gpqa()[:3]
    assert len(problems) == 3
    barrier = threading.Barrier(3)
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_solo_baseline(**kwargs) -> SoloBaselineResult:
        nonlocal active, peak
        limiter = kwargs["request_limiter"]
        with limiter.slot():
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                barrier.wait(timeout=2.0)
            finally:
                with lock:
                    active -= 1
        return SoloBaselineResult(
            comparable=True,
            reason="within target budget",
            token_budget=kwargs["token_budget"],
            token_used=kwargs["token_budget"],
            attempts=1,
            final_score=0.0,
            raw_completions=[kwargs["problem"].problem_id],
        )

    monkeypatch.setattr(smoke_module, "run_solo_baseline", fake_solo_baseline)
    manifest = _gpqa_manifest(3715, 3)
    limiter = RequestConcurrencyLimiter(3)
    evolved_traces = [
        SimpleNamespace(
            problem=problem,
            token_usage={"total": 4096},
            requested_token_budget=4096,
        )
        for problem in problems
    ]

    results = _run_matched_baselines(
        problems=problems,
        evolved_traces=evolved_traces,
        manifest=manifest,
        completion_fn=lambda _prompt: "A",
        client=None,
        baseline_config={"token_budget": 4096, "seed": manifest.seed},
        default_token_budget=4096,
        request_limiter=limiter,
        max_workers=3,
    )

    assert peak == limiter.peak == 3
    assert limiter.active == 0
    assert [item["comparison_details"]["baseline_problem_id"] for item in results] == [
        problem.problem_id for problem in problems
    ]


def test_limit_one_disables_same_round_and_genome_parallelism() -> None:
    invocation_order: list[str] = []
    lock = threading.Lock()
    active = 0
    peak = 0

    def completion(prompt: str) -> str:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            invocation_order.append(_prompt_node_id(prompt))
        with lock:
            active -= 1
        return "B"

    limiter = RequestConcurrencyLimiter(4)
    trace = run_synchronous_problem(
        genome=static_topology("fully_connected", node_count=2, seed=3708),
        problem=load_smoke_gpqa()[0],
        manifest=_gpqa_manifest(3708, 4),
        completion_fn=completion,
        run_id="serial_disabled",
        max_rounds=1,
        max_tokens=4096,
        worker_concurrency_limit=1,
        request_limiter=limiter,
    )

    assert peak == limiter.peak == 1
    assert invocation_order == ["worker_001", "worker_002"]
    assert [record.creator_node_id for record in trace.records] == invocation_order
    assert _parallel_evaluation_limit(
        default_gpqa_manifest(seed=3708).model_copy(
            update={"concurrency_limit": 4}
        ),
        population_size=6,
        configured_limit=1,
    ) == 1


def test_type2_parallel_calls_and_logs_remain_in_planned_order() -> None:
    barrier = threading.Barrier(2)
    worker_two_finished = threading.Event()
    call_log: list[dict] = []
    genome = with_artifact_permissions(
        static_topology(
            "fully_connected",
            node_count=2,
            seed=3709,
            system_prompt_version=TYPE2_PROMPT_VERSION,
        ),
        TYPE2_ARTIFACTS,
        policy_name="type2",
    )

    def completion(prompt: str) -> str:
        node_id = _prompt_node_id(prompt)
        barrier.wait(timeout=2.0)
        if node_id == "worker_001":
            assert worker_two_finished.wait(timeout=2.0)
        else:
            worker_two_finished.set()
        return _type2_payload()

    trace = run_type2_problem(
        genome=genome,
        problem=load_smoke_type2_problems()[0],
        manifest=_type2_manifest(3709, 2),
        completion_fn=completion,
        run_id="type2_parallel",
        max_rounds=1,
        max_tokens=4096,
        call_logger=call_log.append,
        worker_concurrency_limit=2,
        request_limiter=RequestConcurrencyLimiter(2),
    )

    assert trace.type2_resolution is not None
    assert [
        item["node_id"] for item in call_log if item["event_type"] == "call_started"
    ] == ["worker_001", "worker_002"]
    assert [
        item["node_id"] for item in call_log if item["event_type"] == "call_completed"
    ] == ["worker_001", "worker_002"]
    assert [
        record.creator_node_id
        for record in trace.records
        if record.creator_node_id.startswith("worker_")
    ] == [
        "worker_001",
        "worker_002",
    ]


def test_type2_parallel_failure_drains_sibling_and_preserves_audit_order() -> None:
    barrier = threading.Barrier(2)
    limiter = RequestConcurrencyLimiter(2)
    call_log: list[dict] = []
    genome = with_artifact_permissions(
        static_topology(
            "fully_connected",
            node_count=2,
            seed=3714,
            system_prompt_version=TYPE2_PROMPT_VERSION,
        ),
        TYPE2_ARTIFACTS,
        policy_name="type2",
    )

    def completion(prompt: str) -> str:
        node_id = _prompt_node_id(prompt)
        barrier.wait(timeout=2.0)
        if node_id == "worker_001":
            raise RuntimeError("simulated Type 2 provider failure")
        return _type2_payload()

    trace = run_type2_problem(
        genome=genome,
        problem=load_smoke_type2_problems()[0],
        manifest=_type2_manifest(3714, 2),
        completion_fn=completion,
        run_id="type2_parallel_failure",
        max_rounds=1,
        max_tokens=4096,
        call_logger=call_log.append,
        worker_concurrency_limit=2,
        request_limiter=limiter,
    )

    assert trace.token_usage["calls_failed"] == 1
    assert trace.token_usage["calls_completed"] == 1
    assert trace.termination_reason == "worker_call_failed"
    assert [
        event["event_type"] for event in call_log
    ] == ["call_started", "call_started", "call_failed", "call_completed"]
    assert [
        record.creator_node_id
        for record in trace.records
        if record.creator_node_id.startswith("worker_")
    ] == ["worker_002"]
    assert limiter.active == 0


def test_type2_canonical_audit_log_uses_population_order_not_finish_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original_run_type2_problem = smoke_module.run_type2_problem
    both_genomes_ready = threading.Barrier(2)
    later_genome_finished = threading.Event()

    def deliberately_reordered_problem(**kwargs):
        context = kwargs.get("run_context") or {}
        if context.get("experiment_phase") != "evolution":
            return original_run_type2_problem(**kwargs)
        both_genomes_ready.wait(timeout=2.0)
        if context["genome_index"] == 0:
            assert later_genome_finished.wait(timeout=2.0)
            return original_run_type2_problem(**kwargs)
        try:
            return original_run_type2_problem(**kwargs)
        finally:
            later_genome_finished.set()

    monkeypatch.setattr(
        smoke_module,
        "run_type2_problem",
        deliberately_reordered_problem,
    )
    summary = run_type2_experiment(
        seed=3713,
        output_dir=str(tmp_path),
        completion_mode="fake",
        worker_config=WorkerBackendConfig(
            backend="ollama",
            model_tag="fixture-model",
            concurrency_limit=2,
            seed=3713,
        ),
        ga_config={
            "population_size": 2,
            "generations": 1,
            "max_generations": 1,
            "min_nodes": 1,
            "max_nodes": 1,
            "fixed_node_count": True,
            "seed": 3713,
        },
        execution_config={
            "max_rounds": 1,
            "genome_concurrency_limit": 2,
            "worker_concurrency_limit": 1,
            "seed": 3713,
        },
        benchmark_config={
            "split_seed": 3713,
            "evolution_count": 1,
            "held_out_count": 1,
        },
    )

    instrumentation = summary["instrumentation"]
    canonical = [
        json.loads(line)
        for line in Path(instrumentation["call_log_path"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    stream = [
        json.loads(line)
        for line in Path(instrumentation["call_stream_path"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    canonical_evolution_starts = [
        event
        for event in canonical
        if event["event_type"] == "call_started"
        and event.get("experiment_phase") == "evolution"
    ]
    stream_evolution_starts = [
        event
        for event in stream
        if event["event_type"] == "call_started"
        and event.get("experiment_phase") == "evolution"
    ]
    assert [event["genome_index"] for event in canonical_evolution_starts] == [0, 1]
    assert [event["genome_index"] for event in stream_evolution_starts] == [1, 0]
    assert [event["canonical_event_index"] for event in canonical] == list(
        range(len(canonical))
    )
    assert instrumentation["canonical_call_event_count"] == len(canonical)


def test_concurrency_config_is_validated_recorded_and_decreasable(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError):
        ExecutionProtocolConfig(
            max_rounds=1,
            max_tokens=128,
            worker_concurrency_limit=0,
            seed=3710,
        )
    with pytest.raises(ValidationError):
        ExecutionProtocolConfig(
            max_rounds=1,
            max_tokens=128,
            genome_concurrency_limit=True,
            seed=3710,
        )

    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "graph_coloring_topology_experiment.toml"
    )
    config = load_experiment_config(config_path)
    assert config.execution.genome_concurrency_limit == 4
    assert config.execution.worker_concurrency_limit == 4
    assert config.worker.concurrency_limit == 4

    plan = build_study_plan(load_graph_coloring_study(DEFAULT_STUDY_CONFIG))
    assert plan["concurrency_policy"] == {
        "version": "bounded_nested_parallelism_v1",
        "genome_concurrency_limit": 4,
        "same_round_worker_concurrency_limit": 4,
        "global_request_concurrency_limit": 4,
        "global_request_concurrency_scope": "per_replicate",
        "replicate_concurrency_limit": 1,
        "study_request_concurrency_upper_bound": 4,
        "solo_held_out_problem_concurrency_limit": 4,
        "global_scope": "experiment_outbound_model_calls",
        "serial_disable_value": 1,
        "fixed_across_genomes_and_held_out_collective_arms": True,
    }

    summary = run_evolution_smoke(
        family="graph_coloring",
        seed=3710,
        output_dir=str(tmp_path),
        worker_config=WorkerBackendConfig(
            backend="ollama",
            model_tag="fixture-model",
            concurrency_limit=2,
            seed=3710,
        ),
        ga_config={
            "population_size": 2,
            "generations": 1,
            "max_generations": 1,
            "min_nodes": 2,
            "max_nodes": 2,
            "fixed_node_count": True,
            "seed": 3710,
        },
        execution_config={
            "max_rounds": 1,
            "genome_concurrency_limit": 1,
            "worker_concurrency_limit": 1,
            "seed": 3710,
        },
        benchmark_config={
            "split_seed": 3710,
            "evolution_count": 1,
            "held_out_count": 1,
        },
        baseline_config={"token_budget": 4096, "seed": 3710},
    )
    assert summary["concurrency"]["genome_concurrency_limit"] == 1
    assert summary["concurrency"]["configured_genome_concurrency_limit"] == 1
    assert summary["concurrency"]["effective_genome_concurrency_limit"] == 1
    assert summary["concurrency"]["same_round_worker_concurrency_limit"] == 1
    assert (
        summary["concurrency"]["effective_same_round_worker_concurrency_limit"]
        == 1
    )
    assert summary["concurrency"]["global_request_concurrency_limit"] == 2
    assert summary["concurrency"]["global_peak_in_flight"] == 1
