from __future__ import annotations

import inspect
import json
import threading
from pathlib import Path

import pytest
from pydantic import ValidationError

from evo_blackboard.agents.local_model import default_gpqa_manifest, prompt_content_hash
from evo_blackboard.benchmarks.open_ended import (
    TYPE2_PROMPT_VERSION,
    TYPE2_PARSER_VERSION,
    TYPE2_VERIFIER_VERSION,
    deterministic_type2_split,
    format_type2_visible_record,
    load_smoke_type2_problems,
    parse_type2_completion,
)
from evo_blackboard.blackboard.store import BlackboardStore
from evo_blackboard.evolution.selection import EvaluationSummary, build_blind_input, stopping_decision
from evo_blackboard.experiments.smoke import (
    _map_population,
    _parallel_evaluation_limit,
    load_experiment_config,
    run_evolution_smoke,
    run_type2_experiment,
    run_type2_smoke,
)
from evo_blackboard.genomes.contracts import (
    BlackboardRecord,
    CandidateSolution,
    EvidenceStatus,
    ExternalAdjudicationRecord,
    GAConfig,
    Type2AdjudicationOutcome,
    Type2AdjudicationType,
    Type2Problem,
    Type2ProvisionalAnswer,
    Type2ResolutionStatus,
    Type2SourceReference,
    WorkerBackendConfig,
)
from evo_blackboard.genomes.topology import TYPE2_ARTIFACTS, static_topology, with_artifact_permissions
from evo_blackboard.metrics.tracing import population_genomic_diversity, read_trace
from evo_blackboard.orchestration.adjudication import apply_external_adjudication
from evo_blackboard.orchestration.aggregation import aggregate_type2_resolution
from evo_blackboard.orchestration.synchronous import run_type2_problem


def _type2_payload(claim: str = "Use deterministic fixtures before external review.", confidence: float = 0.7) -> dict:
    return {
        "claim": claim,
        "answer_type": "provisional_strategy",
        "supporting_arguments": ["Deterministic fixtures are auditable."],
        "assumptions": ["No verifier is attached."],
        "counterarguments": ["Fixtures may be too small."],
        "uncertainties": ["External validity is unknown."],
        "suggested_checks": ["Append human adjudication."],
        "source_ids": ["src_smoke_protocol"],
        "confidence": confidence,
    }


def test_ga_config_defaults_validation_and_stopping_decisions() -> None:
    config = GAConfig(seed=1)
    assert config.max_generations == config.generations == 2
    assert not config.early_stopping_enabled
    with pytest.raises(ValidationError):
        GAConfig(seed=1, min_relative_fitness_improvement=-0.1)
    with pytest.raises(ValidationError):
        GAConfig(seed=1, min_genomic_diversity=1.5)

    enabled = GAConfig(
        seed=1,
        max_generations=5,
        early_stopping_enabled=True,
        convergence_patience_generations=1,
        min_relative_fitness_improvement=0.1,
    )
    stagnant = [
        {"generation": 0, "best_evolution_fitness": 1.0, "rank_signal": ["g1"], "population_diversity": 0.0},
        {"generation": 1, "best_evolution_fitness": 1.05, "rank_signal": ["g1"], "population_diversity": 0.0},
    ]
    assert stopping_decision(stagnant, config=enabled, selection_mode="scalar").stopping_reason == "scalar_fitness_convergence"
    improving = [
        {"generation": 0, "best_evolution_fitness": 1.0, "rank_signal": ["g1"], "population_diversity": 0.0},
        {"generation": 1, "best_evolution_fitness": 1.2, "rank_signal": ["g1"], "population_diversity": 0.0},
    ]
    assert stopping_decision(improving, config=enabled, selection_mode="scalar").stopping_reason == "not_stopped"
    rank_stop = [
        {"generation": 0, "best_evolution_fitness": 1.0, "rank_signal": ["g1", "g2"], "survivor_labels": {"g1": True}, "population_diversity": 0.0},
        {"generation": 1, "best_evolution_fitness": 1.0, "rank_signal": ["g1", "g2"], "survivor_labels": {"g1": True}, "population_diversity": 0.0},
    ]
    assert stopping_decision(rank_stop, config=enabled, selection_mode="rank_survivor").stopping_reason == "rank_signal_convergence"


def test_population_diversity_is_deterministic_and_order_independent() -> None:
    a = static_topology("chain", node_count=3, seed=1)
    b = static_topology("chain", node_count=3, seed=2)
    c = static_topology("star", node_count=4, seed=3)
    assert population_genomic_diversity([a, b]) == 0.0
    mixed = population_genomic_diversity([a, c, b])
    assert mixed > 0.0
    assert mixed == population_genomic_diversity([c, b, a])


def test_parallel_population_map_runs_concurrently_and_preserves_order() -> None:
    genomes = [
        static_topology("fully_connected", node_count=1, seed=1),
        static_topology("fully_connected", node_count=1, seed=2),
    ]
    barrier = threading.Barrier(2)
    seen: list[tuple[int, str]] = []
    seen_lock = threading.Lock()

    def evaluate(index: int, genome) -> str:
        with seen_lock:
            seen.append((index, genome.genome_id))
        barrier.wait(timeout=2.0)
        return f"{index}:{genome.genome_id}"

    manifest = default_gpqa_manifest(seed=1).model_copy(update={"concurrency_limit": 4})
    assert _parallel_evaluation_limit(manifest, len(genomes)) == 2
    assert _map_population(genomes, max_workers=2, evaluate_genome=evaluate) == [
        f"0:{genomes[0].genome_id}",
        f"1:{genomes[1].genome_id}",
    ]
    assert sorted(seen) == [(0, genomes[0].genome_id), (1, genomes[1].genome_id)]


def test_evolution_smoke_logs_convergence_and_keeps_constructor_blind(tmp_path: Path) -> None:
    summary = run_evolution_smoke(
        family="graph_coloring",
        seed=31,
        output_dir=str(tmp_path),
        ga_config={
            "population_size": 1,
            "generations": 4,
            "max_generations": 4,
            "early_stopping_enabled": True,
            "convergence_patience_generations": 1,
            "min_nodes": 1,
            "max_nodes": 1,
        },
        benchmark_config={"evolution_count": 1, "held_out_count": 1},
        execution_config={"max_rounds": 1},
    )
    assert summary["stopping_decision"]["held_out_not_consulted"] is True
    assert summary["generation_records"][0]["population_diversity"] == 0.0
    assert len(summary["generation_records"]) < 4
    assert summary["total_execution_time_ms"] >= 0.0
    assert summary["total_execution_time_scope"] == "run_evolution_smoke_start_to_before_summary_write"
    summaries = [
        EvaluationSummary("g1", 1.0, 1.0, 0.0, 0.0, 5, 0.0, ["trace"]),
        EvaluationSummary("g2", 0.5, 0.5, 0.0, 0.0, 6, 0.0, ["trace"]),
    ]
    blind = build_blind_input(summaries, seed=1)
    assert set(blind.__dict__) == {"genome_ids", "rank_order", "survivor_labels", "parent_eligible_labels", "seed"}


def test_type2_contracts_validate_and_remain_distinct_from_candidate_solution() -> None:
    problem = Type2Problem(
        problem_id="p",
        statement="Draft a provisional strategy.",
        source_documents=[Type2SourceReference(source_id="src_a", title="A")],
    )
    answer = Type2ProvisionalAnswer.model_validate(_type2_payload())
    assert problem.to_problem_specification().family == "open_ended"
    assert answer.confidence == 0.7
    with pytest.raises(ValidationError):
        Type2ProvisionalAnswer.model_validate({**_type2_payload(), "confidence": 2.0})
    with pytest.raises(ValidationError):
        Type2ProvisionalAnswer.model_validate({**_type2_payload(), "source_ids": ["bad source"]})

    genome = with_artifact_permissions(static_topology("fully_connected", node_count=1, seed=1), TYPE2_ARTIFACTS, policy_name="type2")
    store = BlackboardStore(genome)
    store.add_record(
        BlackboardRecord(
            record_id="r1",
            creator_node_id="worker_001",
            artifact_type="type2_provisional_answer",
            content=answer.model_dump(mode="json"),
            evidence_status=EvidenceStatus.VALIDATED,
            confidence=answer.confidence,
            timestamp=1.0,
        )
    )
    package, _event = aggregate_type2_resolution(store, problem_id="p", run_id="run")
    assert package.status == Type2ResolutionStatus.PROVISIONAL
    with pytest.raises(ValidationError):
        CandidateSolution.model_validate(package.model_dump(mode="json"))


def test_type2_parser_rejects_malformed_and_unbacked_certification_claims() -> None:
    parsed = parse_type2_completion(json.dumps(_type2_payload()))
    assert parsed.answer is not None
    assert parsed.validation_report.is_syntactically_valid
    assert not parse_type2_completion("{not json").validation_report.is_syntactically_valid
    assert not parse_type2_completion(json.dumps({k: v for k, v in _type2_payload().items() if k != "claim"})).validation_report.is_syntactically_valid
    assert not parse_type2_completion(json.dumps({**_type2_payload(), "confidence": -0.1})).validation_report.is_syntactically_valid
    unbacked = {**_type2_payload("This is verified and proved."), "source_ids": [], "suggested_checks": []}
    report = parse_type2_completion(json.dumps(unbacked)).validation_report
    assert not report.is_syntactically_valid
    assert any("certification" in error for error in report.errors)


def test_type2_blackboard_read_policy_and_prompt_labels() -> None:
    genome = with_artifact_permissions(static_topology("chain", node_count=3, seed=1), TYPE2_ARTIFACTS, policy_name="type2")
    store = BlackboardStore(genome)
    record = BlackboardRecord(
        record_id="p1",
        creator_node_id="worker_001",
        artifact_type="type2_provisional_answer",
        content=_type2_payload(),
        evidence_status=EvidenceStatus.VALIDATED,
        confidence=0.7,
        timestamp=1.0,
    )
    rejected = record.model_copy(update={"record_id": "bad", "evidence_status": EvidenceStatus.REJECTED, "timestamp": 2.0})
    store.add_record(record)
    store.add_record(rejected)
    assert store.worker_readable_records("worker_002") == []
    readable = store.worker_readable_records("worker_002", read_policy="type2_provisional")
    assert [item.record_id for item in readable] == ["p1", "bad"]
    assert store.worker_readable_records("worker_003", read_policy="type2_provisional") == []
    labels = [format_type2_visible_record(item)["label"] for item in readable]
    assert "PROVISIONAL_CLAIM_NOT_GROUND_TRUTH" in labels
    assert "NEGATIVE_REJECTED_RECORD_NOT_GROUND_TRUTH" in labels


def test_type2_execution_smoke_preserves_provisional_prompt_labels(tmp_path: Path) -> None:
    genome = with_artifact_permissions(
        static_topology(
            "fully_connected",
            node_count=2,
            seed=2,
            system_prompt_version=TYPE2_PROMPT_VERSION,
        ),
        TYPE2_ARTIFACTS,
        policy_name="type2",
    )
    problem = load_smoke_type2_problems()[0]
    manifest = default_gpqa_manifest(seed=2).model_copy(
        update={
            "prompt_version": TYPE2_PROMPT_VERSION,
            "prompt_content_hash": prompt_content_hash(TYPE2_PROMPT_VERSION),
            "parser_version": TYPE2_PARSER_VERSION,
            "verifier_version": TYPE2_VERIFIER_VERSION,
        }
    )
    prompts: list[str] = []

    def completion(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(_type2_payload())

    trace = run_type2_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        run_id="type2_trace",
        max_rounds=2,
        max_tokens=problem.token_budget,
    )
    assert trace.final_candidate is None
    assert trace.type2_resolution is not None
    assert trace.type2_resolution.status == Type2ResolutionStatus.PROVISIONAL
    assert all(record.evidence_status != EvidenceStatus.VERIFIED_CERTIFIED for record in trace.records)
    assert any("PROVISIONAL_CLAIM_NOT_GROUND_TRUTH" in prompt for prompt in prompts)


def test_type2_aggregation_is_deterministic_and_preserves_dissent() -> None:
    genome = with_artifact_permissions(static_topology("fully_connected", node_count=2, seed=3), TYPE2_ARTIFACTS, policy_name="type2")
    records = [
        BlackboardRecord(
            record_id="a",
            creator_node_id="worker_001",
            artifact_type="type2_provisional_answer",
            content=_type2_payload("Use deterministic fixtures before external review.", 0.8),
                evidence_status=EvidenceStatus.VALIDATED,
                confidence=0.8,
                timestamp=2.0,
                problem_family="open_ended",
                problem_id="p",
        ),
        BlackboardRecord(
            record_id="b",
            creator_node_id="worker_002",
            artifact_type="type2_provisional_answer",
            content=_type2_payload("Prioritize qualitative interviews instead.", 0.7),
                evidence_status=EvidenceStatus.VALIDATED,
                confidence=0.7,
                timestamp=1.0,
                problem_family="open_ended",
                problem_id="p",
        ),
    ]
    packages = []
    for order in (records, list(reversed(records))):
        store = BlackboardStore(genome)
        for record in order:
            store.add_record(record)
        package, _event = aggregate_type2_resolution(store, problem_id="p", run_id="run")
        packages.append(package)
    assert packages[0].model_dump(mode="json") == packages[1].model_dump(mode="json")
    assert packages[0].primary_claim is not None
    assert packages[0].alternatives
    assert packages[0].evidence_ledger


def test_type2_external_adjudication_updates_status_without_candidate_solution() -> None:
    genome = with_artifact_permissions(static_topology("fully_connected", node_count=1, seed=4), TYPE2_ARTIFACTS, policy_name="type2")
    store = BlackboardStore(genome)
    answer = Type2ProvisionalAnswer.model_validate(_type2_payload())
    store.add_record(
        BlackboardRecord(
            record_id="r",
            creator_node_id="worker_001",
            artifact_type="type2_provisional_answer",
            content=answer.model_dump(mode="json"),
            evidence_status=EvidenceStatus.VALIDATED,
            confidence=answer.confidence,
            timestamp=1.0,
        )
    )
    package, _ = aggregate_type2_resolution(store, problem_id="p", run_id="run")
    adjudication = ExternalAdjudicationRecord(
        adjudication_id="adj_1",
        target_resolution_id=package.resolution_id,
        adjudication_source="human_reviewer_1",
        adjudication_type=Type2AdjudicationType.HUMAN_REVIEW,
        outcome=Type2AdjudicationOutcome.HUMAN_ADJUDICATED,
        evidence_pointer="review://adj_1",
        timestamp=3.0,
        provenance={"imported_by": "test"},
    )
    updated, event = apply_external_adjudication(package, adjudication, event_index=5)
    assert updated.status == Type2ResolutionStatus.HUMAN_ADJUDICATED
    assert event.payload["creates_candidate_solution"] is False
    assert package.status == Type2ResolutionStatus.PROVISIONAL
    with pytest.raises(ValidationError):
        ExternalAdjudicationRecord(
            adjudication_id="bad",
            target_resolution_id=package.resolution_id,
            adjudication_source="checker",
            adjudication_type=Type2AdjudicationType.FORMAL_CHECK,
            outcome=Type2AdjudicationOutcome.FORMALLY_CHECKED,
            timestamp=4.0,
        )


def test_type2_smoke_summary_omits_accuracy_and_reconstructs_trace(tmp_path: Path) -> None:
    summary = run_type2_smoke(output_dir=str(tmp_path), seed=9)
    assert summary["experiment_type"] == "type2_resolution_smoke"
    assert summary["type2_resolution_packages"]
    assert summary["type2_resolution_packages"][0]["primary_claim"]
    assert summary["accuracy_reported"] is False
    assert "held_out_results" not in summary
    assert "held_out_accuracy" not in summary["metrics"][0]
    trace = read_trace(summary["trace_paths"][0])
    assert trace.type2_resolution is not None
    assert trace.type2_resolution.resolution_id == summary["type2_resolution_packages"][0]["resolution_id"]


def test_type2_experiment_writes_call_and_progress_logs(tmp_path: Path) -> None:
    summary = run_type2_experiment(
        output_dir=str(tmp_path),
        completion_mode="fake",
        worker_config=WorkerBackendConfig(
            backend="ollama",
            model_tag="gemma3:4b",
            concurrency_limit=2,
            seed=20260624,
        ),
        ga_config={
            "population_size": 2,
            "generations": 1,
            "max_generations": 1,
            "selection_mode": "rank_survivor",
            "min_nodes": 2,
            "max_nodes": 2,
            "fixed_node_count": True,
            "seed": 20260624,
        },
        benchmark_config={"split_seed": 20260624, "evolution_count": 1, "held_out_count": 1},
        execution_config={
            "protocol": "synchronous_rounds",
            "max_rounds": 1,
            "max_tokens": 4096,
            "transitive_visibility": False,
            "seed": 20260624,
        },
    )

    instrumentation = summary["instrumentation"]
    assert instrumentation["planned_api_calls_upper_bound"] == 6
    assert instrumentation["parallel_evaluation_limit"] == 2
    assert instrumentation["calls_started"] == 6
    assert instrumentation["calls_completed"] == 6
    assert instrumentation["calls_failed"] == 0

    call_log = Path(instrumentation["call_log_path"])
    progress_log = Path(instrumentation["progress_log_path"])
    status_path = Path(instrumentation["status_path"])
    assert call_log.exists()
    assert progress_log.exists()
    assert status_path.exists()

    call_events = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert len(call_events) == 12
    assert call_events[0]["event_type"] == "call_started"
    assert "prompt" in call_events[0]
    assert call_events[-1]["event_type"] == "call_completed"
    assert "raw_completion" in call_events[-1]

    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["event_type"] == "experiment_completed"
    assert status["progress_bar"].endswith("6/6")


def test_type2_normal_config_loads_without_running_experiment() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "type2_experiment.toml"
    config = load_experiment_config(config_path)
    assert config.experiment_type == "type2_resolution_experiment"
    assert config.ga.selection_mode == "rank_survivor"
    assert config.ga.population_size == 4
    assert config.ga.generations == 4
    assert config.ga.min_nodes == config.ga.max_nodes == 4
    assert config.execution.max_rounds == 3
    assert config.execution.max_tokens == 8192
    assert config.worker.num_predict == 256
    assert config.worker.concurrency_limit == 4

    evolution, held_out = deterministic_type2_split(
        seed=config.benchmark.split_seed,
        evolution_count=config.benchmark.evolution_count,
        held_out_count=config.benchmark.held_out_count,
    )
    assert len(evolution) == 3
    assert len(held_out) == 2
    assert {problem.problem_id for problem in evolution}.isdisjoint({problem.problem_id for problem in held_out})
    source = inspect.getsource(run_type2_experiment)
    assert "total_execution_time_ms" in source
    assert "run_type2_experiment_start_to_before_summary_write" in source
