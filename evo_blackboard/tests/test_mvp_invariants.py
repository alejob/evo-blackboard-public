from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from evo_blackboard.agents.local_model import default_gpqa_manifest
from evo_blackboard.baselines.solo import assert_manifest_parity, run_solo_baseline
from evo_blackboard.benchmarks.gpqa import load_smoke_gpqa
from evo_blackboard.benchmarks.graph_coloring import (
    generate_graph_coloring_split,
    parse_color_assignment,
    score_graph_coloring_response,
    validate_color_assignment,
    verify_color_assignment,
)
from evo_blackboard.blackboard.store import BlackboardStore
from evo_blackboard.evolution.operators import mutate_topology, recombine_topologies
from evo_blackboard.evolution.selection import EvaluationSummary, build_blind_input, next_generation
from evo_blackboard.experiments.smoke import load_experiment_config, run_configured_smoke, run_evolution_smoke, run_transfer_smoke
from evo_blackboard.genomes.contracts import (
    BlackboardRecord,
    EvidenceStatus,
    ExperimentConfig,
    WorkerManifest,
)
from evo_blackboard.genomes.topology import random_genome, static_topology, validate_genome
from evo_blackboard.metrics.tracing import compute_trace_metrics, read_trace, trace_to_json, write_trace
from evo_blackboard.orchestration.aggregation import aggregate_first_verified
from evo_blackboard.orchestration.synchronous import run_synchronous_problem


def test_package_scaffold_and_configs_validate() -> None:
    import evo_blackboard

    assert evo_blackboard.__version__
    required = [
        "genomes", "orchestration", "blackboard", "agents", "benchmarks",
        "validation", "verification", "evolution", "baselines", "metrics",
        "experiments", "analysis", "configs",
    ]
    for name in required:
        assert (Path("evo_blackboard") / name).exists()
    for config_path in Path("evo_blackboard/configs").glob("*.toml"):
        config = ExperimentConfig.model_validate(tomllib.loads(config_path.read_text()))
        loaded = load_experiment_config(config_path)
        assert loaded == config
        section_seeds = {
            loaded.benchmark.split_seed,
            loaded.worker.seed,
            loaded.ga.seed,
            loaded.execution.seed,
        }
        if loaded.baseline is not None:
            section_seeds.add(loaded.baseline.seed)
        assert section_seeds == {loaded.seed}
        if loaded.worker.backend == "api":
            assert loaded.worker.endpoint is not None
            assert loaded.worker.endpoint.startswith("https://openrouter.ai/")
            assert loaded.worker.api_key_env == "OPENROUTER_API_KEY"
            assert "/" in loaded.worker.model_tag


def test_graph_coloring_validation_verification_and_split_leakage() -> None:
    evolution, held_out = generate_graph_coloring_split(seed=11, evolution_count=5, held_out_count=5)
    assert {p.problem_id for p in evolution}.isdisjoint({p.problem_id for p in held_out})
    assert {p.generator_seed for p in evolution}.isdisjoint({p.generator_seed for p in held_out})
    assert {node for p in evolution for node in p.nodes}.isdisjoint(
        {node for p in held_out for node in p.nodes}
    )
    problem = evolution[0]
    valid = {node: index % problem.color_count for index, node in enumerate(problem.nodes)}
    raw = '{"colors": ' + str(valid).replace("'", '"') + '}'
    assert parse_color_assignment(raw) == valid
    missing = dict(list(valid.items())[:-1])
    assert not validate_color_assignment(problem, missing).is_syntactically_valid
    out_of_range = {node: problem.color_count for node in problem.nodes}
    assert not validate_color_assignment(problem, out_of_range).is_syntactically_valid
    score_a = score_graph_coloring_response(problem, raw).verification_result.score
    score_b = score_graph_coloring_response(problem, raw).verification_result.score
    assert score_a == score_b
    assert verify_color_assignment(problem, valid).score >= 0.0


def test_blackboard_permissions_visibility_verified_reads_and_invalidation() -> None:
    genome = static_topology("chain", node_count=3, seed=1)
    store = BlackboardStore(genome)
    draft = BlackboardRecord(
        record_id="r1", parent_ids=[], creator_node_id="worker_001",
        artifact_type="gpqa_answer", content={"answer": "A"}, evidence_status=EvidenceStatus.DRAFT,
        dependencies=[], confidence=0.0, timestamp=1.0,
    )
    store.add_record(draft)
    assert store.worker_readable_records("worker_002") == []
    store.transition("r1", EvidenceStatus.VALIDATED)
    store.transition("r1", EvidenceStatus.VERIFIED_CERTIFIED)
    assert [r.record_id for r in store.worker_readable_records("worker_002")] == ["r1"]
    assert store.worker_readable_records("worker_003") == []
    dep = BlackboardRecord(
        record_id="r2", parent_ids=["r1"], creator_node_id="worker_002",
        artifact_type="gpqa_answer", content={"answer": "A"}, evidence_status=EvidenceStatus.VERIFIED_CERTIFIED,
        dependencies=["r1"], confidence=0.0, timestamp=2.0,
    )
    store.add_record(dep)
    store.transition("r1", EvidenceStatus.REJECTED)
    assert store.records["r2"].evidence_status == EvidenceStatus.INCOMPLETE
    with pytest.raises(ValueError):
        store.add_record(dep.model_copy(update={"record_id": "r3"}))
    forbidden = dep.model_copy(update={"record_id": "r4", "creator_node_id": "worker_001", "artifact_type": "forbidden"})
    with pytest.raises(PermissionError):
        store.add_record(forbidden)


def test_final_aggregation_requires_verified_records() -> None:
    genome = static_topology("fully_connected", node_count=2, seed=2)
    store = BlackboardStore(genome)
    store.add_record(BlackboardRecord(
        record_id="candidate", parent_ids=[], creator_node_id="worker_001",
        artifact_type="gpqa_answer", content={"answer": "A"}, evidence_status=EvidenceStatus.VALIDATED,
        dependencies=[], confidence=0.0, timestamp=1.0, problem_family="gpqa", problem_id="p",
    ))
    solution, event = aggregate_first_verified(store, problem_id="p", artifact_type="gpqa_answer", run_id="run")
    assert solution is None
    assert event.payload["rejection_reasons"]
    store.transition("candidate", EvidenceStatus.VERIFIED_CERTIFIED)
    solution, _ = aggregate_first_verified(store, problem_id="p", artifact_type="gpqa_answer", run_id="run")
    assert solution is not None
    assert solution.provenance_records == ["candidate"]


def test_topology_viability_static_mutation_recombination_boundaries() -> None:
    genome = random_genome(genome_id="g", seed=3, node_count_bounds=(2, 4), edge_probability=1.0)
    assert validate_genome(genome).is_viable
    assert all(source != target for source, target in genome.visibility_graph.edges())
    fixed = static_topology("ring", node_count=3, seed=4)
    added = mutate_topology(fixed, operator="add_node", seed=5)
    assert added.rejected
    edge_mutation = mutate_topology(fixed, operator="remove_edge", seed=6)
    assert edge_mutation.genome is not None
    assert len(edge_mutation.genome.node_ids) == len(fixed.node_ids)
    other = static_topology("star", node_count=3, seed=7)
    first = recombine_topologies(fixed, other, seed=8)
    second = recombine_topologies(fixed, other, seed=8)
    assert first.genome is not None and second.genome is not None
    assert first.genome.visibility_graph.edges() == second.genome.visibility_graph.edges()


def test_blind_constructor_shape_excludes_scores_and_benchmark_data() -> None:
    summaries = [
        EvaluationSummary("g1", 0.5, 0.5, 0.0, 0.0, 10, 0.0, ["trace-a"]),
        EvaluationSummary("g2", 1.0, 1.0, 0.0, 0.0, 20, 0.0, ["trace-b"]),
    ]
    blind = build_blind_input(summaries, seed=9)
    assert blind.rank_order == ["g2", "g1"]
    payload = blind.__dict__
    forbidden = {"semantic_score", "trace_paths", "validation", "verification", "benchmark", "answer", "raw"}
    assert forbidden.isdisjoint(payload)
    population = [random_genome(genome_id="g1", seed=1), random_genome(genome_id="g2", seed=2)]
    children, record = next_generation(population, summaries, selection_mode="rank_survivor", seed=9)
    assert len(children) == 2
    assert "scores" not in record


def test_orchestrator_trace_reconstruction_and_verified_only_prompt(tmp_path: Path) -> None:
    question = load_smoke_gpqa()[0]
    genome = static_topology("fully_connected", node_count=2, seed=10)
    manifest = default_gpqa_manifest(seed=10)
    prompts: list[str] = []

    def completion(prompt: str) -> str:
        prompts.append(prompt)
        return "A"

    trace = run_synchronous_problem(
        genome=genome, problem=question, manifest=manifest, completion_fn=completion,
        run_id="trace_test", max_rounds=1, max_tokens=question.token_budget,
    )
    assert trace.final_candidate is not None
    assert all("DRAFT" not in prompt and "PLAUSIBLE" not in prompt for prompt in prompts)
    path = tmp_path / "trace.json"
    write_trace(trace, path)
    loaded = read_trace(path)
    assert loaded.records == trace.records
    assert trace_to_json(trace) == trace_to_json(loaded)
    metrics = compute_trace_metrics(trace)
    assert metrics["token_cost"] == trace.token_usage["total"]
    assert metrics["final_node_count"] == len(genome.node_ids)


def test_solo_baseline_compute_matching_and_manifest_parity() -> None:
    question = load_smoke_gpqa()[0]
    manifest = default_gpqa_manifest(seed=12)
    result = run_solo_baseline(problem=question, manifest=manifest, token_budget=200, completion_fn=lambda prompt: "A")
    assert result.comparable
    assert result.token_budget == 200
    assert result.final_score == 1.0
    assert_manifest_parity(manifest, manifest, token_budget_match=True)
    changed = WorkerManifest(**{**manifest.model_dump(), "model_tag": "different"})
    with pytest.raises(ValueError):
        assert_manifest_parity(manifest, changed, token_budget_match=True)


def test_smoke_experiments_run_all_paths(tmp_path: Path) -> None:
    out = str(tmp_path)
    gc = run_evolution_smoke(family="graph_coloring", selection_mode="scalar", seed=13, output_dir=out)
    gpqa = run_evolution_smoke(family="gpqa", selection_mode="rank_survivor", seed=13, output_dir=out)
    transfer = run_transfer_smoke(selection_mode="scalar", seed=13, output_dir=out)
    assert gc["experiment_type"] == "graph_coloring_evolution"
    assert gpqa["selection_mode"] == "rank_survivor"
    assert transfer["frozen_before_gpqa"] is True
    assert transfer["trace_paths"]
    assert transfer["baseline_budget"]
    assert gc["trace_paths"]
    assert gc["baseline_budget"]
    assert set(gc["champion_genome"]["mutation_metadata"]).issuperset({"operator", "seed"})
    source_config = Path("evo_blackboard/configs/gpqa_evolution.toml")
    isolated_config = tmp_path / "gpqa_evolution.toml"
    isolated_config.write_text(
        source_config.read_text(encoding="utf-8").replace(
            'output_dir = "runs/gpqa_evolution"',
            f'output_dir = "{tmp_path / "configured_gpqa"}"',
        ),
        encoding="utf-8",
    )
    configured = run_configured_smoke(
        isolated_config,
        completion_fn=lambda prompt: "A" if "time-of-flight" in prompt else "C",
    )
    assert configured["experiment_type"] == "gpqa_evolution"
