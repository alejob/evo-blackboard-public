from __future__ import annotations

import inspect
from pathlib import Path

from evo_blackboard.agents.local_model import default_gpqa_manifest
from evo_blackboard.baselines.solo import compare_baseline_conditions, run_solo_baseline
from evo_blackboard.benchmarks.gpqa import load_smoke_gpqa
from evo_blackboard.evolution.operators import mutate_topology
from evo_blackboard.evolution.selection import (
    BlindConstructorInput,
    construct_next_generation,
)
from evo_blackboard.experiments.smoke import run_evolution_smoke
from evo_blackboard.genomes.topology import make_genome, static_topology, validate_genome


def test_add_node_with_sparse_ids_uses_the_first_available_id() -> None:
    parent = make_genome(
        genome_id="sparse_parent",
        node_ids=["worker_003", "worker_004"],
        edges=[],
        seed=1,
        node_count_bounds=(1, 6),
        fixed_node_count=False,
    )

    result = mutate_topology(parent, operator="add_node", seed=2)

    assert not result.rejected
    assert result.genome is not None
    assert result.genome.node_ids == ["worker_003", "worker_004", "worker_001"]
    assert validate_genome(result.genome).is_viable


def test_topology_mutation_preserves_frozen_institutional_profile() -> None:
    base = static_topology("fully_connected", node_count=2, seed=3)
    parent = base.model_copy(
        update={
            "visibility_graph": base.visibility_graph.model_copy(
                update={"adjacency": {node_id: {} for node_id in base.node_ids}},
                deep=True,
            ),
            "evidence_transition_policy": {"policy": "frozen"},
            "aggregation_rules": {"aggregation": "frozen"},
            "read_permissions": {
                node_id: [*base.read_permissions[node_id], "custom_evidence"]
                for node_id in base.node_ids
            },
            "write_permissions": {
                node_id: [*base.write_permissions[node_id], "custom_evidence"]
                for node_id in base.node_ids
            },
        },
        deep=True,
    )

    result = mutate_topology(parent, operator="add_edge", seed=4)

    assert not result.rejected
    assert result.genome is not None
    child = result.genome
    assert child.evidence_transition_policy == parent.evidence_transition_policy
    assert child.aggregation_rules == parent.aggregation_rules
    assert child.read_permissions == parent.read_permissions
    assert child.write_permissions == parent.write_permissions
    assert child.schedule == parent.schedule
    assert child.nodes == parent.nodes


def test_constructor_api_is_blind_and_audits_operator_attempts() -> None:
    population = [
        static_topology("chain", node_count=2, seed=5),
        static_topology("fully_connected", node_count=2, seed=6),
    ]
    blind_input = BlindConstructorInput(
        genome_ids=[genome.genome_id for genome in population],
        rank_order=[genome.genome_id for genome in population],
        survivor_labels={population[0].genome_id: True, population[1].genome_id: False},
        parent_eligible_labels={population[0].genome_id: True, population[1].genome_id: False},
        seed=7,
    )

    children, audit = construct_next_generation(
        population,
        constructor_input=blind_input,
    )

    assert "summaries" not in inspect.signature(construct_next_generation).parameters
    assert len(children) == len(population)
    assert audit["blind_input"] == {
        "genome_ids": blind_input.genome_ids,
        "rank_order": blind_input.rank_order,
        "survivor_labels": blind_input.survivor_labels,
        "parent_eligible_labels": blind_input.parent_eligible_labels,
        "seed": blind_input.seed,
    }
    assert "selector_scores" not in audit
    assert audit["operator_attempts"]
    assert all("rejected" in attempt for attempt in audit["operator_attempts"])


def test_evolution_honors_fixed_node_count_and_persists_training_traces(
    tmp_path: Path,
) -> None:
    summary = run_evolution_smoke(
        family="gpqa",
        selection_mode="rank_survivor",
        seed=8,
        completion_fn=lambda _prompt: "A",
        output_dir=str(tmp_path),
        ga_config={
            "population_size": 2,
            "generations": 1,
            "max_generations": 1,
            "min_nodes": 2,
            "max_nodes": 2,
            "fixed_node_count": True,
            "edge_probability": 0.25,
        },
        benchmark_config={"evolution_count": 1, "held_out_count": 1},
        execution_config={"max_rounds": 1, "max_tokens": 512},
        baseline_config={"token_budget": 512, "seed": 8},
    )

    generation = summary["generation_records"][0]
    assert all(
        len(genome_payload["node_ids"]) == 2
        for genome_payload in generation["evaluated_population"]
    )
    assert generation["constructor"]["operator_attempts"]
    assert summary["evolution_trace_paths"]
    assert all(Path(path).is_file() for path in summary["evolution_trace_paths"])


def test_solo_baseline_uses_unverified_prior_attempt_for_self_correction() -> None:
    question = load_smoke_gpqa()[0]
    manifest = default_gpqa_manifest(seed=9)
    prompts: list[str] = []

    def completion(prompt: str) -> str:
        prompts.append(prompt)
        return "A" if "UNVERIFIED_PRIOR_SELF_ATTEMPT" in prompt else "B"

    result = run_solo_baseline(
        problem=question,
        manifest=manifest,
        token_budget=1200,
        completion_fn=completion,
    )

    assert result.attempts >= 2
    assert result.final_score == 1.0
    assert "UNVERIFIED_PRIOR_SELF_ATTEMPT" not in prompts[0]
    assert "<prior_attempt>\nB\n</prior_attempt>" in prompts[1]


def test_baseline_comparison_checks_seed_generation_limit_and_context_window() -> None:
    evolved = default_gpqa_manifest(seed=10)
    baseline = evolved.model_copy(
        update={"seed": 11, "num_predict": 64, "num_ctx": 16384}
    )
    comparison = compare_baseline_conditions(
        evolved,
        baseline,
        evolved_token_budget=500,
        baseline_token_budget=500,
        evolved_split_ids=["p1"],
        baseline_split_ids=["p1"],
        evolved_prompt_identity="prompt-id",
        baseline_prompt_identity="prompt-id",
    )
    assert not comparison.comparable
    assert comparison.manifest_mismatches == ["seed", "num_predict", "num_ctx"]
