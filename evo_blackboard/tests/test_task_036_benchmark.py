from __future__ import annotations

import json
from itertools import combinations

import pytest
from pydantic import ValidationError

from evo_blackboard.benchmarks.graph_coloring import (
    _planted_color_witness,
    generate_graph_coloring_partition,
    generate_graph_coloring_split,
    graph_coloring_instance_fingerprint,
    parse_color_assignment,
    render_graph_coloring_prompt,
    verify_color_assignment,
)
from evo_blackboard.agents.local_model import (
    estimate_prompt_tokens_for_budget,
    estimate_tokens,
    render_fixed_worker_prompt,
)
from evo_blackboard.genomes.contracts import (
    BenchmarkSplitConfig,
    GraphColoringGeneratorConfig,
)


def _contains_clique(nodes: list[str], edges: list[tuple[str, str]], size: int) -> bool:
    canonical_edges = {frozenset(edge) for edge in edges}
    return any(
        all(frozenset(pair) in canonical_edges for pair in combinations(candidate, 2))
        for candidate in combinations(nodes, size)
    )


def test_configured_graph_partitions_are_deterministic_and_independently_materializable() -> None:
    profile = GraphColoringGeneratorConfig(
        version="serious_v1",
        min_nodes=10,
        max_nodes=14,
        color_count=4,
        cross_color_edge_probability=0.41,
        ensure_chromatic_clique=True,
        problem_token_budget=3072,
        problem_max_steps=4,
    )

    first = generate_graph_coloring_split(
        seed=501,
        evolution_count=6,
        held_out_count=5,
        generation_config=profile,
    )
    second = generate_graph_coloring_split(
        seed=501,
        evolution_count=6,
        held_out_count=5,
        generation_config=profile.model_dump(mode="json"),
    )
    assert first == second

    evolution, held_out = first
    assert evolution == generate_graph_coloring_partition(
        seed=501,
        count=6,
        split_label="evolution",
        generation_config=profile,
    )
    assert held_out == generate_graph_coloring_partition(
        seed=501,
        count=5,
        split_label="held_out",
        seed_offset=6,
        generation_config=profile,
    )


def test_worker_prompt_uses_compact_aliases_and_maps_them_back_for_verification() -> None:
    profile = GraphColoringGeneratorConfig(
        version="planted_k_color_v2",
        min_nodes=28,
        max_nodes=28,
        color_count=3,
        cross_color_edge_probability=0.42,
        ensure_chromatic_clique=True,
        problem_token_budget=8192,
        problem_max_steps=3,
    )
    problem = generate_graph_coloring_partition(
        seed=41011,
        count=1,
        split_label="evolution",
        generation_config=profile,
    )[0]
    task_prompt = render_graph_coloring_prompt(problem)
    assert '"v1"' in task_prompt
    assert all(node_id not in task_prompt for node_id in problem.nodes)

    witness = _planted_color_witness(
        problem.nodes,
        seed=problem.generator_seed,
        color_count=problem.color_count,
    )
    aliased = {
        f"v{index + 1}": witness[node_id]
        for index, node_id in enumerate(problem.nodes)
    }
    parsed = parse_color_assignment(json.dumps({"colors": aliased}), problem)
    assert parsed == witness
    assert verify_color_assignment(problem, parsed).is_semantically_correct

    full_prompt = render_fixed_worker_prompt(
        task_prompt,
        node_id="worker_001",
        step=0,
    )
    conservative = estimate_prompt_tokens_for_budget(full_prompt)
    assert len(full_prompt) < 4000
    assert estimate_tokens(full_prompt) < conservative < problem.token_budget


def test_generation_profile_controls_size_budget_steps_and_density_metadata() -> None:
    profile = GraphColoringGeneratorConfig(
        version="density_v1",
        min_nodes=12,
        max_nodes=12,
        color_count=4,
        cross_color_edge_probability=0.63,
        ensure_chromatic_clique=True,
        problem_token_budget=4096,
        problem_max_steps=5,
    )
    problem = generate_graph_coloring_partition(
        seed=702,
        count=1,
        split_label="evolution",
        generation_config=profile,
    )[0]

    assert len(problem.nodes) == 12
    assert problem.color_count == 4
    assert problem.token_budget == 4096
    assert problem.max_steps == 5
    assert problem.generation_profile["version"] == "density_v1"
    assert problem.generation_profile["cross_color_edge_probability"] == 0.63
    assert problem.generation_profile["realized_node_count"] == 12
    assert problem.generation_profile["realized_edge_count"] == len(problem.edges)
    assert problem.generation_profile["realized_edge_density"] == pytest.approx(
        len(problem.edges) / (12 * 11 / 2)
    )

    raw_input = problem.to_problem_specification().raw_input
    assert raw_input["generation_profile"] == problem.generation_profile
    assert raw_input["instance_fingerprint"] == problem.instance_fingerprint


def test_chromatic_clique_and_planted_witness_prove_exact_k_chromatic_number() -> None:
    profile = GraphColoringGeneratorConfig(
        version="exact_k_v1",
        min_nodes=11,
        max_nodes=11,
        color_count=4,
        cross_color_edge_probability=0.2,
        ensure_chromatic_clique=True,
    )
    problem = generate_graph_coloring_partition(
        seed=811,
        count=1,
        split_label="evolution",
        generation_config=profile,
    )[0]

    witness = _planted_color_witness(
        problem.nodes,
        seed=problem.generator_seed,
        color_count=profile.color_count,
    )
    assert verify_color_assignment(problem, witness).is_semantically_correct
    assert set(witness.values()) == set(range(profile.color_count))
    assert _contains_clique(problem.nodes, problem.edges, profile.color_count)


def test_instance_fingerprint_is_canonical_and_split_fingerprints_are_disjoint() -> None:
    original = graph_coloring_instance_fingerprint(
        nodes=["a", "b", "c"],
        edges=[("a", "b"), ("c", "a")],
        color_count=3,
    )
    reordered_edges = graph_coloring_instance_fingerprint(
        nodes=["x", "y", "z"],
        edges=[("x", "z"), ("y", "x")],
        color_count=3,
    )
    changed_constraint = graph_coloring_instance_fingerprint(
        nodes=["a", "b", "c"],
        edges=[("a", "b"), ("c", "a")],
        color_count=2,
    )
    assert original == reordered_edges
    assert original != changed_constraint
    assert original.startswith("sha256:")

    evolution, held_out = generate_graph_coloring_split(
        seed=919,
        evolution_count=8,
        held_out_count=7,
        generation_config={
            "version": "disjoint_v1",
            "min_nodes": 10,
            "max_nodes": 15,
            "color_count": 4,
            "cross_color_edge_probability": 0.37,
            "ensure_chromatic_clique": True,
            "problem_token_budget": 2048,
            "problem_max_steps": 3,
        },
    )
    assert {item.generator_seed for item in evolution}.isdisjoint(
        item.generator_seed for item in held_out
    )
    assert {item.instance_fingerprint for item in evolution}.isdisjoint(
        item.instance_fingerprint for item in held_out
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"version": " "},
        {"min_nodes": 8, "max_nodes": 7},
        {"cross_color_edge_probability": 1.01},
        {"problem_token_budget": 0},
        {"problem_max_steps": 0},
        {
            "min_nodes": 3,
            "max_nodes": 8,
            "color_count": 4,
            "ensure_chromatic_clique": True,
        },
        {"unknown_generator_setting": True},
    ],
)
def test_graph_generator_config_rejects_invalid_profiles(payload: dict) -> None:
    with pytest.raises(ValidationError):
        GraphColoringGeneratorConfig.model_validate(payload)


def test_benchmark_config_types_graph_generator_and_preserves_legacy_defaults() -> None:
    legacy = BenchmarkSplitConfig(
        family="graph_coloring",
        split_seed=3,
    )
    assert legacy.graph_generator is None
    legacy_problem = generate_graph_coloring_partition(
        seed=3,
        count=1,
        split_label="evolution",
    )[0]
    assert 4 <= len(legacy_problem.nodes) <= 7
    assert legacy_problem.color_count == 3
    assert legacy_problem.token_budget == 512
    assert legacy_problem.max_steps == 3
    assert legacy_problem.generation_profile["version"] == "smoke_v1"
    assert legacy_problem.generation_profile["cross_color_edge_probability"] == 0.28
    assert legacy_problem.generation_profile["ensure_chromatic_clique"] is False

    configured = BenchmarkSplitConfig.model_validate(
        {
            "family": "graph_coloring",
            "split_seed": 3,
            "graph_generator": {
                "version": "typed_v1",
                "min_nodes": 9,
                "max_nodes": 12,
                "color_count": 3,
                "cross_color_edge_probability": 0.4,
                "ensure_chromatic_clique": True,
                "problem_token_budget": 2048,
                "problem_max_steps": 4,
            },
        }
    )
    assert isinstance(configured.graph_generator, GraphColoringGeneratorConfig)

    with pytest.raises(ValidationError, match="only valid for graph_coloring"):
        BenchmarkSplitConfig.model_validate(
            {
                "family": "gpqa",
                "split_seed": 3,
                "graph_generator": {"version": "not_applicable"},
            }
        )


@pytest.mark.parametrize(
    ("kwargs", "error_type"),
    [
        ({"seed": True, "count": 1, "split_label": "evolution"}, TypeError),
        ({"seed": 1, "count": 0, "split_label": "evolution"}, ValueError),
        ({"seed": 1, "count": 1, "split_label": "test"}, ValueError),
        (
            {"seed": 1, "count": 1, "split_label": "held_out", "seed_offset": -1},
            ValueError,
        ),
    ],
)
def test_partition_request_validation_is_explicit(kwargs: dict, error_type: type[Exception]) -> None:
    with pytest.raises(error_type):
        generate_graph_coloring_partition(**kwargs)
