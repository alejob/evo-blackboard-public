from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from evo_blackboard.evolution.selection import (
    BlindConstructorInput,
    EvaluationSummary,
    build_blind_input,
    construct_next_generation,
    rank_evaluation_summaries,
    scalar_fitness,
)
from evo_blackboard.experiments.smoke import (
    _assert_baselines_eligible_for_comparison,
    run_evolution_smoke,
)
from evo_blackboard.genomes.topology import random_genome
from evo_blackboard.metrics.tracing import read_trace


def _valid_graph_coloring_completion(prompt: str) -> str:
    nodes_start = prompt.index("Nodes: ") + len("Nodes: ")
    nodes_end = prompt.index("\nEdges:", nodes_start)
    edges_start = prompt.index("Edges: ") + len("Edges: ")
    edges_end = prompt.index("\nAllowed colors:", edges_start)
    colors_start = prompt.index("Allowed colors: integers 0 through ")
    colors_end = prompt.index("\n", colors_start)
    nodes = json.loads(prompt[nodes_start:nodes_end])
    edges = [tuple(edge) for edge in json.loads(prompt[edges_start:edges_end])]
    color_count = int(prompt[colors_start:colors_end].rsplit(" ", 1)[-1]) + 1
    adjacency = {node_id: set() for node_id in nodes}
    for source, target in edges:
        adjacency[source].add(target)
        adjacency[target].add(source)

    assignment: dict[str, int] = {}
    ordered = sorted(nodes, key=lambda node_id: (-len(adjacency[node_id]), node_id))

    def assign(index: int) -> bool:
        if index == len(ordered):
            return True
        node_id = ordered[index]
        forbidden = {
            assignment[neighbor]
            for neighbor in adjacency[node_id]
            if neighbor in assignment
        }
        for color in range(color_count):
            if color in forbidden:
                continue
            assignment[node_id] = color
            if assign(index + 1):
                return True
            del assignment[node_id]
        return False

    assert assign(0), "test generator unexpectedly produced an uncolorable graph"
    return json.dumps({"colors": {node_id: assignment[node_id] for node_id in nodes}})


def _run_graph_study_fixture(tmp_path: Path) -> dict:
    seed = 3601
    return run_evolution_smoke(
        family="graph_coloring",
        selection_mode="rank_survivor",
        seed=seed,
        completion_fn=_valid_graph_coloring_completion,
        output_dir=str(tmp_path),
        ga_config={
            "population_size": 2,
            "generations": 1,
            "max_generations": 1,
            "min_nodes": 2,
            "max_nodes": 2,
            "fixed_node_count": True,
            "edge_probability": 0.5,
        },
        execution_config={"max_rounds": 2, "max_tokens": 1536},
        benchmark_config={
            "evolution_count": 1,
            "held_out_count": 1,
            "graph_generator": {
                "version": "task_036_test_v1",
                "min_nodes": 5,
                "max_nodes": 5,
                "color_count": 3,
                "cross_color_edge_probability": 0.45,
                "ensure_chromatic_clique": True,
                "problem_token_budget": 1536,
                "problem_max_steps": 2,
            },
        },
        baseline_config={"token_budget": 1536, "seed": seed},
        evaluate_no_communication_control=True,
    )


def test_graph_runner_freezes_an_evaluated_champion_before_configured_held_out(
    tmp_path: Path,
) -> None:
    summary = _run_graph_study_fixture(tmp_path)
    generation = summary["generation_records"][0]
    provenance = summary["champion_provenance"]

    assert provenance["evaluated"] is True
    assert provenance["source_generation"] == 0
    assert provenance["rank"] == 0
    assert provenance["selection_reason"] == "ranked_0_final_evaluated_population"
    assert provenance["frozen_before_held_out_materialization"] is True
    assert summary["champion_genome"]["genome_id"] == generation["rank_signal"][0]
    assert summary["champion_genome"]["genome_id"] in {
        item["genome_id"] for item in generation["evaluated_population"]
    }
    assert generation["champion_candidate"]["genome_id"] == summary["champion_genome"]["genome_id"]
    assert generation["generation_wall_time_ms"] >= 0.0

    held_out_phase = summary["held_out_phase"]
    assert held_out_phase["materialized_after_champion_freeze"] is True
    assert held_out_phase["champion_genome_id"] == summary["champion_genome"]["genome_id"]
    assert held_out_phase["problem_ids"] == summary["held_out_problem_ids"]
    assert set(summary["evolution_problem_ids"]).isdisjoint(summary["held_out_problem_ids"])

    held_trace = read_trace(summary["trace_paths"][0])
    assert held_trace.problem.token_budget == 1536
    assert held_trace.requested_token_budget == 1536
    assert held_trace.problem.raw_input["generation_profile"]["version"] == "task_036_test_v1"
    assert held_trace.problem.raw_input["split_label"] == "held_out"

    control_genome = summary["no_communication_control_genome"]
    assert control_genome["node_ids"] == summary["champion_genome"]["node_ids"]
    assert all(
        not targets
        for targets in control_genome["visibility_graph"]["adjacency"].values()
    )
    for frozen_field in (
        "nodes",
        "schedule",
        "read_permissions",
        "write_permissions",
        "evidence_transition_policy",
        "aggregation_rules",
        "node_count_bounds",
        "fixed_node_count",
    ):
        assert control_genome[frozen_field] == summary["champion_genome"][frozen_field]

    control_traces = [
        read_trace(path) for path in summary["no_communication_trace_paths"]
    ]
    assert [trace.problem.problem_id for trace in control_traces] == [
        trace.problem.problem_id for trace in [held_trace]
    ]
    assert control_traces[0].requested_token_budget == held_trace.requested_token_budget
    assert control_traces[0].worker_manifest == held_trace.worker_manifest


def test_graph_runner_phase_metrics_and_condition_comparison_reconcile(
    tmp_path: Path,
) -> None:
    summary = _run_graph_study_fixture(tmp_path)
    phase_metrics = summary["phase_metrics"]
    evolution_traces = [read_trace(path) for path in summary["evolution_trace_paths"]]
    held_traces = [read_trace(path) for path in summary["trace_paths"]]

    assert set(phase_metrics) == {
        "evolution_search",
        "evolved_held_out",
        "solo_held_out",
        "fixed_n_no_communication_held_out",
    }
    assert phase_metrics["evolution_search"]["token_total"] == sum(
        trace.token_usage["total"] for trace in evolution_traces
    )
    assert phase_metrics["evolution_search"]["execution_time_ms"] == pytest.approx(
        sum(trace.execution_time_ms for trace in evolution_traces)
    )
    assert phase_metrics["evolved_held_out"]["token_total"] == sum(
        trace.token_usage["total"] for trace in held_traces
    )
    assert phase_metrics["evolved_held_out"]["execution_time_ms"] == pytest.approx(
        sum(trace.execution_time_ms for trace in held_traces)
    )
    assert phase_metrics["solo_held_out"]["token_total"] == sum(
        item["token_used"] for item in summary["baseline_budget"]
    )
    assert phase_metrics["solo_held_out"]["execution_time_ms"] == pytest.approx(
        sum(item["execution_time_ms"] for item in summary["baseline_budget"])
    )
    assert all(item["wall_time_ms"] >= 0.0 for item in phase_metrics.values())

    control_traces = [
        read_trace(path) for path in summary["no_communication_trace_paths"]
    ]
    assert phase_metrics["fixed_n_no_communication_held_out"]["token_total"] == sum(
        trace.token_usage["total"] for trace in control_traces
    )
    assert phase_metrics["fixed_n_no_communication_held_out"][
        "execution_time_ms"
    ] == pytest.approx(sum(trace.execution_time_ms for trace in control_traces))

    topology_comparison = summary["topology_ablation_comparison"]
    assert topology_comparison["replicate_id"] == "graph_coloring_3601"
    assert topology_comparison["left_condition"] == "evolved_topology"
    assert topology_comparison["right_condition"] == "fixed_n_no_communication"
    assert topology_comparison["delta_direction"] == "left_minus_right"
    assert topology_comparison["problem_count"] == 1
    assert len(topology_comparison["rows"]) == 1

    comparison = summary["condition_comparison"]
    assert comparison["replicate_id"] == "graph_coloring_3601"
    assert comparison["problem_count"] == 1
    assert comparison["comparable_problem_count"] == 1
    assert len(comparison["rows"]) == 1
    row = comparison["rows"][0]
    assert row["problem_id"] == summary["held_out_problem_ids"][0]
    assert row["evolved_correct"] is True
    assert isinstance(row["solo_correct"], bool)
    assert "actual_tokens" in comparison
    assert "execution_time_ms" in comparison
    assert "paired_outcomes" in comparison


def test_strict_runner_rejects_worker_failures_before_fitness(tmp_path: Path) -> None:
    def fail_completion(_prompt: str) -> str:
        raise RuntimeError("simulated provider failure")

    with pytest.raises(
        RuntimeError,
        match=r"evolution trace .*calls_failed=1, budget_overruns=0",
    ):
        run_evolution_smoke(
            family="graph_coloring",
            selection_mode="rank_survivor",
            seed=3602,
            completion_fn=fail_completion,
            output_dir=str(tmp_path),
            ga_config={
                "population_size": 1,
                "generations": 1,
                "max_generations": 1,
                "min_nodes": 1,
                "max_nodes": 1,
                "fixed_node_count": True,
            },
            execution_config={"max_rounds": 1, "max_tokens": 1536},
            benchmark_config={
                "evolution_count": 1,
                "held_out_count": 1,
                "graph_generator": {
                    "version": "strict_failure_test_v1",
                    "min_nodes": 4,
                    "max_nodes": 4,
                    "color_count": 3,
                    "problem_token_budget": 1536,
                    "problem_max_steps": 1,
                },
            },
            baseline_config={"token_budget": 1536, "seed": 3602},
            fail_on_worker_error=True,
        )


def test_strict_baseline_eligibility_rejects_noncomparable_or_estimated_live_results() -> None:
    with pytest.raises(RuntimeError, match="ineligible for comparison"):
        _assert_baselines_eligible_for_comparison(
            [
                {
                    "over_budget": False,
                    "comparable": False,
                    "reason": "simulated execution failure",
                    "token_count_source": "provider",
                }
            ],
            completion_mode="fake",
            fail_on_worker_error=True,
            require_provider_token_counts=False,
        )

    with pytest.raises(RuntimeError, match="expected 'provider'"):
        _assert_baselines_eligible_for_comparison(
            [
                {
                    "over_budget": False,
                    "comparable": True,
                    "reason": "comparable",
                    "token_count_source": "estimated",
                }
            ],
            completion_mode="live_api",
            fail_on_worker_error=False,
            require_provider_token_counts=True,
        )


def test_fixed_n_constructor_ids_stay_unique_across_six_configured_generations() -> None:
    def run_sequence() -> tuple[list[list[str]], list[list[dict]]]:
        base_seed = 41001
        population = [
            random_genome(
                genome_id=f"genome_{index:03d}",
                seed=base_seed + index,
                node_count_bounds=(4, 4),
                fixed_node_count=True,
                edge_probability=0.35,
            )
            for index in range(6)
        ]
        ranking_rng = random.Random(4)
        generation_ids: list[list[str]] = []
        generation_attempts: list[list[dict]] = []

        for generation in range(6):
            rank_order = [genome.genome_id for genome in population]
            ranking_rng.shuffle(rank_order)
            survivor_labels = {
                genome_id: rank < len(population) // 2
                for rank, genome_id in enumerate(rank_order)
            }
            blind_input = BlindConstructorInput(
                genome_ids=sorted(rank_order),
                rank_order=rank_order,
                survivor_labels=survivor_labels,
                parent_eligible_labels=survivor_labels.copy(),
                seed=base_seed + generation,
            )

            population, audit = construct_next_generation(
                population,
                constructor_input=blind_input,
            )
            genome_ids = [genome.genome_id for genome in population]
            assert len(genome_ids) == len(set(genome_ids)) == 6
            assert all(len(genome.node_ids) == 4 for genome in population)

            for attempt in audit["operator_attempts"]:
                assert attempt["operator"] not in {"add_node", "remove_node"}
                child_id = attempt["child_genome_id"]
                if child_id is None:
                    continue
                assert attempt["operator_generated_genome_id"]
                assert f"constructor_{base_seed + generation}_" in child_id
                assert f"slot_{genome_ids.index(child_id):03d}" in child_id
                assert f"attempt_{attempt['attempt']:03d}" in child_id
                child = population[genome_ids.index(child_id)]
                assert (
                    child.mutation_metadata["operator_generated_genome_id"]
                    == attempt["operator_generated_genome_id"]
                )

            generation_ids.append(genome_ids)
            generation_attempts.append(audit["operator_attempts"])

        return generation_ids, generation_attempts

    first = run_sequence()
    second = run_sequence()
    assert first == second


def test_exact_lexicographic_ranking_prioritizes_certified_success_over_cost() -> None:
    cheaper_never_exact = EvaluationSummary(
        genome_id="cheap_never_exact",
        semantic_score=0.99,
        verification_success_rate=0.0,
        parse_failure_rate=0.0,
        false_positive_rate=0.0,
        token_cost=100,
        coordination_overhead=1.0,
        trace_paths=["cheap.json"],
        exact_success_rate=0.0,
    )
    more_exact_higher_cost = EvaluationSummary(
        genome_id="more_exact_higher_cost",
        semantic_score=0.80,
        verification_success_rate=0.1,
        parse_failure_rate=0.0,
        false_positive_rate=0.0,
        token_cost=60_000,
        coordination_overhead=100.0,
        trace_paths=["exact.json"],
        exact_success_rate=0.25,
    )
    summaries = [cheaper_never_exact, more_exact_higher_cost]

    assert scalar_fitness(cheaper_never_exact) > scalar_fitness(
        more_exact_higher_cost
    )
    ranked = rank_evaluation_summaries(
        summaries,
        ranking_mode="exact_lexicographic",
    )
    assert [item.genome_id for item in ranked] == [
        "more_exact_higher_cost",
        "cheap_never_exact",
    ]

    blind_input = build_blind_input(
        summaries,
        seed=41001,
        ranking_mode="exact_lexicographic",
    )
    assert blind_input.rank_order == [
        "more_exact_higher_cost",
        "cheap_never_exact",
    ]
    assert blind_input.survivor_labels == {
        "more_exact_higher_cost": True,
        "cheap_never_exact": False,
    }
