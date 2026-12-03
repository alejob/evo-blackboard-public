from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evo_blackboard.evolution.selection import (
    EvaluationSummary,
    rank_well_colored_nodes_only,
    select_historical_well_colored_nodes_champion,
)
from evo_blackboard.experiments.graph_coloring_study import (
    build_study_plan,
    load_graph_coloring_study,
)
from evo_blackboard.experiments.smoke import (
    _standard_evaluation_summary,
    run_evolution_smoke,
)
from evo_blackboard.genomes.contracts import (
    GAConfig,
    ProblemSpecification,
    QualityEfficiencyObjectiveConfig,
    QualityOnlyObjectiveConfig,
    RunTrace,
    TraceEvent,
)
from evo_blackboard.genomes.topology import static_topology


def _summary(
    genome_id: str,
    quality: float,
    *,
    semantic: float,
    exact: float,
    tokens: int,
    parse_failure: float,
    false_positive: float,
) -> EvaluationSummary:
    return EvaluationSummary(
        genome_id=genome_id,
        semantic_score=semantic,
        verification_success_rate=exact,
        parse_failure_rate=parse_failure,
        false_positive_rate=false_positive,
        token_cost=tokens,
        coordination_overhead=float(tokens),
        trace_paths=[f"{genome_id}.json"],
        exact_success_rate=exact,
        well_colored_node_fraction=quality,
        well_colored_node_count=int(quality * 100),
        node_observation_count=100,
    )


def test_quality_only_ranking_ignores_every_non_node_quality_variable() -> None:
    objective = QualityOnlyObjectiveConfig()
    higher_node_quality = _summary(
        "expensive_bad_diagnostics",
        0.81,
        semantic=0.0,
        exact=0.0,
        tokens=9_999_999,
        parse_failure=1.0,
        false_positive=1.0,
    )
    lower_node_quality = _summary(
        "cheap_exact",
        0.80,
        semantic=1.0,
        exact=1.0,
        tokens=1,
        parse_failure=0.0,
        false_positive=0.0,
    )

    ranked = rank_well_colored_nodes_only(
        [lower_node_quality, higher_node_quality],
        objective=objective,
    )

    assert [item.genome_id for item in ranked] == [
        "expensive_bad_diagnostics",
        "cheap_exact",
    ]


def test_quality_only_tie_break_is_identity_and_archive_never_regresses() -> None:
    objective = QualityOnlyObjectiveConfig()
    incumbent = _summary(
        "z_incumbent",
        0.9,
        semantic=0.0,
        exact=0.0,
        tokens=1000,
        parse_failure=0.0,
        false_positive=0.0,
    )
    tied = _summary(
        "a_tied",
        0.9,
        semantic=1.0,
        exact=1.0,
        tokens=1,
        parse_failure=0.0,
        false_positive=0.0,
    )
    worse = _summary(
        "better_everywhere_else",
        0.89,
        semantic=1.0,
        exact=1.0,
        tokens=1,
        parse_failure=0.0,
        false_positive=0.0,
    )

    assert [
        item.genome_id
        for item in rank_well_colored_nodes_only(
            [incumbent, tied],
            objective=objective,
        )
    ] == ["a_tied", "z_incumbent"]
    assert (
        select_historical_well_colored_nodes_champion(
            incumbent,
            [tied, worse],
            objective=objective,
        )
        is incumbent
    )


def _graph_trace(
    problem_id: str,
    *,
    nodes: list[str],
    edges: list[list[str]],
    observations: list[dict[str, object]],
) -> RunTrace:
    problem = ProblemSpecification(
        problem_id=problem_id,
        family="graph_coloring",
        description="quality-only metric fixture",
        raw_input={"nodes": nodes, "edges": edges},
        token_budget=100,
        max_steps=1,
    )
    return RunTrace(
        run_id=f"run_{problem_id}",
        seed=1,
        genome=static_topology(
            "fully_connected",
            node_count=1,
            seed=1,
        ),
        problem=problem,
        token_usage={"total": 10},
        events=[
            TraceEvent(
                event_id=f"event_{problem_id}_{index}",
                step=index,
                event_type="verification_completed",
                payload={"verification_result": observation},
            )
            for index, observation in enumerate(observations)
        ],
        execution_time_ms=1.0,
    )


def test_node_quality_uses_best_node_attempt_and_global_node_denominator() -> None:
    first = _graph_trace(
        "p1",
        nodes=["a", "b", "c", "d", "e", "f"],
        edges=[
            ["a", "b"],
            ["c", "d"],
            ["a", "c"],
            ["b", "c"],
            ["a", "d"],
        ],
        observations=[
            {
                "is_semantically_correct": False,
                "score": 0.6,
                "feedback_details": {
                    "conflicts": [["a", "b"], ["c", "d"]],
                    "edge_count": 5,
                },
            },
            {
                "is_semantically_correct": False,
                "score": 0.4,
                "feedback_details": {
                    "conflicts": [
                        ["a", "b"],
                        ["a", "c"],
                        ["b", "c"],
                    ],
                    "edge_count": 5,
                },
            },
        ],
    )
    second = _graph_trace(
        "p2",
        nodes=["g", "h", "i", "j"],
        edges=[["g", "h"]],
        observations=[
            {
                "is_semantically_correct": True,
                "score": 1.0,
                "feedback_details": {"conflicts": [], "edge_count": 1},
            }
        ],
    )

    summary = _standard_evaluation_summary(
        "genome",
        [first, second],
        ["p1.json", "p2.json"],
    )

    # p1's second attempt has more bad edges but only three conflicted nodes,
    # so it beats the first attempt's four conflicted nodes for this objective.
    assert summary.semantic_score == pytest.approx(0.8)
    assert summary.well_colored_node_count == 7
    assert summary.node_observation_count == 10
    assert summary.well_colored_node_fraction == pytest.approx(0.7)
    assert summary.minimum_well_colored_node_fraction == pytest.approx(0.5)


def test_quality_only_config_is_opt_in_graph_coloring_and_mutually_exclusive() -> None:
    configured = GAConfig(
        seed=1,
        population_size=2,
        selection_mode="rank_survivor",
        max_generations=2,
        quality_only_objective=QualityOnlyObjectiveConfig(),
    )
    assert configured.quality_only_objective is not None

    with pytest.raises(ValidationError):
        GAConfig(
            seed=1,
            population_size=2,
            selection_mode="scalar",
            max_generations=2,
            quality_only_objective=QualityOnlyObjectiveConfig(),
        )
    with pytest.raises(ValidationError):
        GAConfig(
            seed=1,
            population_size=6,
            selection_mode="rank_survivor",
            max_generations=3,
            quality_only_objective=QualityOnlyObjectiveConfig(),
            quality_efficiency_objective=QualityEfficiencyObjectiveConfig(
                capability_exact_success_threshold=0.5,
                capability_minimum_semantic_score=0.0,
                capability_lower_tail_semantic_score=0.0,
                capability_mean_semantic_score=0.0,
                capability_confirmation_generations=1,
            ),
        )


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
    ordered = sorted(
        nodes,
        key=lambda node_id: (-len(adjacency[node_id]), node_id),
    )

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

    assert assign(0)
    return json.dumps({"colors": assignment})


def test_runner_and_study_manifest_report_only_node_quality_selection(
    tmp_path: Path,
) -> None:
    summary = run_evolution_smoke(
        family="graph_coloring",
        selection_mode="rank_survivor",
        seed=7070,
        completion_fn=_valid_graph_coloring_completion,
        output_dir=str(tmp_path),
        ga_config={
            "population_size": 2,
            "max_generations": 2,
            "min_nodes": 2,
            "max_nodes": 2,
            "fixed_node_count": True,
            "quality_only_objective": {
                "version": "well_colored_nodes_only_v1",
                "metric": (
                    "global_conflict_free_node_fraction_best_attempt_v1"
                ),
            },
        },
        execution_config={"max_rounds": 1, "max_tokens": 1536},
        benchmark_config={
            "evolution_count": 1,
            "held_out_count": 1,
            "graph_generator": {
                "version": "quality_only_test_v1",
                "min_nodes": 5,
                "max_nodes": 5,
                "color_count": 3,
                "cross_color_edge_probability": 0.4,
                "ensure_chromatic_clique": True,
                "problem_token_budget": 1536,
                "problem_max_steps": 1,
            },
        },
        baseline_config={"token_budget": 1536, "seed": 7070},
    )

    generations = summary["generation_records"]
    assert all(
        generation["ranking_mode"] == "well_colored_nodes_only_v1"
        for generation in generations
    )
    assert all(
        generation["selector_inputs"] == ["well_colored_node_fraction"]
        for generation in generations
    )
    assert all(
        generation["selector_scores"]
        == {
            item["genome_id"]: item["well_colored_node_fraction"]
            for item in generation["evaluation_summaries"]
        }
        for generation in generations
    )
    assert summary["evolution_objective"]["selector_inputs"] == [
        "well_colored_node_fraction"
    ]
    assert summary["champion_provenance"]["selection_reason"] == (
        "best_historical_well_colored_node_fraction_archive"
    )
    assert (
        summary["phase_metrics"]["evolved_held_out"][
            "graph_coloring_quality"
        ]["well_colored_node_fraction"]
        == 1.0
    )

    study_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "studies"
        / (
            "graph_coloring_topology_study_ollama_zopi_8gpu_15parallel_"
            "ctx16k_2replicas_parallel_60perreplica_retry3_g50_"
            "well_colored_nodes_only_v1.toml"
        )
    )
    plan = build_study_plan(load_graph_coloring_study(study_path))
    assert plan["selection_policy"]["version"] == "well_colored_nodes_only_v1"
    assert plan["selection_policy"]["ranking_order"] == [
        "global well_colored_node_fraction descending",
        "genome_id ascending as deterministic identity tie-break",
    ]
    assert "actual_token_cost" in plan["selection_policy"][
        "excluded_from_ranking"
    ]
    assert plan["replicate_seeds"] == [610001, 620001]
