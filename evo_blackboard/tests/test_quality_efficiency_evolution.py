from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evo_blackboard.evolution.selection import (
    CapabilityGateState,
    EvaluationSummary,
    advance_capability_gate,
    build_blind_input_from_ranked,
    rank_quality_then_efficiency,
    retains_capability,
    select_historical_quality_champion,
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
    CandidateSolution,
    GAConfig,
    ProblemSpecification,
    QualityEfficiencyObjectiveConfig,
    RunTrace,
    TraceEvent,
)
from evo_blackboard.genomes.topology import static_topology


def _objective(**updates: object) -> QualityEfficiencyObjectiveConfig:
    return QualityEfficiencyObjectiveConfig.model_validate(
        {
            "capability_exact_success_threshold": 0.5,
            "capability_minimum_semantic_score": 0.0,
            "capability_lower_tail_semantic_score": 0.0,
            "capability_mean_semantic_score": 0.0,
            "capability_confirmation_generations": 2,
            "semantic_quality_resolution": 0.01,
            "semantic_quality_retention_tolerance": 0.0,
            "max_parse_failure_rate": 0.25,
            **updates,
        }
    )


def _summary(
    genome_id: str,
    *,
    exact: float = 0.0,
    semantic: float = 0.0,
    minimum: float | None = None,
    lower_tail: float | None = None,
    tokens: int = 1_000,
    coordination: float = 1.0,
    parse_failure: float = 0.0,
    false_positive: float = 0.0,
    exact_problem_ids: tuple[str, ...] = (),
) -> EvaluationSummary:
    return EvaluationSummary(
        genome_id=genome_id,
        semantic_score=semantic,
        verification_success_rate=exact,
        parse_failure_rate=parse_failure,
        false_positive_rate=false_positive,
        token_cost=tokens,
        coordination_overhead=coordination,
        trace_paths=[f"{genome_id}.json"],
        exact_success_rate=exact,
        minimum_semantic_score=(semantic if minimum is None else minimum),
        lower_tail_semantic_score=(
            semantic if lower_tail is None else lower_tail
        ),
        evaluated_problem_count=4,
        exact_problem_ids=exact_problem_ids,
    )


def test_quality_discovery_ignores_token_savings_before_capability() -> None:
    objective = _objective()
    smarter = _summary(
        "smarter",
        semantic=0.74,
        minimum=0.60,
        lower_tail=0.68,
        tokens=1_500_000,
    )
    cheap = _summary(
        "cheap",
        semantic=0.70,
        minimum=0.55,
        lower_tail=0.62,
        tokens=1,
    )

    assert [
        item.genome_id
        for item in rank_quality_then_efficiency(
            [cheap, smarter],
            objective=objective,
            phase="capability",
        )
    ] == ["smarter", "cheap"]


def test_capability_gate_requires_same_genome_and_becomes_sticky() -> None:
    objective = _objective()
    state = CapabilityGateState()
    capable_a = _summary(
        "a",
        exact=0.5,
        semantic=0.8,
        exact_problem_ids=("p1", "p2"),
    )
    capable_b = _summary(
        "b",
        exact=0.5,
        semantic=0.8,
        exact_problem_ids=("p1", "p2"),
    )

    state = advance_capability_gate(
        state,
        capable_a,
        objective=objective,
        generation=0,
    )
    assert state.phase == "capability"
    assert state.consecutive_confirmations == 1

    state = advance_capability_gate(
        state,
        capable_b,
        objective=objective,
        generation=1,
    )
    assert state.phase == "capability"
    assert state.consecutive_confirmations == 1

    state = advance_capability_gate(
        state,
        capable_b,
        objective=objective,
        generation=2,
    )
    assert state.phase == "efficiency"
    assert state.capability_reference is capable_b
    assert state.transition_generation == 2

    degraded = _summary("b", exact=0.0, semantic=0.1, tokens=1)
    sticky = advance_capability_gate(
        state,
        degraded,
        objective=objective,
        generation=3,
    )
    assert sticky.phase == "efficiency"
    assert sticky.capability_reference is capable_b


def test_gate_rejects_parse_and_false_positive_violations() -> None:
    objective = _objective()
    parse_bad = _summary("parse", exact=1.0, semantic=1.0, parse_failure=0.5)
    false_positive = _summary(
        "false_positive",
        exact=1.0,
        semantic=1.0,
        false_positive=0.1,
    )

    for candidate in (parse_bad, false_positive):
        state = advance_capability_gate(
            CapabilityGateState(),
            candidate,
            objective=objective,
            generation=0,
        )
        assert state.phase == "capability"
        assert state.consecutive_confirmations == 0


def test_gate_rejects_exact_candidate_with_weak_semantic_tail() -> None:
    objective = _objective(
        capability_minimum_semantic_score=0.6,
        capability_lower_tail_semantic_score=0.7,
        capability_mean_semantic_score=0.75,
    )
    weak_tail = _summary(
        "weak_tail",
        exact=0.5,
        semantic=0.8,
        minimum=0.5,
        lower_tail=0.65,
        exact_problem_ids=("p1", "p2"),
    )

    state = advance_capability_gate(
        CapabilityGateState(),
        weak_tail,
        objective=objective,
        generation=0,
    )

    assert state.phase == "capability"
    assert state.consecutive_confirmations == 0


def test_efficiency_ranking_rejects_quality_loss_and_prefers_cheaper_feasible() -> None:
    objective = _objective()
    reference = _summary(
        "reference",
        exact=0.5,
        semantic=0.80,
        minimum=0.70,
        lower_tail=0.75,
        tokens=10_000,
        exact_problem_ids=("p1", "p2"),
    )
    cheap_but_worse = _summary(
        "cheap_but_worse",
        exact=0.5,
        semantic=0.79,
        minimum=0.69,
        lower_tail=0.74,
        tokens=1,
        exact_problem_ids=("p1", "p3"),
    )
    cheaper_feasible = _summary(
        "cheaper_feasible",
        exact=0.5,
        semantic=0.80,
        minimum=0.70,
        lower_tail=0.75,
        tokens=5_000,
        exact_problem_ids=("p1", "p2"),
    )

    assert not retains_capability(
        cheap_but_worse,
        reference,
        objective=objective,
    )
    assert retains_capability(
        cheaper_feasible,
        reference,
        objective=objective,
    )
    ranked = rank_quality_then_efficiency(
        [cheap_but_worse, reference, cheaper_feasible],
        objective=objective,
        phase="efficiency",
        capability_reference=reference,
    )
    assert [item.genome_id for item in ranked] == [
        "cheaper_feasible",
        "reference",
        "cheap_but_worse",
    ]


def test_historical_quality_archive_does_not_regress_for_lower_cost() -> None:
    objective = _objective()
    historical = _summary(
        "historical",
        semantic=0.75,
        minimum=0.65,
        lower_tail=0.70,
        tokens=50_000,
    )
    later_cheaper = _summary(
        "later_cheaper",
        semantic=0.74,
        minimum=0.64,
        lower_tail=0.69,
        tokens=1,
    )

    selected = select_historical_quality_champion(
        historical,
        [later_cheaper],
        objective=objective,
    )
    assert selected is historical


def test_historical_archive_keeps_incumbent_inside_indifference_tier() -> None:
    objective = _objective(semantic_quality_resolution=0.01)
    incumbent = _summary(
        "z_incumbent",
        semantic=0.809,
        minimum=0.709,
        lower_tail=0.759,
        tokens=50_000,
    )
    lexically_earlier_but_lower = _summary(
        "a_candidate",
        semantic=0.801,
        minimum=0.701,
        lower_tail=0.751,
        tokens=1,
    )

    selected = select_historical_quality_champion(
        incumbent,
        [lexically_earlier_but_lower],
        objective=objective,
    )

    assert selected is incumbent


def test_blind_input_protects_archives_without_exposing_scores() -> None:
    ranked = [_summary(f"g{index}", semantic=1.0 - index / 10) for index in range(4)]
    blind = build_blind_input_from_ranked(
        ranked,
        seed=9,
        protected_genome_ids={"g3"},
    )

    assert set(blind.__dict__) == {
        "genome_ids",
        "rank_order",
        "survivor_labels",
        "parent_eligible_labels",
        "seed",
    }
    assert blind.survivor_labels == {
        "g0": True,
        "g1": False,
        "g2": False,
        "g3": True,
    }


def test_quality_objective_config_validation_and_legacy_compatibility() -> None:
    legacy = GAConfig(seed=1)
    assert legacy.quality_efficiency_objective is None

    configured = GAConfig(
        seed=1,
        population_size=6,
        selection_mode="rank_survivor",
        max_generations=3,
        quality_efficiency_objective=_objective(),
    )
    assert configured.quality_efficiency_objective is not None

    with pytest.raises(ValidationError):
        GAConfig(
            seed=1,
            population_size=6,
            selection_mode="scalar",
            max_generations=3,
            quality_efficiency_objective=_objective(),
        )
    with pytest.raises(ValidationError):
        GAConfig(
            seed=1,
            population_size=6,
            selection_mode="rank_survivor",
            max_generations=2,
            quality_efficiency_objective=_objective(),
        )
    with pytest.raises(ValidationError):
        _objective(max_false_positive_rate=0.1)
    with pytest.raises(ValidationError):
        _objective(exact_success_retention_tolerance=0.5)
    with pytest.raises(ValidationError):
        GAConfig(
            seed=1,
            population_size=4,
            selection_mode="rank_survivor",
            max_generations=3,
            quality_efficiency_objective=_objective(),
        )


def _graph_trace(
    problem_id: str,
    *,
    score: float,
    conflicts: list[list[str]] | None,
    exact: bool,
) -> RunTrace:
    nodes = ["a", "b", "c", "d"]
    edges = [["a", "b"], ["b", "c"], ["c", "d"], ["d", "a"]]
    problem = ProblemSpecification(
        problem_id=problem_id,
        family="graph_coloring",
        description="fixed metric fixture",
        raw_input={"nodes": nodes, "edges": edges},
        token_budget=100,
        max_steps=1,
    )
    feedback = {"edge_count": len(edges)}
    if conflicts is not None:
        feedback["conflicts"] = conflicts
    return RunTrace(
        run_id=f"run_{problem_id}",
        seed=1,
        genome=static_topology("fully_connected", node_count=1, seed=1),
        problem=problem,
        token_usage={"total": 10},
        events=[
            TraceEvent(
                event_id=f"event_{problem_id}",
                step=0,
                event_type="verification_completed",
                payload={
                    "verification_result": {
                        "is_semantically_correct": exact,
                        "score": score,
                        "feedback_details": feedback,
                    }
                },
            )
        ],
        final_candidate=(
            CandidateSolution(
                solution_id=f"solution_{problem_id}",
                problem_id=problem_id,
                final_output={"colors": {}},
                provenance_records=[],
            )
            if exact
            else None
        ),
    )


def test_graph_quality_summary_records_worst_lower_tail_and_conflicts() -> None:
    traces = [
        _graph_trace("p1", score=1.0, conflicts=[], exact=True),
        _graph_trace(
            "p2",
            score=0.75,
            conflicts=[["a", "b"]],
            exact=False,
        ),
        _graph_trace("p3", score=0.0, conflicts=None, exact=False),
    ]

    summary = _standard_evaluation_summary(
        "genome",
        traces,
        ["p1.json", "p2.json", "p3.json"],
        lower_tail_fraction=1 / 3,
    )

    assert summary.semantic_score == pytest.approx(0.5833333333)
    assert summary.minimum_semantic_score == 0.0
    assert summary.lower_tail_semantic_score == 0.0
    assert summary.exact_success_rate == pytest.approx(1 / 3)
    assert summary.exact_problem_ids == ("p1",)
    assert summary.mean_conflict_count == pytest.approx(5 / 3)
    assert summary.worst_conflict_count == 4
    assert summary.mean_conflicted_vertex_count == pytest.approx(2.0)
    assert summary.worst_conflicted_vertex_count == 4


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

    assert assign(0)
    return json.dumps({"colors": assignment})


def test_runner_transitions_next_generation_and_reports_separate_diagnostics(
    tmp_path: Path,
) -> None:
    summary = run_evolution_smoke(
        family="graph_coloring",
        selection_mode="rank_survivor",
        seed=4040,
        completion_fn=_valid_graph_coloring_completion,
        output_dir=str(tmp_path),
        ga_config={
            "population_size": 6,
            "max_generations": 3,
            "min_nodes": 2,
            "max_nodes": 2,
            "fixed_node_count": True,
            "quality_efficiency_objective": {
                "capability_exact_success_threshold": 1.0,
                "capability_minimum_semantic_score": 1.0,
                "capability_lower_tail_semantic_score": 1.0,
                "capability_mean_semantic_score": 1.0,
                "capability_confirmation_generations": 1,
                "semantic_quality_resolution": 0.01,
                "semantic_quality_retention_tolerance": 0.0,
                "max_parse_failure_rate": 0.0,
            },
        },
        execution_config={"max_rounds": 1, "max_tokens": 1536},
        benchmark_config={
            "evolution_count": 1,
            "held_out_count": 1,
            "graph_generator": {
                "version": "quality_efficiency_test_v1",
                "min_nodes": 5,
                "max_nodes": 5,
                "color_count": 3,
                "cross_color_edge_probability": 0.4,
                "ensure_chromatic_clique": True,
                "problem_token_budget": 1536,
                "problem_max_steps": 1,
            },
        },
        baseline_config={"token_budget": 1536, "seed": 4040},
    )

    generations = summary["generation_records"]
    assert [item["ranking_phase"] for item in generations] == [
        "capability",
        "efficiency",
        "efficiency",
    ]
    assert generations[0]["phase_transitioned"] is True
    assert generations[0]["next_phase"] == "efficiency"
    assert all(item["best_evolution_fitness"] is None for item in generations)
    assert all(item["selector_scores"] == {} for item in generations)
    assert all("diagnostic_scalar_fitness" in item for item in generations)
    assert summary["evolution_objective"]["deployment_retains_capability"] is True
    assert summary["evolution_objective"]["efficiency_generations_executed"] == 2
    assert summary["champion_provenance"]["selection_reason"] == (
        "quality_constrained_efficiency_archive"
    )
    assert summary["held_out_phase"]["materialized_after_champion_freeze"] is True


def test_future_medusa_plan_declares_quality_policy_and_new_seeds() -> None:
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "studies"
        / "graph_coloring_topology_study_ollama_medusa_quality_then_efficiency_v1.toml"
    )
    bundle = load_graph_coloring_study(config_path)
    plan = build_study_plan(bundle)

    assert plan["selection_policy"]["version"] == "quality_then_efficiency_v1"
    assert plan["selection_policy"]["capability_phase_uses_cost"] is False
    assert "not independent" in plan["selection_policy"]["confirmation_evidence_scope"]
    assert plan["selection_policy"]["objective"][
        "capability_exact_success_threshold"
    ] == 0.5
    assert plan["replicate_seeds"] == [210001, 220001, 230001, 240001, 250001]
    assert "quality-then-efficiency-v1" in plan["provider_condition_id"]
