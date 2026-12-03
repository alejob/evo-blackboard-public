from __future__ import annotations

import random
from dataclasses import dataclass
from math import floor
from typing import Any, Literal

from evo_blackboard.evolution.operators import mutate_topology, recombine_topologies
from evo_blackboard.genomes.contracts import (
    GAConfig,
    GAStoppingDecision,
    Genome,
    QualityEfficiencyObjectiveConfig,
    QualityOnlyObjectiveConfig,
)
from evo_blackboard.genomes.topology import make_topology_child, validate_genome


@dataclass(frozen=True)
class EvaluationSummary:
    genome_id: str
    semantic_score: float
    verification_success_rate: float
    parse_failure_rate: float
    false_positive_rate: float
    token_cost: int
    coordination_overhead: float
    trace_paths: list[str]
    exact_success_rate: float = 0.0
    minimum_semantic_score: float = 0.0
    lower_tail_semantic_score: float = 0.0
    evaluated_problem_count: int = 0
    exact_problem_ids: tuple[str, ...] = ()
    mean_conflict_count: float | None = None
    worst_conflict_count: int | None = None
    mean_conflicted_vertex_count: float | None = None
    worst_conflicted_vertex_count: int | None = None
    well_colored_node_fraction: float = 0.0
    well_colored_node_count: int = 0
    node_observation_count: int = 0
    minimum_well_colored_node_fraction: float = 0.0


@dataclass(frozen=True)
class BlindConstructorInput:
    genome_ids: list[str]
    rank_order: list[str]
    survivor_labels: dict[str, bool]
    parent_eligible_labels: dict[str, bool]
    seed: int


@dataclass(frozen=True)
class CapabilityGateState:
    phase: Literal["capability", "efficiency"] = "capability"
    candidate_genome_id: str | None = None
    consecutive_confirmations: int = 0
    capability_reference: EvaluationSummary | None = None
    transition_generation: int | None = None
    reference_generation: int | None = None


def scalar_fitness(summary: EvaluationSummary) -> float:
    return (
        summary.semantic_score
        + summary.verification_success_rate
        - summary.parse_failure_rate
        - summary.false_positive_rate
        - 0.0001 * summary.token_cost
        - 0.01 * summary.coordination_overhead
    )


def rank_well_colored_nodes_only(
    summaries: list[EvaluationSummary],
    *,
    objective: QualityOnlyObjectiveConfig,
) -> list[EvaluationSummary]:
    """Rank only by conflict-free node fraction plus an identity tie-break."""

    if objective.metric != "global_conflict_free_node_fraction_best_attempt_v1":
        raise ValueError(f"unknown quality-only metric: {objective.metric!r}")
    return sorted(
        summaries,
        key=lambda item: (-item.well_colored_node_fraction, item.genome_id),
    )


def select_historical_well_colored_nodes_champion(
    incumbent: EvaluationSummary | None,
    candidates: list[EvaluationSummary],
    *,
    objective: QualityOnlyObjectiveConfig,
) -> EvaluationSummary:
    """Preserve the highest observed node-quality genome across generations."""

    if not candidates and incumbent is None:
        raise ValueError("quality-only champion selection requires a summary")
    if not candidates:
        assert incumbent is not None
        return incumbent
    generation_best = rank_well_colored_nodes_only(
        candidates,
        objective=objective,
    )[0]
    if (
        incumbent is None
        or generation_best.well_colored_node_fraction
        > incumbent.well_colored_node_fraction
    ):
        return generation_best
    return incumbent


def _quality_tier(value: float, resolution: float) -> int:
    """Map noisy bounded quality values to deterministic indifference tiers."""

    return floor((max(0.0, min(1.0, value)) + 1e-12) / resolution)


def quality_evidence_sort_key(
    summary: EvaluationSummary,
    *,
    objective: QualityEfficiencyObjectiveConfig,
) -> tuple[Any, ...]:
    """Return only capability evidence; cost never participates in this key."""

    resolution = objective.semantic_quality_resolution
    return (
        summary.false_positive_rate,
        -summary.exact_success_rate,
        -_quality_tier(summary.minimum_semantic_score, resolution),
        -_quality_tier(summary.lower_tail_semantic_score, resolution),
        -_quality_tier(summary.semantic_score, resolution),
        summary.parse_failure_rate,
        -summary.verification_success_rate,
    )


def quality_first_sort_key(
    summary: EvaluationSummary,
    *,
    objective: QualityEfficiencyObjectiveConfig,
) -> tuple[Any, ...]:
    """Return capability evidence plus a deterministic non-cost tie-break."""

    return (*quality_evidence_sort_key(summary, objective=objective), summary.genome_id)


def passes_capability_gate(
    summary: EvaluationSummary,
    *,
    objective: QualityEfficiencyObjectiveConfig,
) -> bool:
    """Return whether one evaluation clears the pre-registered capability gate."""

    return (
        summary.exact_success_rate >= objective.capability_exact_success_threshold
        and summary.minimum_semantic_score
        >= objective.capability_minimum_semantic_score
        and summary.lower_tail_semantic_score
        >= objective.capability_lower_tail_semantic_score
        and summary.semantic_score >= objective.capability_mean_semantic_score
        and summary.parse_failure_rate <= objective.max_parse_failure_rate
        and summary.false_positive_rate <= objective.max_false_positive_rate
    )


def advance_capability_gate(
    state: CapabilityGateState,
    candidate: EvaluationSummary,
    *,
    objective: QualityEfficiencyObjectiveConfig,
    generation: int,
) -> CapabilityGateState:
    """Advance a sticky same-genome confirmation gate using evolution data only."""

    if state.phase == "efficiency":
        reference = state.capability_reference
        if reference is None:
            raise ValueError("efficiency gate state is missing its capability reference")
        strictly_better = quality_evidence_sort_key(
            candidate,
            objective=objective,
        ) < quality_evidence_sort_key(reference, objective=objective)
        if not strictly_better or not passes_capability_gate(
            candidate,
            objective=objective,
        ):
            return CapabilityGateState(
                phase="efficiency",
                capability_reference=reference,
                transition_generation=state.transition_generation,
                reference_generation=state.reference_generation,
            )
        confirmations = (
            state.consecutive_confirmations + 1
            if state.candidate_genome_id == candidate.genome_id
            else 1
        )
        if confirmations >= objective.capability_confirmation_generations:
            return CapabilityGateState(
                phase="efficiency",
                candidate_genome_id=candidate.genome_id,
                consecutive_confirmations=confirmations,
                capability_reference=candidate,
                transition_generation=state.transition_generation,
                reference_generation=generation,
            )
        return CapabilityGateState(
            phase="efficiency",
            candidate_genome_id=candidate.genome_id,
            consecutive_confirmations=confirmations,
            capability_reference=reference,
            transition_generation=state.transition_generation,
            reference_generation=state.reference_generation,
        )
    if not passes_capability_gate(candidate, objective=objective):
        return CapabilityGateState()
    confirmations = (
        state.consecutive_confirmations + 1
        if state.candidate_genome_id == candidate.genome_id
        else 1
    )
    if confirmations >= objective.capability_confirmation_generations:
        return CapabilityGateState(
            phase="efficiency",
            candidate_genome_id=candidate.genome_id,
            consecutive_confirmations=confirmations,
            capability_reference=candidate,
            transition_generation=generation,
            reference_generation=generation,
        )
    return CapabilityGateState(
        phase="capability",
        candidate_genome_id=candidate.genome_id,
        consecutive_confirmations=confirmations,
    )


def retains_capability(
    summary: EvaluationSummary,
    reference: EvaluationSummary,
    *,
    objective: QualityEfficiencyObjectiveConfig,
) -> bool:
    """Enforce quality as a hard constraint during efficiency optimization."""

    semantic_tolerance = objective.semantic_quality_retention_tolerance
    return (
        summary.exact_success_rate >= reference.exact_success_rate
        and set(reference.exact_problem_ids).issubset(summary.exact_problem_ids)
        and summary.minimum_semantic_score + semantic_tolerance
        >= reference.minimum_semantic_score
        and summary.lower_tail_semantic_score + semantic_tolerance
        >= reference.lower_tail_semantic_score
        and summary.semantic_score + semantic_tolerance >= reference.semantic_score
        and summary.parse_failure_rate <= objective.max_parse_failure_rate
        and summary.false_positive_rate <= objective.max_false_positive_rate
    )


def rank_quality_then_efficiency(
    summaries: list[EvaluationSummary],
    *,
    objective: QualityEfficiencyObjectiveConfig,
    phase: Literal["capability", "efficiency"],
    capability_reference: EvaluationSummary | None = None,
) -> list[EvaluationSummary]:
    """Rank by quality first, then minimize cost only inside the quality gate."""

    if phase == "capability":
        if capability_reference is not None:
            raise ValueError("capability phase must not receive an efficiency reference")
        return sorted(
            summaries,
            key=lambda item: quality_first_sort_key(item, objective=objective),
        )
    if phase != "efficiency":
        raise ValueError(f"unknown quality-efficiency phase: {phase!r}")
    if capability_reference is None:
        raise ValueError("efficiency phase requires a capability reference")

    def efficiency_key(item: EvaluationSummary) -> tuple[Any, ...]:
        quality_key = quality_first_sort_key(item, objective=objective)
        if retains_capability(item, capability_reference, objective=objective):
            return (
                0,
                item.token_cost,
                item.coordination_overhead,
                *quality_key,
            )
        return (1, *quality_key)

    return sorted(summaries, key=efficiency_key)


def select_historical_quality_champion(
    incumbent: EvaluationSummary | None,
    candidates: list[EvaluationSummary],
    *,
    objective: QualityEfficiencyObjectiveConfig,
) -> EvaluationSummary:
    """Keep the best quality-tier observation seen across all generations."""

    if not candidates and incumbent is None:
        raise ValueError("historical champion selection requires at least one summary")
    if not candidates:
        assert incumbent is not None
        return incumbent
    generation_best = rank_quality_then_efficiency(
        candidates,
        objective=objective,
        phase="capability",
    )[0]
    if incumbent is None:
        return generation_best
    if quality_evidence_sort_key(
        generation_best,
        objective=objective,
    ) < quality_evidence_sort_key(incumbent, objective=objective):
        return generation_best
    # A deterministic genome-ID tie-break is useful inside one generation, but
    # it is not new capability evidence and must never replace the archive.
    return incumbent


def select_efficiency_champion(
    incumbent: EvaluationSummary,
    candidates: list[EvaluationSummary],
    *,
    objective: QualityEfficiencyObjectiveConfig,
    capability_reference: EvaluationSummary,
) -> EvaluationSummary:
    """Update deployment champion only with cheaper quality-retaining evidence."""

    return rank_quality_then_efficiency(
        [incumbent, *candidates],
        objective=objective,
        phase="efficiency",
        capability_reference=capability_reference,
    )[0]


def rank_evaluation_summaries(
    summaries: list[EvaluationSummary],
    *,
    ranking_mode: Literal["scalar", "exact_lexicographic"] = "scalar",
) -> list[EvaluationSummary]:
    """Return a deterministic selector ordering without exposing scores downstream."""

    if ranking_mode == "scalar":
        return sorted(
            summaries,
            key=lambda item: (-scalar_fitness(item), item.genome_id),
        )
    if ranking_mode == "exact_lexicographic":
        return sorted(
            summaries,
            key=lambda item: (
                -item.exact_success_rate,
                -item.semantic_score,
                item.token_cost,
                item.coordination_overhead,
                item.genome_id,
            ),
        )
    raise ValueError(f"unknown evaluation ranking mode: {ranking_mode!r}")


def relative_improvement(previous: float, current: float) -> float:
    if current <= previous:
        return 0.0
    denominator = max(abs(previous), 1e-12)
    return (current - previous) / denominator


def stopping_decision(
    generation_records: list[dict[str, Any]],
    *,
    config: GAConfig,
    selection_mode: Literal["scalar", "rank_survivor"],
) -> GAStoppingDecision:
    executed = len(generation_records)
    latest_generation = max(0, executed - 1)
    latest_diversity = (
        float(generation_records[-1]["population_diversity"])
        if generation_records and generation_records[-1].get("population_diversity") is not None
        else None
    )
    recorded_fitness = [
        float(value)
        for record in generation_records
        for value in [record.get("best_evolution_fitness")]
        if value is not None
    ]
    best_fitness = max(recorded_fitness) if recorded_fitness else None
    latest_rank = list(generation_records[-1].get("rank_signal", [])) if generation_records else []
    base = {
        "generation_stopped": latest_generation,
        "executed_generations": executed,
        "best_evolution_fitness": best_fitness,
        "best_rank_signal": latest_rank,
        "patience_generations": config.convergence_patience_generations,
        "min_relative_fitness_improvement": config.min_relative_fitness_improvement,
        "genomic_diversity": latest_diversity,
        "early_stopping_enabled": config.early_stopping_enabled,
        "held_out_not_consulted": True,
    }
    if config.max_generations == 0:
        return GAStoppingDecision(stopping_reason="max_generations_zero", **base)
    if config.early_stopping_enabled and executed:
        if selection_mode == "scalar" and _scalar_stagnated(generation_records, config):
            return GAStoppingDecision(stopping_reason="scalar_fitness_convergence", **base)
        if selection_mode == "rank_survivor" and _rank_stagnated(generation_records, config):
            return GAStoppingDecision(stopping_reason="rank_signal_convergence", **base)
    if executed >= int(config.max_generations or 0):
        return GAStoppingDecision(stopping_reason="max_generations", **base)
    return GAStoppingDecision(stopping_reason="not_stopped", **base)


def _scalar_stagnated(generation_records: list[dict[str, Any]], config: GAConfig) -> bool:
    if len(generation_records) <= config.convergence_patience_generations:
        return False
    best = float("-inf")
    last_improvement_index = 0
    for index, record in enumerate(generation_records):
        current = float(record.get("best_evolution_fitness", 0.0))
        if best == float("-inf"):
            best = current
            last_improvement_index = index
            continue
        if relative_improvement(best, current) >= config.min_relative_fitness_improvement and current > best:
            best = current
            last_improvement_index = index
    return (len(generation_records) - 1 - last_improvement_index) >= config.convergence_patience_generations


def _rank_stagnated(generation_records: list[dict[str, Any]], config: GAConfig) -> bool:
    window_size = config.convergence_patience_generations + 1
    if len(generation_records) < window_size:
        return False
    window = generation_records[-window_size:]
    signals = [tuple(record.get("rank_signal", [])) for record in window]
    survivors = [
        tuple(sorted(record.get("survivor_labels", {}).items()))
        for record in window
    ]
    return len(set(signals)) == 1 or len(set(survivors)) == 1


def build_blind_input(
    summaries: list[EvaluationSummary],
    *,
    seed: int,
    ranking_mode: Literal["scalar", "exact_lexicographic"] = "scalar",
) -> BlindConstructorInput:
    ranked = rank_evaluation_summaries(summaries, ranking_mode=ranking_mode)
    return build_blind_input_from_ranked(ranked, seed=seed)


def build_blind_input_from_ranked(
    ranked: list[EvaluationSummary],
    *,
    seed: int,
    protected_genome_ids: set[str] | None = None,
) -> BlindConstructorInput:
    """Build the blind DTO from a selector-owned ordering without score leakage."""

    if len({item.genome_id for item in ranked}) != len(ranked):
        raise ValueError("ranked evaluation summaries contain duplicate genome IDs")
    survivor_count = max(1, len(ranked) // 2)
    protected = set(protected_genome_ids or set())
    ranked_ids = [item.genome_id for item in ranked]
    if not protected.issubset(ranked_ids):
        raise ValueError("protected genomes must belong to the evaluated population")
    if len(protected) > survivor_count:
        raise ValueError("protected genomes exceed the survivor capacity")
    survivor_ids = set(protected)
    for genome_id in ranked_ids:
        if len(survivor_ids) >= survivor_count:
            break
        survivor_ids.add(genome_id)
    survivors = {genome_id: genome_id in survivor_ids for genome_id in ranked_ids}
    return BlindConstructorInput(
        genome_ids=sorted(ranked_ids),
        rank_order=ranked_ids,
        survivor_labels=survivors,
        parent_eligible_labels=survivors.copy(),
        seed=seed,
    )


def _assign_constructor_child_id(
    genome: Genome,
    *,
    constructor_seed: int,
    child_slot: int,
    attempt: int,
    occupied_ids: set[str],
) -> Genome:
    """Assign a deterministic constructor-scoped identity to a generated child."""

    operator_generated_genome_id = genome.genome_id
    base_id = (
        f"constructor_{constructor_seed}_slot_{child_slot:03d}"
        f"_attempt_{attempt:03d}"
    )
    child_id = base_id
    collision_index = 0
    while child_id in occupied_ids:
        collision_index += 1
        child_id = f"{base_id}_collision_{collision_index:03d}"

    mutation_metadata = dict(genome.mutation_metadata)
    mutation_metadata.update(
        {
            "operator_generated_genome_id": operator_generated_genome_id,
            "constructor_identity": {
                "constructor_seed": constructor_seed,
                "child_slot": child_slot,
                "attempt": attempt,
                "collision_index": collision_index,
            },
        }
    )
    child = genome.model_copy(
        update={
            "genome_id": child_id,
            "mutation_metadata": mutation_metadata,
        },
        deep=True,
    )
    occupied_ids.add(child_id)
    return child


def construct_next_generation(
    population: list[Genome],
    *,
    constructor_input: BlindConstructorInput,
) -> tuple[list[Genome], dict[str, Any]]:
    """Construct children from rank/label data without accepting evaluation summaries."""

    seed = constructor_input.seed
    rng = random.Random(seed)
    by_id = {genome.genome_id: genome for genome in population}
    population_ids = set(by_id)
    if len(by_id) != len(population):
        raise ValueError("population genome IDs must be unique")
    if set(constructor_input.genome_ids) != population_ids:
        raise ValueError("blind constructor genome IDs must exactly match the population")
    if len(constructor_input.rank_order) != len(set(constructor_input.rank_order)):
        raise ValueError("blind constructor rank_order contains duplicate genome IDs")
    if set(constructor_input.rank_order) != population_ids:
        raise ValueError("blind constructor rank_order must contain every population genome")
    eligible_ids = [
        genome_id
        for genome_id in constructor_input.rank_order
        if constructor_input.parent_eligible_labels.get(genome_id, False)
    ]
    if not eligible_ids:
        raise ValueError("blind constructor input must mark at least one eligible parent")
    parents = [by_id[genome_id] for genome_id in eligible_ids]
    constructor_record: dict[str, Any] = {
        "blind_input": {
            "genome_ids": list(constructor_input.genome_ids),
            "rank_order": list(constructor_input.rank_order),
            "survivor_labels": dict(constructor_input.survivor_labels),
            "parent_eligible_labels": dict(constructor_input.parent_eligible_labels),
            "seed": constructor_input.seed,
        },
        "operator_attempts": [],
    }
    children = parents[:]
    occupied_ids = {child.genome_id for child in children}
    operators = (
        ["add_edge", "remove_edge", "rewire_edge"]
        if all(parent.fixed_node_count for parent in parents)
        else ["add_node", "remove_node", "add_edge", "remove_edge", "rewire_edge"]
    )
    attempts = 0
    while len(children) < len(population) and attempts < len(population) * 10:
        attempts += 1
        if len(parents) >= 2 and rng.random() < 0.35:
            a, b = rng.sample(parents, 2)
            result = recombine_topologies(a, b, seed=seed + attempts)
        else:
            parent = rng.choice(parents)
            result = mutate_topology(parent, operator=rng.choice(operators), seed=seed + attempts)
        child: Genome | None = None
        operator_generated_genome_id: str | None = None
        if result.genome is not None:
            operator_generated_genome_id = result.genome.genome_id
            child = _assign_constructor_child_id(
                result.genome,
                constructor_seed=seed,
                child_slot=len(children),
                attempt=attempts,
                occupied_ids=occupied_ids,
            )
        constructor_record["operator_attempts"].append(
            {
                **result.metadata,
                "attempt": attempts,
                "rejected": result.rejected,
                "rejection_reasons": list(result.reasons),
                "operator_generated_genome_id": operator_generated_genome_id,
                "child_genome_id": child.genome_id if child is not None else None,
            }
        )
        if child is not None:
            children.append(child)
    while len(children) < len(population):
        parent = parents[len(children) % len(parents)]
        child_slot = len(children)
        fallback_attempt = attempts + child_slot + 1
        fallback_seed = seed + fallback_attempt
        fallback_metadata = {
            "operator": "clone_fallback",
            "seed": fallback_seed,
            "parent_genome_ids": [parent.genome_id],
            "changed_nodes": [],
            "changed_edges": [],
            "repair_actions": ["cloned eligible parent after operator attempt limit"],
            "rejection_reasons": [],
        }
        fallback = make_topology_child(
            parent,
            genome_id=f"repair_clone_{parent.genome_id}_{fallback_seed}",
            node_ids=list(parent.node_ids),
            edges=parent.visibility_graph.edges(),
            seed=fallback_seed,
            generation=parent.generation + 1,
            parent_genome_ids=[parent.genome_id],
            mutation_metadata=fallback_metadata,
        )
        viability = validate_genome(fallback)
        if not viability.is_viable:
            raise RuntimeError(f"fallback clone is not viable: {viability.reasons}")
        operator_generated_genome_id = fallback.genome_id
        fallback = _assign_constructor_child_id(
            fallback,
            constructor_seed=seed,
            child_slot=child_slot,
            attempt=fallback_attempt,
            occupied_ids=occupied_ids,
        )
        children.append(fallback)
        constructor_record["operator_attempts"].append(
            {
                **fallback_metadata,
                "attempt": fallback_attempt,
                "rejected": False,
                "operator_generated_genome_id": operator_generated_genome_id,
                "child_genome_id": fallback.genome_id,
            }
        )
    selected_children = children[: len(population)]
    selected_ids = [child.genome_id for child in selected_children]
    if len(selected_ids) != len(set(selected_ids)):
        raise RuntimeError("blind constructor produced duplicate genome IDs")
    constructor_record["parent_choices"] = [parent.genome_id for parent in parents]
    constructor_record["children"] = [
        child.model_dump(mode="json") for child in selected_children
    ]
    return selected_children, constructor_record


def next_generation(
    population: list[Genome],
    summaries: list[EvaluationSummary],
    *,
    selection_mode: Literal["scalar", "rank_survivor"],
    seed: int,
) -> tuple[list[Genome], dict[str, Any]]:
    """Compatibility selector/dispatcher; construction itself receives only a blind DTO."""

    ranking_mode: Literal["scalar", "exact_lexicographic"] = (
        "exact_lexicographic" if selection_mode == "rank_survivor" else "scalar"
    )
    constructor_input = build_blind_input(
        summaries,
        seed=seed,
        ranking_mode=ranking_mode,
    )
    children, constructor_record = construct_next_generation(
        population,
        constructor_input=constructor_input,
    )
    constructor_record["mode"] = selection_mode
    constructor_record["ranking_mode"] = ranking_mode
    if selection_mode == "scalar":
        constructor_record["selector_scores"] = {
            summary.genome_id: scalar_fitness(summary)
            for summary in summaries
        }
    return children, constructor_record
