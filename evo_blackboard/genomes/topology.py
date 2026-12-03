from __future__ import annotations

import random
from dataclasses import dataclass
from copy import deepcopy
from typing import Literal

from evo_blackboard.genomes.contracts import Genome, NodeSpec, Schedule, VisibilityGraph

CANDIDATE_ARTIFACTS = ["gpqa_answer", "color_assignment"]
TYPE2_ARTIFACTS = ["type2_source", "type2_provisional_answer", "type2_resolution_package"]


@dataclass(frozen=True)
class ViabilityResult:
    is_viable: bool
    reasons: list[str]


def node_id(index: int) -> str:
    return f"worker_{index + 1:03d}"


def make_genome(
    *,
    genome_id: str,
    node_ids: list[str],
    edges: list[tuple[str, str]],
    seed: int,
    node_count_bounds: tuple[int, int] = (1, 6),
    fixed_node_count: bool = False,
    system_prompt_version: str = "worker_prompt_v2",
    generation: int = 0,
    parent_genome_ids: list[str] | None = None,
    mutation_metadata: dict | None = None,
) -> Genome:
    adjacency: dict[str, dict[str, float]] = {nid: {} for nid in node_ids}
    for source, target in sorted(edges):
        adjacency.setdefault(source, {})[target] = 1.0
    nodes = {
        nid: NodeSpec(node_id=nid, role_disposition=None, system_prompt_version=system_prompt_version)
        for nid in node_ids
    }
    permissions = {nid: CANDIDATE_ARTIFACTS[:] for nid in node_ids}
    return Genome(
        genome_id=genome_id,
        nodes=nodes,
        visibility_graph=VisibilityGraph(adjacency=adjacency),
        schedule=Schedule(execution_order=[node_ids], activation_triggers={}),
        read_permissions=permissions,
        write_permissions=permissions,
        evidence_transition_policy={"mvp": "verified_facts_and_explicitly_labeled_proposals"},
        aggregation_rules={"mvp": "first_verified_deterministic"},
        node_ids=node_ids,
        node_count_bounds=node_count_bounds,
        fixed_node_count=fixed_node_count,
        generation=generation,
        parent_genome_ids=parent_genome_ids or [],
        mutation_metadata=mutation_metadata or {},
        seed=seed,
    )


def make_topology_child(
    template: Genome,
    *,
    genome_id: str,
    node_ids: list[str],
    edges: list[tuple[str, str]],
    seed: int,
    generation: int,
    parent_genome_ids: list[str],
    mutation_metadata: dict,
    additional_node_templates: dict[str, NodeSpec] | None = None,
    additional_read_permissions: dict[str, list[str]] | None = None,
    additional_write_permissions: dict[str, list[str]] | None = None,
) -> Genome:
    """Create a topology-only child while preserving the frozen institutional profile."""

    source_nodes = {**template.nodes, **(additional_node_templates or {})}
    if not source_nodes:
        raise ValueError("a topology child requires at least one node template")
    fallback_node = source_nodes[sorted(source_nodes)[0]]
    nodes = {
        child_node_id: (
            source_nodes[child_node_id].model_copy(update={"node_id": child_node_id}, deep=True)
            if child_node_id in source_nodes
            else fallback_node.model_copy(update={"node_id": child_node_id}, deep=True)
        )
        for child_node_id in node_ids
    }

    read_sources = {**template.read_permissions, **(additional_read_permissions or {})}
    write_sources = {**template.write_permissions, **(additional_write_permissions or {})}
    fallback_read = deepcopy(read_sources.get(sorted(read_sources)[0], [])) if read_sources else []
    fallback_write = deepcopy(write_sources.get(sorted(write_sources)[0], [])) if write_sources else []
    read_permissions = {
        child_node_id: deepcopy(read_sources.get(child_node_id, fallback_read))
        for child_node_id in node_ids
    }
    write_permissions = {
        child_node_id: deepcopy(write_sources.get(child_node_id, fallback_write))
        for child_node_id in node_ids
    }

    node_set = set(node_ids)
    execution_order = [
        [scheduled_node for scheduled_node in group if scheduled_node in node_set]
        for group in template.schedule.execution_order
    ]
    execution_order = [group for group in execution_order if group]
    scheduled = {scheduled_node for group in execution_order for scheduled_node in group}
    missing_from_schedule = [child_node_id for child_node_id in node_ids if child_node_id not in scheduled]
    if missing_from_schedule:
        if execution_order:
            execution_order[0].extend(missing_from_schedule)
        else:
            execution_order = [missing_from_schedule]
    activation_triggers = {
        child_node_id: trigger
        for child_node_id, trigger in template.schedule.activation_triggers.items()
        if child_node_id in node_set
    }

    adjacency: dict[str, dict[str, float]] = {child_node_id: {} for child_node_id in node_ids}
    for source, target in sorted(set(edges)):
        adjacency.setdefault(source, {})[target] = 1.0

    payload = template.model_dump(mode="python")
    payload.update(
        {
            "genome_id": genome_id,
            "nodes": nodes,
            "visibility_graph": VisibilityGraph(adjacency=adjacency),
            "schedule": Schedule(
                execution_order=execution_order,
                activation_triggers=activation_triggers,
            ),
            "read_permissions": read_permissions,
            "write_permissions": write_permissions,
            "evidence_transition_policy": deepcopy(template.evidence_transition_policy),
            "aggregation_rules": deepcopy(template.aggregation_rules),
            "node_ids": list(node_ids),
            "generation": generation,
            "parent_genome_ids": list(parent_genome_ids),
            "mutation_metadata": deepcopy(mutation_metadata),
            "seed": seed,
        }
    )
    return Genome.model_validate(payload)


def validate_genome(genome: Genome, *, allow_self_edges: bool = False) -> ViabilityResult:
    reasons: list[str] = []
    min_nodes, max_nodes = genome.node_count_bounds
    if min_nodes < 1 or min_nodes > max_nodes:
        reasons.append("invalid node count bounds")
    if not (min_nodes <= len(genome.node_ids) <= max_nodes):
        reasons.append("node count outside bounds")
    if not genome.node_ids:
        reasons.append("no worker nodes")
    if len(set(genome.node_ids)) != len(genome.node_ids):
        reasons.append("duplicate node IDs")
    node_set = set(genome.node_ids)
    if set(genome.nodes) != node_set:
        reasons.append("nodes mapping must exactly match node_ids")
    for mapped_id, spec in genome.nodes.items():
        if spec.node_id != mapped_id:
            reasons.append(f"node spec ID mismatch for {mapped_id}")
    for source, targets in genome.visibility_graph.adjacency.items():
        if source not in node_set:
            reasons.append(f"invalid edge source {source}")
        for target, weight in targets.items():
            if target not in node_set:
                reasons.append(f"invalid edge target {target}")
            if source == target and not allow_self_edges:
                reasons.append(f"self edge {source}->{target} forbidden")
            if weight != 1.0:
                reasons.append(f"edge {source}->{target} has non-MVP weight")
    candidate_artifacts = set(CANDIDATE_ARTIFACTS + TYPE2_ARTIFACTS)
    if not any(candidate_artifacts.intersection(genome.write_permissions.get(nid, [])) for nid in genome.node_ids):
        reasons.append("no worker can write candidate artifacts")
    if not genome.schedule.execution_order:
        reasons.append("empty schedule")
    else:
        scheduled_nodes = [scheduled for group in genome.schedule.execution_order for scheduled in group]
        invalid_scheduled = sorted(set(scheduled_nodes) - node_set)
        if invalid_scheduled:
            reasons.append(f"schedule contains invalid nodes {invalid_scheduled}")
        missing_scheduled = sorted(node_set - set(scheduled_nodes))
        if missing_scheduled:
            reasons.append(f"schedule omits nodes {missing_scheduled}")
        if len(scheduled_nodes) != len(set(scheduled_nodes)):
            reasons.append("schedule executes a node more than once per protocol cycle")
    return ViabilityResult(is_viable=not reasons, reasons=reasons)


def random_genome(
    *,
    genome_id: str,
    seed: int,
    node_count_bounds: tuple[int, int] = (1, 6),
    fixed_node_count: bool = False,
    edge_probability: float = 0.35,
    system_prompt_version: str = "worker_prompt_v2",
) -> Genome:
    min_nodes, max_nodes = node_count_bounds
    if min_nodes < 1 or min_nodes > max_nodes:
        raise ValueError("node_count_bounds must satisfy 1 <= min_nodes <= max_nodes")
    if not 0.0 <= edge_probability <= 1.0:
        raise ValueError("edge_probability must be between 0.0 and 1.0")
    rng = random.Random(seed)
    count = min_nodes if fixed_node_count else rng.randint(min_nodes, max_nodes)
    nodes = [node_id(i) for i in range(count)]
    edges = [
        (source, target)
        for source in nodes
        for target in nodes
        if source != target and rng.random() < edge_probability
    ]
    genome = make_genome(
        genome_id=genome_id,
        node_ids=nodes,
        edges=edges,
        seed=seed,
        node_count_bounds=node_count_bounds,
        fixed_node_count=fixed_node_count,
        system_prompt_version=system_prompt_version,
        mutation_metadata={"operator": "random_init", "seed": seed},
    )
    viability = validate_genome(genome)
    if not viability.is_viable:
        raise ValueError(f"random initialization produced an invalid genome: {viability.reasons}")
    return genome


def with_artifact_permissions(genome: Genome, artifacts: list[str], *, policy_name: str) -> Genome:
    read_permissions = {
        node_id: sorted(set(genome.read_permissions.get(node_id, []) + artifacts))
        for node_id in genome.node_ids
    }
    write_permissions = {
        node_id: sorted(set(genome.write_permissions.get(node_id, []) + artifacts))
        for node_id in genome.node_ids
    }
    return genome.model_copy(
        update={
            "read_permissions": read_permissions,
            "write_permissions": write_permissions,
            "evidence_transition_policy": {
                **genome.evidence_transition_policy,
                policy_name: "type2_provisional_reads_labeled_not_ground_truth",
            },
            "aggregation_rules": {
                **genome.aggregation_rules,
                policy_name: "deterministic_type2_resolution_package",
            },
        }
    )


def static_topology(
    kind: Literal["ring", "star", "chain", "fully_connected", "random_sparse"],
    *,
    node_count: int,
    seed: int,
    node_count_bounds: tuple[int, int] | None = None,
    system_prompt_version: str = "worker_prompt_v2",
) -> Genome:
    if node_count < 1:
        raise ValueError("node_count must be at least 1")
    nodes = [node_id(i) for i in range(node_count)]
    edges: list[tuple[str, str]] = []
    if kind == "ring":
        edges = [] if node_count == 1 else [(nodes[i], nodes[(i + 1) % node_count]) for i in range(node_count)]
    elif kind == "star":
        center = nodes[0]
        edges = [(center, target) for target in nodes[1:]] + [(source, center) for source in nodes[1:]]
    elif kind == "chain":
        edges = [(nodes[i], nodes[i + 1]) for i in range(node_count - 1)]
    elif kind == "fully_connected":
        edges = [(source, target) for source in nodes for target in nodes if source != target]
    elif kind == "random_sparse":
        rng = random.Random(seed)
        edges = [
            (source, target)
            for source in nodes
            for target in nodes
            if source != target and rng.random() < 0.3
        ]
    genome = make_genome(
        genome_id=f"{kind}_{node_count}_{seed}",
        node_ids=nodes,
        edges=edges,
        seed=seed,
        node_count_bounds=node_count_bounds or (node_count, node_count),
        fixed_node_count=True,
        system_prompt_version=system_prompt_version,
        mutation_metadata={"operator": f"static_{kind}", "seed": seed},
    )
    viability = validate_genome(genome)
    if not viability.is_viable:
        raise ValueError(f"static topology {kind!r} is invalid: {viability.reasons}")
    return genome
