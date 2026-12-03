from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from evo_blackboard.genomes.contracts import Genome
from evo_blackboard.genomes.topology import make_topology_child, node_id, validate_genome


@dataclass(frozen=True)
class OperatorResult:
    genome: Genome | None
    rejected: bool
    reasons: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


def _edges(genome: Genome) -> list[tuple[str, str]]:
    return genome.visibility_graph.edges()


def _next_available_node_id(nodes: list[str]) -> str:
    used = set(nodes)
    index = 0
    while node_id(index) in used:
        index += 1
    return node_id(index)


def _frozen_profiles_compatible(parent_a: Genome, parent_b: Genome) -> list[str]:
    reasons: list[str] = []
    if parent_a.node_count_bounds != parent_b.node_count_bounds:
        reasons.append("parent node_count_bounds differ")
    if parent_a.fixed_node_count != parent_b.fixed_node_count:
        reasons.append("parent fixed_node_count modes differ")
    if parent_a.evidence_transition_policy != parent_b.evidence_transition_policy:
        reasons.append("parent evidence transition policies differ")
    if parent_a.aggregation_rules != parent_b.aggregation_rules:
        reasons.append("parent aggregation rules differ")
    if parent_a.schedule.activation_triggers != parent_b.schedule.activation_triggers:
        reasons.append("parent activation triggers differ")
    node_profiles_a = {
        (spec.system_prompt_version, tuple(spec.role_disposition or []))
        for spec in parent_a.nodes.values()
    }
    node_profiles_b = {
        (spec.system_prompt_version, tuple(spec.role_disposition or []))
        for spec in parent_b.nodes.values()
    }
    if node_profiles_a != node_profiles_b:
        reasons.append("parent node prompt/disposition profiles differ")
    read_profiles_a = {tuple(sorted(values)) for values in parent_a.read_permissions.values()}
    read_profiles_b = {tuple(sorted(values)) for values in parent_b.read_permissions.values()}
    if read_profiles_a != read_profiles_b:
        reasons.append("parent read permission profiles differ")
    write_profiles_a = {tuple(sorted(values)) for values in parent_a.write_permissions.values()}
    write_profiles_b = {tuple(sorted(values)) for values in parent_b.write_permissions.values()}
    if write_profiles_a != write_profiles_b:
        reasons.append("parent write permission profiles differ")
    return reasons


def mutate_topology(parent: Genome, *, operator: str, seed: int) -> OperatorResult:
    rng = random.Random(seed)
    nodes = parent.node_ids[:]
    edges = set(_edges(parent))
    metadata = {
        "operator": operator,
        "seed": seed,
        "parent_genome_ids": [parent.genome_id],
        "changed_nodes": [],
        "changed_edges": [],
        "repair_actions": [],
        "rejection_reasons": [],
    }
    min_nodes, max_nodes = parent.node_count_bounds
    if operator == "add_node":
        if parent.fixed_node_count or len(nodes) >= max_nodes:
            metadata["rejection_reasons"].append("add_node disabled or at max_nodes")
        else:
            new_id = _next_available_node_id(nodes)
            nodes.append(new_id)
            metadata["changed_nodes"].append(["add", new_id])
    elif operator == "remove_node":
        if parent.fixed_node_count or len(nodes) <= min_nodes:
            metadata["rejection_reasons"].append("remove_node disabled or at min_nodes")
        else:
            remove = rng.choice(nodes)
            nodes.remove(remove)
            removed_edges = sorted((s, t) for s, t in edges if s == remove or t == remove)
            edges = {(s, t) for s, t in edges if s != remove and t != remove}
            metadata["changed_nodes"].append(["remove", remove])
            metadata["changed_edges"].extend([["remove", *edge] for edge in removed_edges])
    elif operator == "add_edge":
        choices = sorted((s, t) for s in nodes for t in nodes if s != t and (s, t) not in edges)
        if not choices:
            metadata["rejection_reasons"].append("no edge available to add")
        else:
            edge = rng.choice(choices)
            edges.add(edge)
            metadata["changed_edges"].append(["add", *edge])
    elif operator == "remove_edge":
        if not edges:
            metadata["rejection_reasons"].append("no edge available to remove")
        else:
            edge = rng.choice(sorted(edges))
            edges.remove(edge)
            metadata["changed_edges"].append(["remove", *edge])
    elif operator == "rewire_edge":
        if not edges:
            metadata["rejection_reasons"].append("no edge available to rewire")
        else:
            old = rng.choice(sorted(edges))
            edges.remove(old)
            choices = sorted((s, t) for s in nodes for t in nodes if s != t and (s, t) not in edges)
            if choices:
                new = rng.choice(choices)
                edges.add(new)
                metadata["changed_edges"].append(["rewire", *old, *new])
            else:
                edges.add(old)
                metadata["rejection_reasons"].append("no rewire target available")
    else:
        metadata["rejection_reasons"].append(f"unknown operator {operator}")
    if metadata["rejection_reasons"]:
        return OperatorResult(
            genome=None,
            rejected=True,
            reasons=list(metadata["rejection_reasons"]),
            metadata=metadata,
        )
    child = make_topology_child(
        parent,
        genome_id=f"{parent.genome_id}_{operator}_{seed}",
        node_ids=nodes,
        edges=sorted(edges),
        seed=seed,
        generation=parent.generation + 1,
        parent_genome_ids=[parent.genome_id],
        mutation_metadata=metadata,
    )
    viability = validate_genome(child)
    if not viability.is_viable:
        child.mutation_metadata["rejection_reasons"] = viability.reasons
        metadata["rejection_reasons"] = list(viability.reasons)
        return OperatorResult(
            genome=None,
            rejected=True,
            reasons=list(viability.reasons),
            metadata=metadata,
        )
    return OperatorResult(genome=child, rejected=False, reasons=[], metadata=metadata)


def recombine_topologies(parent_a: Genome, parent_b: Genome, *, seed: int) -> OperatorResult:
    rng = random.Random(seed)
    compatibility_reasons = _frozen_profiles_compatible(parent_a, parent_b)
    if compatibility_reasons:
        metadata = {
            "operator": "recombine",
            "seed": seed,
            "parent_genome_ids": [parent_a.genome_id, parent_b.genome_id],
            "changed_nodes": [],
            "changed_edges": [],
            "repair_actions": [],
            "rejection_reasons": compatibility_reasons,
        }
        return OperatorResult(
            genome=None,
            rejected=True,
            reasons=compatibility_reasons,
            metadata=metadata,
        )
    min_nodes, max_nodes = parent_a.node_count_bounds
    node_pool = sorted(set(parent_a.node_ids) | set(parent_b.node_ids))
    rng.shuffle(node_pool)
    count = min(max(len(parent_a.node_ids), len(parent_b.node_ids)), max_nodes)
    count = max(count, min_nodes)
    nodes = sorted(node_pool[:count])
    edge_pool = [edge for edge in sorted(set(_edges(parent_a)) | set(_edges(parent_b))) if edge[0] in nodes and edge[1] in nodes and edge[0] != edge[1]]
    edges = [edge for edge in edge_pool if rng.random() < 0.5]
    metadata = {
        "operator": "recombine",
        "seed": seed,
        "parent_genome_ids": [parent_a.genome_id, parent_b.genome_id],
        "changed_nodes": nodes,
        "changed_edges": edges,
        "repair_actions": [],
        "rejection_reasons": [],
    }
    child = make_topology_child(
        parent_a,
        genome_id=f"recombine_{parent_a.genome_id}_{parent_b.genome_id}_{seed}",
        node_ids=nodes,
        edges=edges,
        seed=seed,
        generation=max(parent_a.generation, parent_b.generation) + 1,
        parent_genome_ids=[parent_a.genome_id, parent_b.genome_id],
        mutation_metadata=metadata,
        additional_node_templates=parent_b.nodes,
        additional_read_permissions=parent_b.read_permissions,
        additional_write_permissions=parent_b.write_permissions,
    )
    viability = validate_genome(child)
    if not viability.is_viable:
        metadata["rejection_reasons"] = list(viability.reasons)
        return OperatorResult(
            genome=None,
            rejected=True,
            reasons=list(viability.reasons),
            metadata=metadata,
        )
    return OperatorResult(genome=child, rejected=False, reasons=[], metadata=metadata)
