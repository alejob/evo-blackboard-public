"""Blind institutional evolution: genomes and ordinal ranks are the entire input."""
from __future__ import annotations

import random
from typing import Literal

from pydantic import Field, model_validator

from evo_blackboard.genomes.cooperation import Institution, StrictModel


class BlindPopulation(StrictModel):
    genomes: list[Institution] = Field(min_length=2)
    ranks: list[int]

    @model_validator(mode="after")
    def rank_permutation(self) -> "BlindPopulation":
        if sorted(self.ranks) != list(range(len(self.genomes))):
            raise ValueError("ranks must be a permutation, without raw scores")
        if len({g.workers for g in self.genomes}) != 1:
            raise ValueError("worker count is frozen within evolution")
        return self


def static_institution(topology: str, *, workers: int, seed: int) -> Institution:
    rng = random.Random(seed)
    edges: list[tuple[int, int]]
    if topology in {"solo", "independent"}:
        edges = []
    elif topology == "fully_connected":
        edges = [(a, b) for a in range(workers) for b in range(workers) if a != b]
    elif topology == "ring":
        edges = [(a, (a + 1) % workers) for a in range(workers) if workers > 1]
    elif topology == "chain":
        edges = [(a, a + 1) for a in range(workers - 1)]
    elif topology == "star":
        edges = [(a, b) for a in range(workers) for b in range(workers)
                 if a != b and (a == 0 or b == 0)]
    elif topology == "hierarchy":
        edges = [(a, (a - 1) // 2) for a in range(1, workers)]
    elif topology == "random_sparse":
        edges = [(a, b) for a in range(workers) for b in range(workers)
                 if a != b and rng.random() < 0.25]
    else:
        raise ValueError(f"unknown topology: {topology}")
    return Institution(workers=workers, edges=edges, order=list(range(workers)))


def mutate_institution(
    parent: Institution, *, seed: int,
    scope: Literal["topology", "topology_schedule", "full"],
) -> Institution:
    rng = random.Random(seed)
    genes = ["edges"]
    if scope in {"topology_schedule", "full"}:
        genes += ["order", "schedule"]
    if scope == "full":
        genes += ["peer_start_round", "history_per_worker", "peer_gate",
                  "aggregation", "read_notes", "write_notes"]
    gene = rng.choice(genes)
    payload = parent.model_dump()
    if gene == "edges":
        a, b = rng.sample(range(parent.workers), 2)
        edges = set(parent.edges)
        edges.symmetric_difference_update({(a, b)})
        payload[gene] = sorted(edges)
    elif gene == "order":
        a, b = rng.sample(range(parent.workers), 2)
        order = list(parent.order)
        order[a], order[b] = order[b], order[a]
        payload[gene] = order
    else:
        domains = {
            "schedule": ["synchronous", "sequential"],
            "peer_start_round": [1, 2, 3], "history_per_worker": [1, 2, 4],
            "peer_gate": ["all", "valid", "public_pass"],
            "aggregation": ["plurality", "public_score_plurality"],
            "read_notes": [False, True], "write_notes": [False, True],
        }
        payload[gene] = rng.choice([v for v in domains[gene] if v != payload[gene]])
    return Institution.model_validate(payload)


def next_population(
    blind: BlindPopulation, *, seed: int, survivors: int,
    scope: Literal["topology", "topology_schedule", "full"],
    random_parents: bool = False,
) -> list[Institution]:
    """Selection removal changes parent/elite sampling, not labels on lineages."""
    if not 1 <= survivors < len(blind.genomes):
        raise ValueError("invalid survivor count")
    rng = random.Random(seed)
    indexes = (rng.choices(range(len(blind.genomes)), k=survivors) if random_parents
               else sorted(range(len(blind.genomes)), key=lambda i: blind.ranks[i])[:survivors])
    parents = [blind.genomes[i] for i in indexes]
    result = list(parents)
    while len(result) < len(blind.genomes):
        a, b = rng.choices(parents, k=2)
        # Recombine only the evolvable fields. All other genes stay fixed.
        payload = a.model_dump()
        mutable = ["edges"]
        if scope in {"topology_schedule", "full"}:
            mutable += ["schedule", "order"]
        if scope == "full":
            mutable += ["peer_start_round", "history_per_worker", "peer_gate",
                        "aggregation", "read_notes", "write_notes"]
        for gene in mutable:
            if rng.random() < 0.5:
                payload[gene] = getattr(b, gene)
        result.append(mutate_institution(Institution.model_validate(payload),
                                        seed=rng.randrange(2**31), scope=scope))
    return result


def initial_population(*, workers: int, population: int, seed: int) -> list[Institution]:
    """Same generation zero for every scope and its random-parent control."""
    names = ["independent", "fully_connected", "ring", "star", "chain", "random_sparse"]
    return [static_institution(names[i % len(names)], workers=workers, seed=seed + i)
            for i in range(population)]
