"""Deterministic descriptive measures; specialization alone is not emergence."""
from __future__ import annotations

import math


def specialization_bits(histograms: dict[str, dict[str, int]]) -> float:
    """Mutual information between worker identity and proposed action type."""
    worker_totals = {worker: sum(counts.values()) for worker, counts in histograms.items()}
    total = sum(worker_totals.values())
    if not total:
        return 0.0
    action_totals: dict[str, int] = {}
    for counts in histograms.values():
        for action, count in counts.items():
            action_totals[action] = action_totals.get(action, 0) + count
    return sum(count / total * math.log2(count * total / (worker_totals[worker] * action_totals[action]))
               for worker, counts in histograms.items() for action, count in counts.items() if count)


def edge_recurrence(genomes: list[dict]) -> dict:
    """Aligned-node edge overlap, explicitly not graph-isomorphism evidence."""
    pairs = []
    for i, first in enumerate(genomes):
        for j, second in enumerate(genomes[i + 1:], i + 1):
            a, b = set(map(tuple, first["edges"])), set(map(tuple, second["edges"]))
            pairs.append({"replicate_a": i, "replicate_b": j,
                          "edge_jaccard": len(a & b) / len(a | b) if a | b else 1.0})
    return {"measure": "aligned_node_edge_jaccard", "pairs": pairs,
            "interpretation": "descriptive recurrence; does not establish an isomorphic social motif"}
