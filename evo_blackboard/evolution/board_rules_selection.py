"""Deterministic nomination; final selection belongs to common validation."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

from evo_blackboard.experiments.board_rules import BoardRules
from evo_blackboard.experiments.checkpoint import content_hash


def nominate(records: list[dict[str, Any]], *, last: int, seed: int) -> list[dict[str, Any]]:
    """Require presence in every distinct generation; weight generations equally.

    Duplicate copies are averaged within each generation. Ties are resolved by
    the canonical genome hash. No eligible candidate is a hard failure, not a
    silently relaxed fallback. Seed is explicit; this function draws no randomness.
    """
    if type(seed) is not int or last < 1 or len(records) < last:
        raise ValueError("insufficient nomination generations or invalid seed")
    generations = [r["generation"] for r in records]
    if len(generations) != len(set(generations)):
        raise ValueError("duplicate generation records")
    window = sorted(records, key=lambda r: r["generation"])[-last:]
    if [r["generation"] for r in window] != list(range(window[0]["generation"], window[0]["generation"] + last)):
        raise ValueError("missing generation in nomination window")
    values: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    genomes: dict[str, dict[str, str]] = {}
    for record in window:
        for row in record["rules"]:
            genome = BoardRules.from_dict(row["rules"]).as_dict()
            key = content_hash(genome)
            genomes[key] = genome
            values[key][record["generation"]].append(row["fitness"])
    result = [{"candidate_id": key, "rules": genomes[key],
               "generation_means": {str(g): mean(v) for g, v in sorted(per.items())},
               "pooled_fitness": mean(mean(v) for v in per.values())}
              for key, per in values.items() if len(per) == last]
    if not result:
        raise ValueError("no candidate appears in every nomination generation")
    return sorted(result, key=lambda r: (-r["pooled_fitness"], r["candidate_id"]))

