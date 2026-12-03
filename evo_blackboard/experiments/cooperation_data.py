"""Task-group partitions; only the requested partition is materialized."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Literal

from evo_blackboard.benchmarks.arc_agi import ArcTask
from evo_blackboard.benchmarks.graph_coloring import generate_graph_coloring_partition
from evo_blackboard.genomes.contracts import GraphColoringGeneratorConfig
from evo_blackboard.genomes.cooperation import CooperationConfig, PublicProblem, SealedProblem


def digest(payload: object) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def arc_partition_ids(config: CooperationConfig, *, root: Path) -> dict[str, list[str]]:
    """Partition filenames only; never open sealed task contents to make a split."""
    directory = root / config.dataset.arc_data_root / "training"
    if not directory.is_dir():
        raise FileNotFoundError("ARC training directory is missing; no dataset is downloaded automatically")
    excluded = set(config.dataset.arc_excluded_task_ids)
    names = sorted(path.stem for path in directory.glob("*.json") if path.stem not in excluded)
    random.Random(config.dataset.seed).shuffle(names)
    counts = {part: getattr(config.dataset, f"{part}_count")
              for part in ("calibration", "evolution", "validation", "final")}
    if len(names) < sum(counts.values()):
        raise ValueError("insufficient distinct ARC task files for the declared partitions")
    partitions: dict[str, list[str]] = {}
    offset = 0
    for part, count in counts.items():
        partitions[part] = sorted(names[offset:offset + count])
        offset += count
    return partitions


def load_partition(
    config: CooperationConfig, partition: Literal["calibration", "evolution", "validation", "final", "transfer"],
    *, root: Path, graph_nodes: int | None = None,
    arc_ids: dict[str, list[str]] | None = None,
) -> list[SealedProblem]:
    dataset = config.dataset
    if config.family == "graph_coloring":
        if graph_nodes is None or graph_nodes not in [*dataset.graph_node_counts, dataset.graph_transfer_nodes]:
            raise ValueError("graph_nodes must be a registered difficulty")
        part_index = ["calibration", "evolution", "validation", "final", "transfer"].index(partition)
        # Fixed disjoint intervals by partition and size; no legacy V10/V11 seeds.
        base = dataset.seed + part_index * 1_000_000 + graph_nodes * 1000
        count = dataset.final_count if partition == "transfer" else getattr(dataset, f"{partition}_count")
        graphs = generate_graph_coloring_partition(seed=base, count=count,
            split_label="held_out" if partition in {"validation", "final", "transfer"} else "evolution",
            generation_config=GraphColoringGeneratorConfig(version="cooperation_v1.0.0",
                min_nodes=graph_nodes, max_nodes=graph_nodes, color_count=3,
                cross_color_edge_probability=dataset.graph_edge_probability,
                ensure_chromatic_clique=True, problem_token_budget=config.token_budget))
        return [SealedProblem(public=PublicProblem(problem_id=g.problem_id, family="graph_coloring",
            payload={"nodes": g.nodes, "edges": g.edges, "color_count": g.color_count}),
            source_fingerprint=g.instance_fingerprint, partition=partition) for g in graphs]
    if partition == "transfer":
        raise ValueError("ARC has no separate difficulty-transfer set in this condition")
    ids = (arc_ids or arc_partition_ids(config, root=root))[partition]
    expected = getattr(dataset, f"{partition}_count")
    if len(ids) != expected or len(ids) != len(set(ids)):
        raise ValueError("invalid sealed ARC partition cardinality")
    result: list[SealedProblem] = []
    for task_id in ids:
        if Path(task_id).name != task_id or not task_id.isalnum():
            raise ValueError("invalid ARC task ID")
        payload = json.loads((root / dataset.arc_data_root / "training" / f"{task_id}.json").read_text())
        if not payload["test"]:
            raise ValueError("ARC task has no test inputs")
        # Validate all siblings together and score all-or-nothing at task level.
        for i, pair in enumerate(payload["test"]):
            ArcTask(task_id=task_id, train_pairs=payload["train"], test_input=pair["input"],
                    test_output=pair["output"], test_index=i, split_label="training")
        public = PublicProblem(problem_id=task_id, family="arc_agi_1", payload={
            "train": payload["train"], "test_inputs": [p["input"] for p in payload["test"]]})
        result.append(SealedProblem(public=public, answers=[p["output"] for p in payload["test"]],
            source_fingerprint=digest(payload), partition=partition))
    if len({p.source_fingerprint for p in result}) != len(result):
        raise ValueError("duplicate task content inside partition")
    return result


def assert_disjoint(partitions: list[list[SealedProblem]]) -> None:
    ids: set[str] = set()
    fingerprints: set[str] = set()
    for partition in partitions:
        for problem in partition:
            if problem.public.problem_id in ids or problem.source_fingerprint in fingerprints:
                raise ValueError("task identity/content leaks across partitions")
            ids.add(problem.public.problem_id)
            fingerprints.add(problem.source_fingerprint)
