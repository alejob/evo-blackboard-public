from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from evo_blackboard.genomes.contracts import (
    GraphColoringAgentAction,
    GraphColoringCoordination,
    GraphColoringMove,
    GraphColoringGeneratorConfig,
    ProblemSpecification,
    ValidationReport,
    VerificationResult,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION,
    GRAPH_COLORING_TASK_PROMPT_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION,
    render_benchmark_task_prompt,
)


class GraphColoringProblem(BaseModel):
    problem_id: str
    nodes: list[str]
    edges: list[tuple[str, str]]
    color_count: int = Field(gt=0)
    token_budget: int = Field(default=512, gt=0)
    max_steps: int = Field(default=3, gt=0)
    split_label: Literal["evolution", "held_out"] = "evolution"
    generator_seed: int = Field(strict=True)
    generation_profile: dict[str, Any] = Field(default_factory=dict)
    instance_fingerprint: str | None = Field(
        default=None,
        pattern=r"^sha256:[0-9a-f]{64}$",
    )

    @model_validator(mode="after")
    def validate_graph(self) -> "GraphColoringProblem":
        node_set = set(self.nodes)
        if len(node_set) != len(self.nodes):
            raise ValueError("nodes must be unique")
        for source, target in self.edges:
            if source not in node_set or target not in node_set:
                raise ValueError("edge endpoint missing from nodes")
            if source == target:
                raise ValueError("self edges are not allowed")
        expected_fingerprint = graph_coloring_instance_fingerprint(
            nodes=self.nodes,
            edges=self.edges,
            color_count=self.color_count,
        )
        if self.instance_fingerprint is None:
            self.instance_fingerprint = expected_fingerprint
        elif self.instance_fingerprint != expected_fingerprint:
            raise ValueError("instance_fingerprint does not match graph-coloring content")
        return self

    def to_problem_specification(self) -> ProblemSpecification:
        return ProblemSpecification(
            problem_id=self.problem_id,
            family="graph_coloring",
            description=f"Color {len(self.nodes)} nodes with {self.color_count} colors.",
            raw_input={
                "nodes": self.nodes,
                "edges": self.edges,
                "color_count": self.color_count,
                "split_label": self.split_label,
                "generator_seed": self.generator_seed,
                "generation_profile": self.generation_profile,
                "instance_fingerprint": self.instance_fingerprint,
            },
            validation_schema={"colors": "mapping from every node ID to integer color"},
            task_prompt_version=GRAPH_COLORING_TASK_PROMPT_VERSION,
            token_budget=self.token_budget,
            max_steps=self.max_steps,
        )


@dataclass(frozen=True)
class GraphColoringScore:
    colors: dict[str, int] | None
    validation_report: ValidationReport
    verification_result: VerificationResult


def graph_coloring_instance_fingerprint(
    *,
    nodes: list[str],
    edges: list[tuple[str, str]],
    color_count: int,
) -> str:
    """Hash canonical indexed graph content, independent of split and node namespace."""

    node_indexes = {node_id: index for index, node_id in enumerate(nodes)}
    canonical_edges = sorted(
        {
            tuple(sorted((node_indexes[source], node_indexes[target])))
            for source, target in edges
        }
    )
    payload = {
        "color_count": color_count,
        "edges": canonical_edges,
        "node_count": len(nodes),
    }
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def generate_graph_coloring_split(
    *,
    seed: int,
    evolution_count: int = 5,
    held_out_count: int = 5,
    generation_config: GraphColoringGeneratorConfig | dict[str, Any] | None = None,
) -> tuple[list[GraphColoringProblem], list[GraphColoringProblem]]:
    _validate_split_request(
        seed=seed,
        evolution_count=evolution_count,
        held_out_count=held_out_count,
    )
    profile = _coerce_generation_config(generation_config)
    evolution = generate_graph_coloring_partition(
        seed=seed,
        count=evolution_count,
        split_label="evolution",
        generation_config=profile,
    )
    # Adjacent seed offsets retain the legacy split while keeping partitions
    # independently materializable for held-out sealing.
    held_out = generate_graph_coloring_partition(
        seed=seed,
        count=held_out_count,
        split_label="held_out",
        seed_offset=evolution_count,
        generation_config=profile,
    )
    evolution_seeds = {problem.generator_seed for problem in evolution}
    held_out_seeds = {problem.generator_seed for problem in held_out}
    evolution_fingerprints = {problem.instance_fingerprint for problem in evolution}
    held_out_fingerprints = {problem.instance_fingerprint for problem in held_out}
    if len(evolution) != evolution_count or len(held_out) != held_out_count:
        raise RuntimeError("graph-coloring split generation returned the wrong counts")
    if evolution_seeds & held_out_seeds:
        raise RuntimeError("graph-coloring evolution and held-out seeds overlap")
    if evolution_fingerprints & held_out_fingerprints:
        raise RuntimeError("graph-coloring evolution and held-out fingerprints overlap")
    return evolution, held_out


def generate_graph_coloring_partition(
    *,
    seed: int,
    count: int,
    split_label: Literal["evolution", "held_out"],
    seed_offset: int = 0,
    generation_config: GraphColoringGeneratorConfig | dict[str, Any] | None = None,
) -> list[GraphColoringProblem]:
    """Materialize one deterministic partition without touching the other split."""

    _validate_partition_request(
        seed=seed,
        count=count,
        split_label=split_label,
        seed_offset=seed_offset,
    )
    profile = _coerce_generation_config(generation_config)
    partition = [
        _generate_problem(
            seed=seed + seed_offset + index,
            split_label=split_label,
            ordinal=index,
            generation_config=profile,
        )
        for index in range(count)
    ]
    fingerprints = [problem.instance_fingerprint for problem in partition]
    if len(fingerprints) != len(set(fingerprints)):
        raise RuntimeError(f"graph-coloring {split_label} partition contains duplicate fingerprints")
    return partition


def _coerce_generation_config(
    generation_config: GraphColoringGeneratorConfig | dict[str, Any] | None,
) -> GraphColoringGeneratorConfig:
    if generation_config is None:
        return GraphColoringGeneratorConfig()
    if isinstance(generation_config, GraphColoringGeneratorConfig):
        return generation_config
    if isinstance(generation_config, dict):
        return GraphColoringGeneratorConfig.model_validate(generation_config)
    raise TypeError("generation_config must be a GraphColoringGeneratorConfig, dict, or None")


def _validate_split_request(*, seed: int, evolution_count: int, held_out_count: int) -> None:
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    for name, count in (
        ("evolution_count", evolution_count),
        ("held_out_count", held_out_count),
    ):
        if type(count) is not int:
            raise TypeError(f"{name} must be an integer")
        if count < 1:
            raise ValueError(f"{name} must be at least 1")


def _validate_partition_request(
    *,
    seed: int,
    count: int,
    split_label: str,
    seed_offset: int,
) -> None:
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    if type(count) is not int:
        raise TypeError("count must be an integer")
    if count < 1:
        raise ValueError("count must be at least 1")
    if split_label not in {"evolution", "held_out"}:
        raise ValueError("split_label must be 'evolution' or 'held_out'")
    if type(seed_offset) is not int:
        raise TypeError("seed_offset must be an integer")
    if seed_offset < 0:
        raise ValueError("seed_offset cannot be negative")


def _generate_problem(
    seed: int,
    split_label: Literal["evolution", "held_out"],
    ordinal: int,
    generation_config: GraphColoringGeneratorConfig,
) -> GraphColoringProblem:
    rng = random.Random(seed)
    node_count = rng.randint(generation_config.min_nodes, generation_config.max_nodes)
    # Namespace vertex IDs by the instance seed. This keeps identifiers disjoint
    # across partitions without exposing the evolution/held-out label to workers.
    nodes = [
        f"gc_{seed}_{ordinal:03d}_node_{idx + 1}"
        for idx in range(node_count)
    ]
    planted_colors = _planted_color_witness(
        nodes,
        seed=seed,
        color_count=generation_config.color_count,
    )
    planted_order = sorted(nodes, key=lambda node_id: (planted_colors[node_id], node_id))
    # Rotate the color groups into a sequence whose consecutive nodes always
    # have different planted colors, yielding a connected spanning path.
    by_color = {
        color: [node_id for node_id in planted_order if planted_colors[node_id] == color]
        for color in range(generation_config.color_count)
    }
    path_order: list[str] = []
    while any(by_color.values()):
        for color in range(generation_config.color_count):
            if by_color[color]:
                path_order.append(by_color[color].pop(0))
    edges: set[tuple[str, str]] = set()
    if generation_config.color_count > 1:
        for idx in range(node_count - 1):
            edges.add(_canonical_edge(path_order[idx], path_order[idx + 1]))
    for source in nodes:
        for target in nodes:
            if source >= target:
                continue
            if (
                planted_colors[source] != planted_colors[target]
                and rng.random() < generation_config.cross_color_edge_probability
            ):
                edges.add((source, target))
    if generation_config.ensure_chromatic_clique:
        clique_nodes = [
            min(node_id for node_id in nodes if planted_colors[node_id] == color)
            for color in range(generation_config.color_count)
        ]
        for left_index, source in enumerate(clique_nodes):
            for target in clique_nodes[left_index + 1 :]:
                edges.add(_canonical_edge(source, target))
    sorted_edges = sorted(edges)
    possible_edge_count = node_count * (node_count - 1) // 2
    generation_profile = {
        **generation_config.model_dump(mode="json"),
        "realized_node_count": node_count,
        "realized_edge_count": len(sorted_edges),
        "realized_edge_density": (
            len(sorted_edges) / possible_edge_count if possible_edge_count else 0.0
        ),
    }
    fingerprint = graph_coloring_instance_fingerprint(
        nodes=nodes,
        edges=sorted_edges,
        color_count=generation_config.color_count,
    )
    problem = GraphColoringProblem(
        problem_id=f"gc_{seed}_{ordinal:03d}",
        nodes=nodes,
        edges=sorted_edges,
        color_count=generation_config.color_count,
        token_budget=generation_config.problem_token_budget,
        max_steps=generation_config.problem_max_steps,
        split_label=split_label,
        generator_seed=seed,
        generation_profile=generation_profile,
        instance_fingerprint=fingerprint,
    )
    if not verify_color_assignment(problem, planted_colors).is_semantically_correct:
        raise RuntimeError("generated graph does not satisfy its planted color witness")
    return problem


def _planted_color_witness(
    nodes: list[str],
    *,
    seed: int,
    color_count: int,
) -> dict[str, int]:
    ordered = list(nodes)
    witness_rng = random.Random(seed ^ 0x5EED_C010)
    witness_rng.shuffle(ordered)
    return {node_id: index % color_count for index, node_id in enumerate(ordered)}


def _planted_three_color_witness(nodes: list[str], *, seed: int) -> dict[str, int]:
    """Return the private deterministic witness used to constrain edge creation."""

    return _planted_color_witness(nodes, seed=seed, color_count=3)


def _canonical_edge(source: str, target: str) -> tuple[str, str]:
    return (source, target) if source < target else (target, source)


def render_graph_coloring_prompt(
    problem: GraphColoringProblem,
    visible_records: list[dict[str, Any]] | None = None,
    *,
    prompt_version: str = GRAPH_COLORING_TASK_PROMPT_VERSION,
    additional_instructions: str = "",
    self_validation_feedback: dict[str, Any] | None = None,
    proposal_mode: Literal["full_colors", "moves"] | None = None,
    search_stage: str = "initial",
    move_min: int = 1,
    move_max: int | None = None,
    institutional_strategy: dict[str, Any] | None = None,
    restart_min_hamming_distance: int = 0,
    temporary_regression_conflict_limit: int = 0,
    agent_action_max_moves: int | None = None,
) -> str:
    aliases = _node_aliases(problem)
    aliased_nodes = [aliases[node_id] for node_id in problem.nodes]
    aliased_edges = [
        (aliases[source], aliases[target])
        for source, target in problem.edges
    ]
    aliased_visible_records = _alias_visible_records(visible_records or [], aliases)
    compact_json = {"separators": (",", ":")}
    v11_prompt_versions = {
        GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION,
        GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION,
        GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION,
        GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION,
    }
    values: dict[str, Any] = {
        "problem_id": problem.problem_id,
        "nodes": json.dumps(aliased_nodes, **compact_json),
        "edges": json.dumps(aliased_edges, **compact_json),
        "max_color": problem.color_count - 1,
        "visible_records": json.dumps(
            aliased_visible_records,
            sort_keys=True,
            **compact_json,
        ),
    }
    if prompt_version in {
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
        *v11_prompt_versions,
    }:
        values["additional_instructions"] = additional_instructions.strip()
        if prompt_version in {
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
            *v11_prompt_versions,
        }:
            values["self_validation_feedback"] = json.dumps(
                self_validation_feedback,
                sort_keys=True,
                **compact_json,
            )
        if prompt_version in {
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
        }:
            active_mode = proposal_mode or (
                "moves" if aliased_visible_records else "full_colors"
            )
            if prompt_version in {
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
                GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
            }:
                if active_mode == "moves":
                    if move_min == 1 and move_max == 1:
                        values["proposal_mode"] = "SINGLE_MOVE"
                        values["proposal_output_instructions"] = (
                            "Return only strict JSON with exactly one top-level "
                            "key: move. move must be an object with exactly node "
                            "and new_color."
                        )
                    else:
                        values["proposal_mode"] = "PARENTED_MOVES"
                        values["proposal_output_instructions"] = (
                            "Return only strict JSON with exactly one top-level "
                            "key: moves. moves must be a non-empty array of "
                            "objects with exactly node and new_color."
                        )
                else:
                    values["proposal_mode"] = (
                        "FULL_RESTART"
                        if search_stage == "full_restart"
                        else "INITIAL_COMPLETE_COLORING"
                    )
                    values["proposal_output_instructions"] = (
                        "Return only strict JSON with exactly one top-level "
                        "key: colors. colors must map every actual alias under "
                        "Nodes to one allowed integer, exactly once, with no "
                        "extra keys."
                    )
            elif active_mode == "moves":
                values["proposal_mode"] = "PARENTED_MOVES"
                values["proposal_output_instructions"] = (
                    "Return only strict JSON with exactly three top-level keys: "
                    "work_log, message_to_agents, and moves. Both text fields "
                    "must be non-empty JSON strings. moves must be a non-empty "
                    "array of objects with exactly node and new_color."
                )
            else:
                values["proposal_mode"] = "INITIAL_COMPLETE_COLORING"
                values["proposal_output_instructions"] = (
                    "Return only strict JSON with exactly three top-level keys: "
                    "work_log, message_to_agents, and colors. Both text fields "
                    "must be non-empty JSON strings. colors must map every "
                    "actual alias under Nodes to one allowed integer, exactly "
                    "once, with no extra keys."
                )
        if prompt_version in {
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
        }:
            values["search_stage"] = search_stage
            values["move_count_contract"] = (
                "exactly one action"
                if (
                    prompt_version
                    in {
                        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
                        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
                    }
                    and active_mode == "moves"
                    and move_min == 1
                    and move_max == 1
                )
                else f"{move_min} through {move_max} moves"
                if move_max is not None
                else f"at least {move_min} moves"
            )
        if prompt_version in {
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
        }:
            values["institutional_strategy"] = json.dumps(
                institutional_strategy or {},
                sort_keys=True,
                **compact_json,
            )
            values["restart_min_hamming_distance"] = (
                restart_min_hamming_distance
            )
        if prompt_version in v11_prompt_versions:
            values["temporary_regression_conflict_limit"] = (
                temporary_regression_conflict_limit
            )
            values["agent_action_max_moves"] = (
                agent_action_max_moves
                if agent_action_max_moves is not None
                else len(problem.nodes)
            )
    elif prompt_version != GRAPH_COLORING_TASK_PROMPT_VERSION:
        raise ValueError(
            f"unsupported graph-coloring task prompt version: {prompt_version}"
        )
    return render_benchmark_task_prompt(
        prompt_version,
        **values,
    )


def _node_aliases(problem: GraphColoringProblem) -> dict[str, str]:
    return {
        node_id: f"v{index + 1}"
        for index, node_id in enumerate(problem.nodes)
    }


def _alias_visible_records(
    records: list[dict[str, Any]],
    aliases: dict[str, str],
) -> list[dict[str, Any]]:
    aliased: list[dict[str, Any]] = []
    for record in records:
        payload = dict(record)
        content = payload.get("content")
        if isinstance(content, dict):
            aliased_content = dict(content)
            colors = content.get("colors")
            if isinstance(colors, dict):
                aliased_content["colors"] = {
                    aliases.get(str(node_id), str(node_id)): color
                    for node_id, color in colors.items()
                }
            changes = content.get("changes")
            if isinstance(changes, list):
                aliased_content["changes"] = [
                    {
                        **change,
                        "node": aliases.get(
                            str(change.get("node")),
                            str(change.get("node")),
                        ),
                    }
                    if isinstance(change, dict)
                    else change
                    for change in changes
                ]
            moves = content.get("moves")
            if isinstance(moves, list):
                aliased_content["moves"] = [
                    {
                        **move,
                        "node": aliases.get(
                            str(move.get("node")),
                            str(move.get("node")),
                        ),
                    }
                    if isinstance(move, dict)
                    else move
                    for move in moves
                ]
            coordination = content.get("coordination")
            if isinstance(coordination, dict):
                aliased_coordination = dict(coordination)
                focus_nodes = coordination.get("focus_nodes")
                if isinstance(focus_nodes, list):
                    aliased_coordination["focus_nodes"] = [
                        aliases.get(str(node_id), str(node_id))
                        for node_id in focus_nodes
                    ]
                avoid_moves = coordination.get("avoid_moves")
                if isinstance(avoid_moves, list):
                    aliased_coordination["avoid_moves"] = [
                        {
                            **move,
                            "node": aliases.get(
                                str(move.get("node")),
                                str(move.get("node")),
                            ),
                        }
                        if isinstance(move, dict)
                        else move
                        for move in avoid_moves
                    ]
                aliased_content["coordination"] = aliased_coordination
            payload["content"] = aliased_content
        aliased.append(payload)
    return aliased


def parse_color_assignment(
    raw_response: str,
    problem: GraphColoringProblem | None = None,
) -> dict[str, int] | None:
    candidate = parse_graph_coloring_candidate(raw_response, problem)
    return candidate.get("colors") if candidate is not None else None


def parse_graph_coloring_candidate(
    raw_response: str,
    problem: GraphColoringProblem | None = None,
    *,
    require_collaboration_output: bool = False,
    require_changes_output: bool = False,
    require_moves_output: bool = False,
    minimal_output: bool = False,
    single_action_output: bool = False,
    strict_json_output: bool = False,
) -> dict[str, Any] | None:
    """Parse a complete coloring or a structured parented move candidate."""

    if not isinstance(raw_response, str):
        return None
    text = raw_response.strip()
    try:
        payload = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        if strict_json_output:
            return None
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(0))
        except (ValueError, TypeError, RecursionError):
            return None
    if not isinstance(payload, dict):
        return None
    if require_changes_output and require_moves_output:
        return None
    if single_action_output and not require_moves_output:
        return None
    required_keys = (
        set() if minimal_output else {"work_log", "message_to_agents"}
    )
    required_keys.add(
        "move"
        if require_moves_output and single_action_output
        else "moves"
        if require_moves_output
        else "colors"
    )
    if require_changes_output:
        required_keys.update({"colors", "changes"})
    if (
        require_collaboration_output or minimal_output
    ) and set(payload) != required_keys:
        return None
    alias_to_node = (
        {alias: node_id for node_id, alias in _node_aliases(problem).items()}
        if problem is not None
        else {}
    )
    candidate: dict[str, Any] = {}
    if require_moves_output:
        raw_move_payload = payload.get("move") if single_action_output else None
        raw_moves = (
            [raw_move_payload]
            if single_action_output
            else payload.get("moves")
        )
        if (
            not isinstance(raw_moves, list)
            or not raw_moves
            or (single_action_output and len(raw_moves) != 1)
        ):
            return None
        parsed_moves: list[dict[str, int | str]] = []
        seen_nodes: set[str] = set()
        for move in raw_moves:
            if not isinstance(move, dict) or set(move) != {"node", "new_color"}:
                return None
            raw_node_id = move["node"]
            new_color = move["new_color"]
            if not isinstance(raw_node_id, str) or type(new_color) is not int:
                return None
            canonical_node_id = alias_to_node.get(raw_node_id, raw_node_id)
            if canonical_node_id in seen_nodes:
                return None
            seen_nodes.add(canonical_node_id)
            parsed_moves.append(
                {
                    "node": canonical_node_id,
                    "new_color": new_color,
                }
            )
        candidate["moves"] = parsed_moves
    else:
        colors = payload.get("colors")
        if not isinstance(colors, dict):
            return None
        parsed: dict[str, int] = {}
        for node_id, color in colors.items():
            if type(color) is not int:
                return None
            raw_node_id = str(node_id)
            canonical_node_id = alias_to_node.get(raw_node_id, raw_node_id)
            if canonical_node_id in parsed:
                return None
            parsed[canonical_node_id] = color
        candidate["colors"] = parsed
    if "work_log" in payload:
        work_log = payload["work_log"]
        if not isinstance(work_log, str):
            return None
        if require_collaboration_output and not work_log.strip():
            return None
        candidate["work_log"] = work_log
    if "message_to_agents" in payload:
        message_to_agents = payload["message_to_agents"]
        if not isinstance(message_to_agents, str):
            return None
        if require_collaboration_output and not message_to_agents.strip():
            return None
        candidate["message_to_agents"] = message_to_agents
    if "changes" in payload:
        raw_changes = payload["changes"]
        if not isinstance(raw_changes, list):
            return None
        parsed_changes: list[dict[str, int | str]] = []
        for change in raw_changes:
            if not isinstance(change, dict) or set(change) != {
                "node",
                "old_color",
                "new_color",
            }:
                return None
            raw_node_id = change["node"]
            old_color = change["old_color"]
            new_color = change["new_color"]
            if (
                not isinstance(raw_node_id, str)
                or type(old_color) is not int
                or type(new_color) is not int
            ):
                return None
            canonical_node_id = alias_to_node.get(raw_node_id, raw_node_id)
            parsed_changes.append(
                {
                    "node": canonical_node_id,
                    "old_color": old_color,
                    "new_color": new_color,
                }
            )
        candidate["changes"] = parsed_changes
    return candidate


def parse_graph_coloring_agent_action(
    raw_response: str,
    problem: GraphColoringProblem,
    *,
    max_moves: int,
) -> tuple[GraphColoringAgentAction | None, ValidationReport]:
    """Parse one strict V11 coordination/action envelope without choosing it."""

    errors: list[str] = []
    if not isinstance(raw_response, str):
        errors.append("agent action response must be a string")
        return None, ValidationReport(is_syntactically_valid=False, errors=errors)
    try:
        payload = json.loads(raw_response.strip())
    except (ValueError, TypeError, RecursionError):
        errors.append("agent action response must be one strict JSON object")
        return None, ValidationReport(is_syntactically_valid=False, errors=errors)
    if not isinstance(payload, dict) or set(payload) != {"coordination", "action"}:
        errors.append("agent action must contain exactly coordination and action")
        return None, ValidationReport(is_syntactically_valid=False, errors=errors)
    raw_coordination = payload.get("coordination")
    raw_action = payload.get("action")
    if not isinstance(raw_coordination, dict) or not isinstance(raw_action, dict):
        errors.append("coordination and action must both be JSON objects")
        return None, ValidationReport(is_syntactically_valid=False, errors=errors)

    aliases = _node_aliases(problem)
    alias_to_node = {alias: node_id for node_id, alias in aliases.items()}

    def canonical_node(raw_node: Any, *, field_name: str) -> str | None:
        if not isinstance(raw_node, str):
            errors.append(f"{field_name} must be a string node alias")
            return None
        node_id = alias_to_node.get(raw_node, raw_node)
        if node_id not in problem.nodes:
            errors.append(f"{field_name} contains unknown node {raw_node!r}")
            return None
        return node_id

    raw_focus_nodes = raw_coordination.get("focus_nodes")
    if not isinstance(raw_focus_nodes, list):
        errors.append("coordination.focus_nodes must be an array")
        raw_focus_nodes = []
    focus_nodes = [
        node_id
        for index, raw_node in enumerate(raw_focus_nodes)
        if (node_id := canonical_node(raw_node, field_name=f"focus_nodes[{index}]"))
        is not None
    ]

    def canonical_moves(raw_moves: Any, *, field_name: str) -> list[dict[str, Any]]:
        if not isinstance(raw_moves, list):
            errors.append(f"{field_name} must be an array")
            return []
        parsed_moves: list[dict[str, Any]] = []
        for index, raw_move in enumerate(raw_moves):
            if not isinstance(raw_move, dict) or set(raw_move) != {"node", "new_color"}:
                errors.append(
                    f"{field_name}[{index}] must contain exactly node and new_color"
                )
                continue
            node_id = canonical_node(
                raw_move.get("node"),
                field_name=f"{field_name}[{index}].node",
            )
            new_color = raw_move.get("new_color")
            if type(new_color) is not int or not 0 <= new_color < problem.color_count:
                errors.append(
                    f"{field_name}[{index}].new_color must be in "
                    f"[0, {problem.color_count - 1}]"
                )
                continue
            if node_id is not None:
                parsed_moves.append({"node": node_id, "new_color": new_color})
        return parsed_moves

    avoid_moves = canonical_moves(
        raw_coordination.get("avoid_moves"),
        field_name="coordination.avoid_moves",
    )
    action_kind = raw_action.get("kind")
    moves: list[dict[str, Any]] = []
    colors: dict[str, int] | None = None
    if action_kind == "moves":
        if set(raw_action) != {"kind", "moves"}:
            errors.append("moves action must contain exactly kind and moves")
        moves = canonical_moves(raw_action.get("moves"), field_name="action.moves")
        raw_moves = raw_action.get("moves")
        if isinstance(raw_moves, list) and not 1 <= len(raw_moves) <= max_moves:
            errors.append(f"action.moves must contain between 1 and {max_moves} moves")
    elif action_kind == "restart":
        if set(raw_action) != {"kind", "colors"}:
            errors.append("restart action must contain exactly kind and colors")
        raw_colors = raw_action.get("colors")
        if not isinstance(raw_colors, dict):
            errors.append("restart action colors must be an object")
        else:
            colors = {}
            for raw_node, color in raw_colors.items():
                node_id = canonical_node(raw_node, field_name="action.colors key")
                if type(color) is not int or not 0 <= color < problem.color_count:
                    errors.append(
                        f"action.colors[{raw_node!r}] must be in "
                        f"[0, {problem.color_count - 1}]"
                    )
                    continue
                if node_id is not None:
                    if node_id in colors:
                        errors.append(f"action.colors duplicates node {raw_node!r}")
                    colors[node_id] = color
            if set(colors) != set(problem.nodes):
                errors.append("restart action must color every problem node exactly once")
    else:
        errors.append("action.kind must be moves or restart")

    if errors:
        return None, ValidationReport(is_syntactically_valid=False, errors=errors)
    normalized_coordination = {
        **raw_coordination,
        "focus_nodes": focus_nodes,
        "avoid_moves": avoid_moves,
    }
    try:
        parsed = GraphColoringAgentAction(
            coordination=GraphColoringCoordination.model_validate(
                normalized_coordination
            ),
            action_kind=action_kind,
            moves=[GraphColoringMove.model_validate(move) for move in moves],
            colors=colors,
        )
    except ValidationError as exc:
        return None, ValidationReport(
            is_syntactically_valid=False,
            errors=[error["msg"] for error in exc.errors()],
        )
    return parsed, ValidationReport(is_syntactically_valid=True, errors=[])


def graph_coloring_agent_action_schema(
    problem: GraphColoringProblem,
    *,
    max_moves: int,
) -> dict[str, Any]:
    """Return V11's static structural schema, independent of search history."""

    if isinstance(max_moves, bool) or not 1 <= max_moves <= len(problem.nodes):
        raise ValueError("max_moves must be between 1 and the problem node count")
    aliases = [_node_aliases(problem)[node_id] for node_id in problem.nodes]
    move = {
        "type": "object",
        "properties": {
            "node": {"type": "string", "enum": aliases},
            "new_color": {
                "type": "integer",
                "minimum": 0,
                "maximum": problem.color_count - 1,
            },
        },
        "required": ["node", "new_color"],
        "additionalProperties": False,
    }
    string_ids = {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "uniqueItems": True,
    }
    colors = {
        "type": "object",
        "properties": {
            alias: {
                "type": "integer",
                "minimum": 0,
                "maximum": problem.color_count - 1,
            }
            for alias in aliases
        },
        "required": aliases,
        "additionalProperties": False,
    }
    coordination_properties = {
        "branch_id": {"type": "string", "minLength": 1, "maxLength": 96},
        "parent_record_id": {
            "oneOf": [
                {"type": "string", "minLength": 1},
                {"type": "null"},
            ]
        },
        "focus_nodes": {
            "type": "array",
            "items": {"type": "string", "enum": aliases},
            "uniqueItems": True,
        },
        "avoid_moves": {
            "type": "array",
            "items": move,
            "uniqueItems": True,
        },
        "negative_evidence_record_ids": dict(string_ids),
        "requested_action": {
            "type": "string",
            "enum": [
                "repair",
                "continue_branch",
                "create_branch",
                "rollback",
                "restart",
            ],
        },
        "branch_objective": {
            "type": "string",
            "enum": [
                "reduce_conflicts",
                "explore_alternative",
                "recover_regression",
                "diversify",
            ],
        },
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "dependency_record_ids": dict(string_ids),
    }
    coordination_required = list(coordination_properties)
    return {
        "type": "object",
        "properties": {
            "coordination": {
                "type": "object",
                "properties": coordination_properties,
                "required": coordination_required,
                "additionalProperties": False,
            },
            "action": {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "kind": {"const": "moves"},
                            "moves": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": max_moves,
                                "items": move,
                                "uniqueItems": True,
                            },
                        },
                        "required": ["kind", "moves"],
                        "additionalProperties": False,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "kind": {"const": "restart"},
                            "colors": colors,
                        },
                        "required": ["kind", "colors"],
                        "additionalProperties": False,
                    },
                ]
            },
        },
        "required": ["coordination", "action"],
        "additionalProperties": False,
    }


def apply_color_moves(
    parent_colors: dict[str, int] | None,
    moves: list[dict[str, Any]] | None,
    *,
    color_count: int,
    min_moves: int = 1,
    max_moves: int | None = None,
) -> tuple[dict[str, int] | None, ValidationReport]:
    """Apply a sparse parented recoloring contract in deterministic Python."""

    errors: list[str] = []
    if not isinstance(parent_colors, dict):
        errors.append("parented moves require a comparable parent coloring")
    if not isinstance(moves, list):
        errors.append("parented moves must be a list")
    elif len(moves) < min_moves:
        errors.append(
            f"parented moves must contain at least {min_moves} move(s)"
        )
    elif max_moves is not None and len(moves) > max_moves:
        errors.append(
            f"parented moves must contain at most {max_moves} move(s)"
        )
    if errors:
        return None, ValidationReport(
            is_syntactically_valid=False,
            errors=errors,
        )

    assert parent_colors is not None
    assert moves is not None
    candidate = dict(parent_colors)
    seen_nodes: set[str] = set()
    for move in moves:
        if not isinstance(move, dict) or set(move) != {"node", "new_color"}:
            errors.append("each move must contain exactly node and new_color")
            continue
        node = move["node"]
        new_color = move["new_color"]
        if not isinstance(node, str):
            errors.append("move node must be a string")
            continue
        if node in seen_nodes:
            errors.append(f"move node {node!r} is duplicated")
            continue
        seen_nodes.add(node)
        if node not in parent_colors:
            errors.append(f"move node {node!r} is absent from the parent")
            continue
        if type(new_color) is not int or not 0 <= new_color < color_count:
            errors.append(
                f"move {node!r} new_color must be in [0, {color_count - 1}]"
            )
            continue
        if new_color == parent_colors[node]:
            errors.append(
                f"move {node!r} new_color must differ from the parent"
            )
            continue
        candidate[node] = new_color
    if errors:
        return None, ValidationReport(
            is_syntactically_valid=False,
            errors=errors,
        )
    return candidate, ValidationReport(
        is_syntactically_valid=True,
        errors=[],
    )


def graph_coloring_structured_output_schema(
    problem: GraphColoringProblem,
    *,
    mode: Literal["full_colors", "moves"],
    parent_colors: dict[str, int] | None = None,
    parent_aware: bool = False,
    min_moves: int = 1,
    max_moves: int | None = None,
    required_node: str | None = None,
    excluded_moves: set[tuple[str, int]] | None = None,
    minimal_output: bool = False,
    single_action_output: bool = False,
) -> dict[str, Any]:
    """Build the exact provider JSON schema for one aliased graph instance."""

    aliases = _node_aliases(problem)
    text_property = {"type": "string", "minLength": 1}
    properties: dict[str, Any] = (
        {}
        if minimal_output
        else {
            "work_log": dict(text_property),
            "message_to_agents": dict(text_property),
        }
    )
    required = [] if minimal_output else ["work_log", "message_to_agents"]
    if mode == "full_colors":
        aliased_nodes = [aliases[node_id] for node_id in problem.nodes]
        properties["colors"] = {
            "type": "object",
            "properties": {
                alias: {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": problem.color_count - 1,
                }
                for alias in aliased_nodes
            },
            "required": aliased_nodes,
            "additionalProperties": False,
        }
        required.append("colors")
    else:
        if min_moves < 1:
            raise ValueError("min_moves must be at least 1")
        if max_moves is not None and max_moves < min_moves:
            raise ValueError("max_moves must be greater than or equal to min_moves")
        if parent_aware and not isinstance(parent_colors, dict):
            raise ValueError("parent-aware move schema requires parent_colors")
        if required_node is not None and required_node not in problem.nodes:
            raise ValueError("required_node must be an actual problem node")
        invalid_excluded_nodes = sorted(
            {
                node_id
                for node_id, _ in excluded_moves or set()
                if node_id not in problem.nodes
            }
        )
        if invalid_excluded_nodes:
            raise ValueError(
                "excluded_moves contains unknown nodes: "
                f"{invalid_excluded_nodes}"
            )
        if single_action_output and (min_moves != 1 or max_moves != 1):
            raise ValueError(
                "single-action output requires exactly one move"
            )
        generic_move_item = {
            "type": "object",
            "properties": {
                "node": {
                    "type": "string",
                    "enum": [aliases[node_id] for node_id in problem.nodes],
                },
                "new_color": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": problem.color_count - 1,
                },
            },
            "required": ["node", "new_color"],
            "additionalProperties": False,
        }
        move_items: dict[str, Any] = generic_move_item
        if parent_aware:
            assert parent_colors is not None
            schema_nodes = (
                [required_node]
                if single_action_output and required_node is not None
                else list(problem.nodes)
            )
            allowed_colors_by_node = {
                node_id: [
                    color
                    for color in range(problem.color_count)
                    if color != parent_colors[node_id]
                    and (node_id, color) not in (excluded_moves or set())
                ]
                for node_id in schema_nodes
            }
            schema_nodes = [
                node_id
                for node_id in schema_nodes
                if allowed_colors_by_node[node_id]
            ]
            if not schema_nodes:
                raise ValueError(
                    "parent-aware move schema has no untried moves"
                )
            move_items = {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": {
                            "node": {"const": aliases[node_id]},
                            "new_color": {
                                "type": "integer",
                                "enum": [
                                    *allowed_colors_by_node[node_id]
                                ],
                            },
                        },
                        "required": ["node", "new_color"],
                        "additionalProperties": False,
                    }
                    for node_id in schema_nodes
                ]
            }
        if single_action_output:
            if required_node is not None and not parent_aware:
                move_items = {
                    **move_items,
                    "properties": {
                        **move_items["properties"],
                        "node": {"const": aliases[required_node]},
                    },
                }
            properties["move"] = move_items
            required.append("move")
        else:
            properties["moves"] = {
                "type": "array",
                "minItems": min_moves,
                "items": move_items,
                "uniqueItems": True,
            }
            if max_moves is not None:
                properties["moves"]["maxItems"] = max_moves
            if required_node is not None:
                properties["moves"]["contains"] = {
                    "type": "object",
                    "properties": {
                        "node": {"const": aliases[required_node]},
                    },
                    "required": ["node"],
                }
                properties["moves"]["minContains"] = 1
            required.append("moves")
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def derive_color_changes(
    parent_colors: dict[str, int] | None,
    candidate_colors: dict[str, int],
) -> list[dict[str, int | str]]:
    """Derive the exact deterministic delta from one coloring to another."""

    if not isinstance(parent_colors, dict):
        return []
    return [
        {
            "node": node,
            "old_color": parent_colors[node],
            "new_color": candidate_colors[node],
        }
        for node in sorted(parent_colors)
        if node in candidate_colors
        and candidate_colors[node] != parent_colors[node]
    ]


def validate_color_changes(
    parent_colors: dict[str, int] | None,
    candidate_colors: dict[str, int] | None,
    changes: list[dict[str, Any]] | None,
) -> ValidationReport:
    """Validate an exact, non-empty coloring delta against one parent."""

    if not isinstance(parent_colors, dict):
        return ValidationReport(
            is_syntactically_valid=changes == [],
            errors=[] if changes == [] else ["initial proposal changes must be empty"],
        )
    if not isinstance(candidate_colors, dict) or not isinstance(changes, list):
        return ValidationReport(
            is_syntactically_valid=False,
            errors=["parented proposal requires a structured changes list"],
        )
    errors: list[str] = []
    if not changes:
        errors.append("parented proposal must change at least one node")
    declared_nodes: list[str] = []
    for change in changes:
        if not isinstance(change, dict):
            errors.append("each change must be an object")
            continue
        node = change.get("node")
        old_color = change.get("old_color")
        new_color = change.get("new_color")
        if not isinstance(node, str):
            errors.append("change node must be a string")
            continue
        declared_nodes.append(node)
        if node not in parent_colors:
            errors.append(f"change node {node!r} is absent from the parent")
            continue
        if parent_colors[node] != old_color:
            errors.append(
                f"change {node!r} old_color does not match the parent"
            )
        if old_color == new_color:
            errors.append(
                f"change {node!r} must use different old and new colors"
            )
        if candidate_colors.get(node) != new_color:
            errors.append(
                f"change {node!r} new_color does not match the candidate"
            )
    if len(declared_nodes) != len(set(declared_nodes)):
        errors.append("changes must not contain duplicate nodes")
    actual_changed_nodes = {
        node
        for node in parent_colors
        if candidate_colors.get(node) != parent_colors[node]
    }
    if set(declared_nodes) != actual_changed_nodes:
        errors.append(
            "changes must list exactly every node whose color differs from the parent"
        )
    return ValidationReport(
        is_syntactically_valid=not errors,
        errors=errors,
    )


def validate_color_assignment(
    problem: GraphColoringProblem, colors: dict[str, int] | None
) -> ValidationReport:
    errors: list[str] = []
    if not isinstance(colors, dict):
        return ValidationReport(is_syntactically_valid=False, errors=["malformed JSON color assignment"])
    expected = set(problem.nodes)
    actual = set(colors)
    if actual != expected:
        errors.append(
            f"node coverage mismatch: expected {sorted(expected)}, "
            f"got {sorted(actual, key=str)}"
        )
    for node_id, color in colors.items():
        if type(color) is not int:
            errors.append(f"{node_id} color is not an integer")
        elif color < 0 or color >= problem.color_count:
            errors.append(f"{node_id} color {color} outside range")
    return ValidationReport(is_syntactically_valid=not errors, errors=errors)


def verify_color_assignment(
    problem: GraphColoringProblem, colors: dict[str, int] | None
) -> VerificationResult:
    validation = validate_color_assignment(problem, colors)
    if not validation.is_syntactically_valid:
        return VerificationResult(
            is_semantically_correct=False,
            score=0.0,
            feedback_details={"validation_errors": validation.errors},
        )
    assert colors is not None  # narrowed by deterministic validation above
    conflicts = [
        (source, target)
        for source, target in problem.edges
        if colors.get(source) == colors.get(target)
    ]
    satisfied = len(problem.edges) - len(conflicts)
    score = 1.0 if not problem.edges else satisfied / len(problem.edges)
    return VerificationResult(
        is_semantically_correct=not conflicts,
        score=score,
        feedback_details={"conflicts": conflicts, "edge_count": len(problem.edges)},
    )


def score_graph_coloring_response(
    problem: GraphColoringProblem,
    raw_response: str,
    *,
    require_collaboration_output: bool = False,
    minimal_output: bool = False,
    strict_json_output: bool = False,
) -> GraphColoringScore:
    candidate = parse_graph_coloring_candidate(
        raw_response,
        problem,
        require_collaboration_output=require_collaboration_output,
        minimal_output=minimal_output,
        strict_json_output=strict_json_output,
    )
    colors = candidate.get("colors") if candidate is not None else None
    validation = validate_color_assignment(problem, colors)
    verification = (
        verify_color_assignment(problem, colors)
        if validation.is_syntactically_valid
        else VerificationResult(
            is_semantically_correct=False,
            score=0.0,
            feedback_details={"validation_errors": validation.errors},
        )
    )
    return GraphColoringScore(colors=colors, validation_report=validation, verification_result=verification)
