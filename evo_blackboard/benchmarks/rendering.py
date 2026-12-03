from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from evo_blackboard.agents.local_model import prompt_content_hash
from evo_blackboard.benchmarks.gpqa import (
    GPQA_TASK_PROMPT_VERSION,
    GPQAQuestion,
    render_gpqa_prompt,
)
from evo_blackboard.benchmarks.graph_coloring import (
    GraphColoringProblem,
    render_graph_coloring_prompt,
)
from evo_blackboard.benchmarks.open_ended import (
    TYPE2_PROMPT_VERSION,
    render_type2_prompt,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_TASK_PROMPT_VERSION,
    benchmark_task_prompt_content_hash,
    benchmark_task_prompt_condition_hash,
)
from evo_blackboard.genomes.contracts import Type2Problem


@dataclass(frozen=True)
class BenchmarkPromptIdentity:
    version: str
    content_hash: str


def benchmark_prompt_identity(
    problem: GPQAQuestion | GraphColoringProblem | Type2Problem,
    *,
    type2_prompt_version: str = TYPE2_PROMPT_VERSION,
    graph_coloring_prompt_version: str = GRAPH_COLORING_TASK_PROMPT_VERSION,
    graph_coloring_additional_instructions: str = "",
) -> BenchmarkPromptIdentity:
    """Return the audited task-prompt identity for a supported benchmark."""

    if isinstance(problem, GPQAQuestion):
        version = GPQA_TASK_PROMPT_VERSION
        content_hash = benchmark_task_prompt_content_hash(version)
    elif isinstance(problem, GraphColoringProblem):
        version = graph_coloring_prompt_version
        content_hash = (
            benchmark_task_prompt_content_hash(version)
            if (
                version == GRAPH_COLORING_TASK_PROMPT_VERSION
                and not graph_coloring_additional_instructions
            )
            else benchmark_task_prompt_condition_hash(
                version,
                additional_instructions=(
                    graph_coloring_additional_instructions
                ),
            )
        )
    elif isinstance(problem, Type2Problem):
        version = type2_prompt_version
        content_hash = prompt_content_hash(version)
    else:
        raise TypeError(
            f"unsupported benchmark type {type(problem).__name__}; "
            "register an explicit task prompt renderer before execution"
        )
    return BenchmarkPromptIdentity(version=version, content_hash=content_hash)


def render_benchmark_prompt(
    problem: GPQAQuestion | GraphColoringProblem | Type2Problem,
    visible_records: list[dict[str, Any]] | None = None,
    *,
    node_id: str | None = None,
    phase: str | None = None,
    step: int | None = None,
    type2_prompt_version: str = TYPE2_PROMPT_VERSION,
    graph_coloring_prompt_version: str = GRAPH_COLORING_TASK_PROMPT_VERSION,
    graph_coloring_additional_instructions: str = "",
    graph_coloring_self_validation_feedback: dict[str, Any] | None = None,
    graph_coloring_proposal_mode: Literal["full_colors", "moves"] | None = None,
    graph_coloring_search_stage: str = "initial",
    graph_coloring_move_min: int = 1,
    graph_coloring_move_max: int | None = None,
    graph_coloring_institutional_strategy: dict[str, Any] | None = None,
    graph_coloring_restart_min_hamming_distance: int = 0,
    graph_coloring_temporary_regression_conflict_limit: int = 0,
    graph_coloring_agent_action_max_moves: int | None = None,
) -> str:
    """Render the explicit human-readable task brief for any supported benchmark.

    This deliberately uses visible type branches instead of a permissive
    fallback. A new benchmark cannot run until its task instructions are
    explicitly registered here.
    """

    if isinstance(problem, GPQAQuestion):
        return render_gpqa_prompt(problem, visible_records)
    if isinstance(problem, GraphColoringProblem):
        return render_graph_coloring_prompt(
            problem,
            visible_records,
            prompt_version=graph_coloring_prompt_version,
            additional_instructions=graph_coloring_additional_instructions,
            self_validation_feedback=(
                graph_coloring_self_validation_feedback
            ),
            proposal_mode=graph_coloring_proposal_mode,
            search_stage=graph_coloring_search_stage,
            move_min=graph_coloring_move_min,
            move_max=graph_coloring_move_max,
            institutional_strategy=(
                graph_coloring_institutional_strategy
            ),
            restart_min_hamming_distance=(
                graph_coloring_restart_min_hamming_distance
            ),
            temporary_regression_conflict_limit=(
                graph_coloring_temporary_regression_conflict_limit
            ),
            agent_action_max_moves=graph_coloring_agent_action_max_moves,
        )
    if isinstance(problem, Type2Problem):
        missing = [
            name
            for name, value in (("node_id", node_id), ("phase", phase), ("step", step))
            if value is None
        ]
        if missing:
            raise ValueError(
                "Type 2 prompt rendering requires " + ", ".join(missing)
            )
        return render_type2_prompt(
            problem,
            visible_records,
            node_id=node_id,
            phase=phase,
            step=step,
            prompt_version=type2_prompt_version,
        )
    raise TypeError(
        f"unsupported benchmark type {type(problem).__name__}; "
        "register an explicit task prompt renderer before execution"
    )
