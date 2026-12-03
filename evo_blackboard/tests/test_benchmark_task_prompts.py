from __future__ import annotations

import re

import pytest

from evo_blackboard.benchmarks.gpqa import (
    GPQA_TASK_PROMPT_VERSION,
    load_smoke_gpqa,
    render_gpqa_prompt,
)
from evo_blackboard.benchmarks.graph_coloring import (
    GRAPH_COLORING_TASK_PROMPT_VERSION,
    GraphColoringProblem,
    render_graph_coloring_prompt,
)
from evo_blackboard.benchmarks.open_ended import (
    TYPE2_PROMPT_VERSION,
    render_type2_prompt,
)
from evo_blackboard.benchmarks.prompting import (
    REQUIRED_TASK_PROMPT_SECTIONS,
    benchmark_task_prompt_content_hash,
    validate_explicit_task_prompt,
)
from evo_blackboard.benchmarks.rendering import (
    benchmark_prompt_identity,
    render_benchmark_prompt,
)
from evo_blackboard.genomes.contracts import Type2Problem


def _graph_problem() -> GraphColoringProblem:
    return GraphColoringProblem(
        problem_id="explicit_graph_task",
        nodes=["private_node_a", "private_node_b", "private_node_c"],
        edges=[("private_node_a", "private_node_b"), ("private_node_b", "private_node_c")],
        color_count=3,
        generator_seed=17,
    )


def _assert_explicit_contract(prompt: str) -> None:
    positions = [prompt.index(section) for section in REQUIRED_TASK_PROMPT_SECTIONS]
    assert positions == sorted(positions)
    validate_explicit_task_prompt(prompt)


def test_graph_prompt_explains_complete_valid_coloring_without_partial_example() -> None:
    problem = _graph_problem()
    prompt = render_graph_coloring_prompt(problem)

    _assert_explicit_contract(prompt)
    assert "every edge connects two nodes with different colors" in prompt
    assert "the color assigned to u must be different from the color assigned to v" in prompt
    assert "Assign exactly one integer color to every node" in prompt
    assert "This is a feasibility task; you do not need to minimize" in prompt
    assert 'exactly like {"colors":{"v1":0}}' not in prompt
    assert all(alias in prompt for alias in ('"v1"', '"v2"', '"v3"'))
    assert all(node_id not in prompt for node_id in problem.nodes)


def test_gpqa_prompt_explains_choice_task_without_answer_key_leakage() -> None:
    question = load_smoke_gpqa()[0]
    prompt = render_gpqa_prompt(question)

    _assert_explicit_contract(prompt)
    assert "Select the single best answer" in prompt
    assert "Select exactly one choice" in prompt
    assert "correct_answer" not in prompt
    assert prompt.rstrip().endswith("Include no other text.")


def test_type2_prompt_uses_the_same_explicit_human_task_contract() -> None:
    problem = Type2Problem(
        problem_id="explicit_type2_task",
        statement="Propose a cautious evaluation plan.",
        domain_context="The plan will be reviewed by a human.",
    )
    prompt = render_type2_prompt(
        problem,
        node_id="worker_001",
        phase="independent_generation",
        step=0,
    )

    _assert_explicit_contract(prompt)
    assert "Address the actual problem statement as a human collaborator would" in prompt
    assert "Propose a cautious evaluation plan." in prompt
    assert TYPE2_PROMPT_VERSION == "type2_worker_prompt_v3.0.0"


@pytest.mark.parametrize(
    "prompt",
    [
        "",
        "Objective: solve\nRules: be correct\nProblem instance: x",
        "Objective:\nRules: be correct\nProblem instance: x\nRequired output: y",
        "Rules: be correct\nObjective: solve\nProblem instance: x\nRequired output: y",
    ],
)
def test_task_prompt_contract_rejects_missing_empty_or_reordered_sections(prompt: str) -> None:
    with pytest.raises(ValueError):
        validate_explicit_task_prompt(prompt)


def test_all_current_benchmarks_record_versioned_prompt_identity() -> None:
    graph = _graph_problem()
    gpqa = load_smoke_gpqa()[0]
    type2 = Type2Problem(problem_id="identity_type2", statement="Draft a response.")

    assert graph.to_problem_specification().task_prompt_version == GRAPH_COLORING_TASK_PROMPT_VERSION
    assert gpqa.to_problem_specification().task_prompt_version == GPQA_TASK_PROMPT_VERSION
    assert type2.to_problem_specification().task_prompt_version == TYPE2_PROMPT_VERSION
    for problem in (graph, gpqa, type2):
        identity = benchmark_prompt_identity(problem)
        assert identity.version == problem.to_problem_specification().task_prompt_version
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", identity.content_hash)

    assert benchmark_task_prompt_content_hash(GRAPH_COLORING_TASK_PROMPT_VERSION) == (
        benchmark_prompt_identity(graph).content_hash
    )


def test_unregistered_benchmark_cannot_run_with_an_implicit_fallback_prompt() -> None:
    class UnregisteredBenchmark:
        pass

    with pytest.raises(TypeError, match="register an explicit task prompt renderer"):
        render_benchmark_prompt(UnregisteredBenchmark())  # type: ignore[arg-type]
