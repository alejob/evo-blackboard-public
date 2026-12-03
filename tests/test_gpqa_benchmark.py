from evo_blackboard.agents.local_model import DEFAULT_GPQA_WORKER_MODEL
from evo_blackboard.benchmarks.gpqa import (
    deterministic_split,
    extract_gpqa_answer,
    load_smoke_gpqa,
    render_gpqa_prompt,
    score_gpqa_response,
)
from evo_blackboard.experiments.run_gpqa_smoke import run_gpqa_smoke


def test_smoke_gpqa_questions_are_valid_problem_specs() -> None:
    questions = load_smoke_gpqa()

    assert len(questions) >= 3
    for question in questions:
        spec = question.to_problem_specification()
        assert spec.family == "gpqa"
        assert set(spec.raw_input["choices"]) == {"A", "B", "C", "D"}


def test_gpqa_split_is_deterministic_and_disjoint() -> None:
    questions = load_smoke_gpqa()

    first = deterministic_split(questions, seed=123, held_out_fraction=0.34)
    second = deterministic_split(questions, seed=123, held_out_fraction=0.34)

    assert first == second
    evolution, held_out = first
    assert {item.problem_id for item in evolution}.isdisjoint(
        {item.problem_id for item in held_out}
    )


def test_gpqa_prompt_and_answer_parser() -> None:
    question = load_smoke_gpqa()[0]
    prompt = render_gpqa_prompt(question)

    assert "Return only one uppercase letter" in prompt
    assert extract_gpqa_answer("The answer is A.") == "A"
    assert extract_gpqa_answer("(c)") == "C"
    assert extract_gpqa_answer("not sure") is None


def test_gpqa_scoring_is_deterministic() -> None:
    question = load_smoke_gpqa()[0]

    first = score_gpqa_response(question, "A")
    second = score_gpqa_response(question, "A")
    wrong = score_gpqa_response(question, "B")

    assert first == second
    assert first.is_correct is True
    assert first.verification_result.score == 1.0
    assert wrong.is_correct is False
    assert wrong.verification_result.score == 0.0


def test_gpqa_runner_defaults_to_requested_gemma3_worker() -> None:
    questions = load_smoke_gpqa()

    def always_correct(prompt: str) -> str:
        return "A" if "time-of-flight" in prompt else "C"

    summary = run_gpqa_smoke(questions, completion_fn=always_correct, seed=20260622)

    assert summary["worker_model_name"] == DEFAULT_GPQA_WORKER_MODEL
    assert summary["benchmark_family"] == "gpqa"
    assert set(summary["evolution_problem_ids"]).isdisjoint(summary["held_out_problem_ids"])
    assert 0.0 <= summary["held_out_accuracy"] <= 1.0
