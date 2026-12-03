from __future__ import annotations

from collections.abc import Callable
from typing import Any

from evo_blackboard.agents.local_model import DEFAULT_GPQA_WORKER_MODEL, default_gpqa_manifest
from evo_blackboard.benchmarks.gpqa import GPQAQuestion, deterministic_split, load_smoke_gpqa, score_gpqa_response


def run_gpqa_smoke(
    questions: list[GPQAQuestion] | None = None,
    *,
    completion_fn: Callable[[str], str] | None = None,
    seed: int = 20260624,
) -> dict[str, Any]:
    items = questions or load_smoke_gpqa()
    evolution, held_out = deterministic_split(items, seed=seed, held_out_fraction=0.5)
    manifest = default_gpqa_manifest(seed=seed, run_id=f"gpqa_smoke_{seed}")
    fn = completion_fn or (lambda prompt: "A")
    held_scores = []
    parsed_answers: dict[str, str | None] = {}
    validation_reports: dict[str, dict[str, Any]] = {}
    verification_results: dict[str, dict[str, Any]] = {}
    for question in held_out:
        raw = fn(question.question)
        scored = score_gpqa_response(question, raw)
        held_scores.append(scored.verification_result.score)
        parsed_answers[question.problem_id] = scored.answer
        validation_reports[question.problem_id] = scored.validation_report.model_dump(mode="json")
        verification_results[question.problem_id] = scored.verification_result.model_dump(mode="json")
    return {
        "run_id": manifest.run_id,
        "worker_model_name": DEFAULT_GPQA_WORKER_MODEL,
        "worker_manifest": manifest.model_dump(mode="json"),
        "benchmark_family": "gpqa",
        "seed": seed,
        "evolution_problem_ids": [item.problem_id for item in evolution],
        "held_out_problem_ids": [item.problem_id for item in held_out],
        "parsed_answers": parsed_answers,
        "validation_reports": validation_reports,
        "verification_results": verification_results,
        "held_out_accuracy": sum(1.0 for score in held_scores if score == 1.0) / len(held_scores) if held_scores else 0.0,
    }

