from __future__ import annotations

import json

import pytest

from evo_blackboard.agents.local_model import default_gpqa_manifest
from evo_blackboard.baselines.solo import run_solo_baseline
from evo_blackboard.benchmarks.graph_coloring import GraphColoringProblem
from evo_blackboard.genomes.contracts import (
    CandidateSolution,
    RunTrace,
    TraceEvent,
)
from evo_blackboard.genomes.topology import static_topology
from evo_blackboard.metrics.comparison import (
    aggregate_study_comparisons,
    build_condition_comparison,
    paired_exact_mcnemar_p_value,
)


def _problem(problem_id: str) -> GraphColoringProblem:
    return GraphColoringProblem(
        problem_id=problem_id,
        nodes=["node_a", "node_b"],
        edges=[("node_a", "node_b")],
        color_count=2,
        token_budget=1000,
        max_steps=2,
        split_label="held_out",
        generator_seed=17,
    )


def _trace(
    problem_id: str,
    *,
    correct: bool,
    partial_score: float,
    tokens: int,
    execution_time_ms: float,
) -> RunTrace:
    problem = _problem(problem_id)
    return RunTrace(
        run_id=f"run_{problem_id}",
        seed=17,
        genome=static_topology("chain", node_count=1, seed=17),
        problem=problem.to_problem_specification(),
        token_usage={"total": tokens, "budget_compliant": 1, "budget_overruns": 0},
        execution_time_ms=execution_time_ms,
        events=[
            TraceEvent(
                event_id=f"verify_{problem_id}",
                step=0,
                event_type="verification_completed",
                payload={
                    "record_id": f"record_{problem_id}",
                    "verification_result": {
                        "is_semantically_correct": correct,
                        "score": partial_score,
                        "feedback_details": {},
                    },
                },
            )
        ],
        final_candidate=(
            CandidateSolution(
                solution_id=f"solution_{problem_id}",
                problem_id=problem_id,
                final_output={"colors": {"node_a": 0, "node_b": 1}},
                provenance_records=[f"record_{problem_id}"],
            )
            if correct
            else None
        ),
    )


def _solo(
    problem_id: str,
    *,
    correct: bool,
    score: float,
    tokens: int,
    execution_time_ms: float,
) -> dict[str, object]:
    return {
        "comparable": True,
        "reason": "comparable",
        "final_correct": correct,
        "final_score": score,
        "token_used": tokens,
        "execution_time_ms": execution_time_ms,
        "over_budget": False,
        "comparison_details": {
            "derived_comparable": True,
            "reasons": [],
            "baseline_problem_id": problem_id,
        },
    }


def test_solo_baseline_stops_on_first_verified_answer_and_records_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock_values = iter([0.0, 0.010, 0.030, 0.040])
    monkeypatch.setattr(
        "evo_blackboard.baselines.solo.perf_counter",
        lambda: next(clock_values),
    )
    result = run_solo_baseline(
        problem=_problem("gc_solo_timing"),
        manifest=default_gpqa_manifest(seed=17),
        token_budget=1000,
        completion_fn=lambda _prompt: json.dumps(
            {"colors": {"node_a": 0, "node_b": 1}}
        ),
    )

    assert result.final_correct is True
    assert result.final_score == 1.0
    assert result.attempts == 1
    assert result.termination_reason == "verified_correct"
    assert result.prompt_tokens + result.completion_tokens == result.token_used
    assert result.model_generation_time_ms == pytest.approx(20.0)
    assert result.execution_time_ms == pytest.approx(40.0)
    assert result.coordination_time_ms == pytest.approx(20.0)
    assert result.attempt_records[0]["duration_ms"] == pytest.approx(20.0)


def test_solo_baseline_emits_lightweight_attempt_progress() -> None:
    progress: list[dict[str, object]] = []
    result = run_solo_baseline(
        problem=_problem("gc_solo_progress"),
        manifest=default_gpqa_manifest(seed=18),
        token_budget=1000,
        completion_fn=lambda _prompt: json.dumps(
            {"colors": {"node_a": 0, "node_b": 1}}
        ),
        progress_callback=progress.append,
    )

    assert result.final_correct is True
    assert len(progress) == 1
    assert progress[0]["problem_id"] == "gc_solo_progress"
    assert progress[0]["attempts_completed"] == 1
    assert progress[0]["tokens_used"] == result.token_used
    assert progress[0]["token_budget"] == 1000
    assert "raw_completion" not in progress[0]
    assert "verification_result" not in progress[0]


def test_condition_comparison_reports_paired_effects_on_separate_scales() -> None:
    traces = [
        _trace("held_1", correct=True, partial_score=1.0, tokens=100, execution_time_ms=40.0),
        _trace("held_2", correct=False, partial_score=0.75, tokens=80, execution_time_ms=20.0),
    ]
    solo = [
        _solo("held_1", correct=False, score=0.5, tokens=90, execution_time_ms=30.0),
        _solo("held_2", correct=True, score=1.0, tokens=80, execution_time_ms=25.0),
    ]

    comparison = build_condition_comparison(
        traces,
        solo,
        replicate_id="replicate_a",
    )

    assert comparison["comparable"] is True
    assert comparison["exact_accuracy"] == {
        "paired_problem_count": 2,
        "evolved": 0.5,
        "solo": 0.5,
        "delta": 0.0,
    }
    assert comparison["partial_score"]["evolved"] == pytest.approx(0.875)
    assert comparison["partial_score"]["solo"] == pytest.approx(0.75)
    assert comparison["partial_score"]["delta"] == pytest.approx(0.125)
    assert comparison["actual_tokens"]["evolved_total"] == 180
    assert comparison["actual_tokens"]["solo_total"] == 170
    assert comparison["actual_tokens"]["total_delta"] == 10
    assert comparison["actual_tokens"]["mean_delta"] == 5
    assert comparison["execution_time_ms"]["total_delta"] == pytest.approx(5.0)
    assert comparison["execution_time_ms"]["mean_delta"] == pytest.approx(2.5)
    assert comparison["paired_outcomes"] == {
        "both_correct": 0,
        "evolved_only_correct": 1,
        "solo_only_correct": 1,
        "both_incorrect": 0,
        "discordant": 2,
    }
    assert comparison["mcnemar_exact_p_value"] == 1.0
    assert comparison["rows"][0]["accuracy_delta"] == 1
    assert comparison["rows"][1]["accuracy_delta"] == -1


def test_condition_comparison_detects_alignment_and_budget_failures() -> None:
    trace = _trace(
        "held_1",
        correct=True,
        partial_score=1.0,
        tokens=100,
        execution_time_ms=40.0,
    ).model_copy(update={"token_budget_exceeded": True})
    solo = _solo(
        "different_problem",
        correct=True,
        score=1.0,
        tokens=100,
        execution_time_ms=30.0,
    )

    comparison = build_condition_comparison([trace], [solo])

    assert comparison["comparable"] is False
    assert comparison["comparable_problem_count"] == 0
    reasons = " ".join(comparison["comparability_reasons"])
    assert "problem alignment mismatch" in reasons
    assert "exceeded its token budget" in reasons

    with pytest.raises(ValueError, match="same number"):
        build_condition_comparison([trace], [])


def test_replicate_cluster_bootstrap_is_deterministic() -> None:
    first = build_condition_comparison(
        [
            _trace("a1", correct=True, partial_score=1.0, tokens=110, execution_time_ms=15.0),
            _trace("a2", correct=True, partial_score=1.0, tokens=110, execution_time_ms=15.0),
        ],
        [
            _solo("a1", correct=False, score=0.8, tokens=100, execution_time_ms=10.0),
            _solo("a2", correct=False, score=0.8, tokens=100, execution_time_ms=10.0),
        ],
        replicate_id="replicate_positive",
    )
    second = build_condition_comparison(
        [
            _trace("b1", correct=False, partial_score=0.8, tokens=90, execution_time_ms=5.0),
            _trace("b2", correct=False, partial_score=0.8, tokens=90, execution_time_ms=5.0),
        ],
        [
            _solo("b1", correct=True, score=1.0, tokens=100, execution_time_ms=10.0),
            _solo("b2", correct=True, score=1.0, tokens=100, execution_time_ms=10.0),
        ],
        replicate_id="replicate_negative",
    )

    aggregate = aggregate_study_comparisons(
        [first, second],
        bootstrap_seed=23,
        bootstrap_samples=200,
        confidence_level=0.95,
    )
    repeated = aggregate_study_comparisons(
        [first, second],
        bootstrap_seed=23,
        bootstrap_samples=200,
        confidence_level=0.95,
    )

    assert aggregate == repeated
    assert aggregate["replicate_count"] == 2
    assert aggregate["exact_accuracy"]["delta"] == 0.0
    accuracy_ci = aggregate["bootstrap"]["accuracy_delta"]
    assert accuracy_ci["cluster_count"] == 2
    assert accuracy_ci["estimate"] == 0.0
    assert accuracy_ci["lower"] <= 0.0 <= accuracy_ci["upper"]
    assert aggregate["bootstrap"]["actual_token_delta"]["estimate"] == 0.0
    assert aggregate["bootstrap"]["execution_time_ms_delta"]["estimate"] == 0.0
    assert paired_exact_mcnemar_p_value(3, 0) == 0.25
    assert paired_exact_mcnemar_p_value(0, 0) == 1.0
