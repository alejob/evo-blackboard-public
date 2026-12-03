from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Literal

from evo_blackboard.agents.local_model import (
    CompletionClient,
    FixedWorker,
    estimate_prompt_tokens_for_budget,
    estimate_tokens,
    render_fixed_worker_prompt,
)
from evo_blackboard.benchmarks.gpqa import GPQAQuestion, score_gpqa_response
from evo_blackboard.benchmarks.graph_coloring import (
    GraphColoringScore,
    GraphColoringProblem,
    graph_coloring_agent_action_schema,
    graph_coloring_structured_output_schema,
    parse_graph_coloring_agent_action,
    score_graph_coloring_response,
    validate_color_assignment,
    verify_color_assignment,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION,
    GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION,
    GRAPH_COLORING_TASK_PROMPT_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION,
)
from evo_blackboard.benchmarks.rendering import render_benchmark_prompt
from evo_blackboard.genomes.contracts import WorkerManifest
from evo_blackboard.orchestration.concurrency import RequestConcurrencyLimiter
from evo_blackboard.orchestration.retry import (
    RETRY_POLICY_VERSION,
    invoke_worker_call,
)


@dataclass(frozen=True)
class SoloBaselineResult:
    comparable: bool
    reason: str
    token_budget: int
    token_used: int
    attempts: int
    final_score: float
    raw_completions: list[str]
    token_count_source: Literal["provider", "estimated"] = "estimated"
    attempt_records: list[dict] = field(default_factory=list)
    over_budget: bool = False
    comparison_details: dict = field(default_factory=dict)
    final_correct: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    execution_time_ms: float = 0.0
    model_generation_time_ms: float = 0.0
    coordination_time_ms: float = 0.0
    termination_reason: Literal[
        "verified_correct",
        "token_budget_exhausted",
        "insufficient_budget_for_prompt",
        "token_budget_overrun",
    ] = "token_budget_exhausted"
    baseline_protocol_version: str = "solo_self_correction_v1"


@dataclass(frozen=True)
class BaselineComparison:
    comparable: bool
    reasons: list[str]
    manifest_mismatches: list[str]


PARITY_FIELDS = (
    "backend",
    "model_tag",
    "temperature",
    "top_p",
    "concurrency_limit",
    "prompt_version",
    "prompt_content_hash",
    "parser_version",
    "verifier_version",
    "seed",
    "endpoint",
    "timeout",
    "num_predict",
    "num_ctx",
    "max_call_attempts",
    "retry_backoff_seconds",
    "structured_output_policy",
    "api_key_env",
    "reasoning_effort",
)

SOLO_BASELINE_PROTOCOL_VERSION = "solo_self_correction_v1"
SOLO_TYPED_SELF_CORRECTION_PROTOCOL_VERSION = "solo_typed_self_correction_v2"


def _solo_self_correction_context(prior_attempt: str) -> str:
    template_path = (
        Path(__file__).resolve().parents[1]
        / "agents"
        / "prompts"
        / f"{SOLO_BASELINE_PROTOCOL_VERSION}.txt"
    )
    template = template_path.read_text(encoding="utf-8").rstrip()
    return template.format(prior_attempt=prior_attempt)


def compare_baseline_conditions(
    evolved: WorkerManifest,
    baseline: WorkerManifest,
    *,
    evolved_token_budget: int,
    baseline_token_budget: int,
    evolved_split_ids: list[str],
    baseline_split_ids: list[str],
    evolved_prompt_identity: str,
    baseline_prompt_identity: str,
) -> BaselineComparison:
    mismatches = [
        field_name
        for field_name in PARITY_FIELDS
        if getattr(evolved, field_name) != getattr(baseline, field_name)
    ]
    reasons = [f"worker manifest mismatch: {field_name}" for field_name in mismatches]
    if evolved_token_budget != baseline_token_budget:
        reasons.append(
            f"token budget mismatch: evolved={evolved_token_budget}, baseline={baseline_token_budget}"
        )
    if evolved_split_ids != baseline_split_ids:
        reasons.append("benchmark split IDs differ")
    if evolved_prompt_identity != baseline_prompt_identity:
        reasons.append("rendered prompt identity differs")
    return BaselineComparison(
        comparable=not reasons,
        reasons=reasons,
        manifest_mismatches=mismatches,
    )


def assert_manifest_parity(
    evolved: WorkerManifest,
    baseline: WorkerManifest,
    *,
    token_budget_match: bool,
) -> None:
    """Legacy assertion retained for callers; experiment runners use concrete comparisons."""

    mismatches = [field_name for field_name in PARITY_FIELDS if getattr(evolved, field_name) != getattr(baseline, field_name)]
    if mismatches or not token_budget_match:
        raise ValueError(f"baseline is not comparable; mismatches={mismatches}, token_budget_match={token_budget_match}")


def run_solo_baseline(
    *,
    problem: GPQAQuestion | GraphColoringProblem,
    manifest: WorkerManifest,
    token_budget: int,
    completion_fn: Callable[[str], str] | None = None,
    client: CompletionClient | None = None,
    budget_prompt_estimator: Literal[
        "legacy_whitespace",
        "conservative_bytes_v1",
    ] = "legacy_whitespace",
    request_limiter: RequestConcurrencyLimiter | None = None,
    progress_callback: Callable[[dict[str, object]], None] | None = None,
    graph_coloring_task_prompt_version: str = GRAPH_COLORING_TASK_PROMPT_VERSION,
    graph_coloring_additional_instructions: str = "",
    graph_coloring_temporary_regression_conflict_limit: int = 0,
    graph_coloring_agent_action_max_moves: int | None = None,
) -> SoloBaselineResult:
    if token_budget < 0:
        raise ValueError("token_budget cannot be negative")
    if budget_prompt_estimator not in {
        "legacy_whitespace",
        "conservative_bytes_v1",
    }:
        raise ValueError(
            f"unsupported budget prompt estimator: {budget_prompt_estimator!r}"
        )
    if (
        request_limiter is not None
        and request_limiter.limit != manifest.concurrency_limit
    ):
        raise ValueError(
            "request limiter must match the recorded manifest concurrency_limit"
        )
    baseline_start = perf_counter()
    worker = FixedWorker(manifest, completion_fn=completion_fn, client=client)
    active_request_limiter = request_limiter or RequestConcurrencyLimiter(
        manifest.concurrency_limit
    )
    raw: list[str] = []
    used = 0
    prompt_tokens = 0
    completion_tokens = 0
    best_score = 0.0
    final_correct = False
    attempts = 0
    attempt_records: list[dict] = []
    over_budget = False
    model_generation_time_ms = 0.0
    termination_reason: Literal[
        "verified_correct",
        "token_budget_exhausted",
        "insufficient_budget_for_prompt",
        "token_budget_overrun",
    ] = "token_budget_exhausted"
    all_token_counts_from_provider = True
    typed_self_feedback: dict | None = None
    typed_self_correction = (
        isinstance(problem, GraphColoringProblem)
        and manifest.structured_output_policy != "none"
    )
    minimal_graph_coloring_output = (
        graph_coloring_task_prompt_version
        in {
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
        }
    )
    strict_collaboration_graph_coloring_output = (
        graph_coloring_task_prompt_version
        == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION
    )
    v11_agent_output = graph_coloring_task_prompt_version in {
        GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION,
        GRAPH_COLORING_AGENT_ORGANIZED_V11B_PROMPT_VERSION,
        GRAPH_COLORING_AGENT_ORGANIZED_V11C_PROMPT_VERSION,
        GRAPH_COLORING_AGENT_ORGANIZED_V11D_PROMPT_VERSION,
    }
    v11_max_moves = (
        min(graph_coloring_agent_action_max_moves, len(problem.nodes))
        if (
            isinstance(problem, GraphColoringProblem)
            and graph_coloring_agent_action_max_moves is not None
        )
        else len(problem.nodes)
        if isinstance(problem, GraphColoringProblem)
        else None
    )
    while used < token_budget:
        task_prompt = render_benchmark_prompt(
            problem,
            graph_coloring_prompt_version=graph_coloring_task_prompt_version,
            graph_coloring_additional_instructions=(
                graph_coloring_additional_instructions
            ),
            graph_coloring_self_validation_feedback=typed_self_feedback,
            graph_coloring_proposal_mode=(
                "full_colors" if minimal_graph_coloring_output else None
            ),
            graph_coloring_temporary_regression_conflict_limit=(
                graph_coloring_temporary_regression_conflict_limit
            ),
            graph_coloring_agent_action_max_moves=v11_max_moves,
        )
        if raw and not typed_self_correction:
            task_prompt += "\n\n" + _solo_self_correction_context(raw[-1])
        prompt = render_fixed_worker_prompt(
            task_prompt,
            prompt_version=manifest.prompt_version,
            node_id="worker_001",
            step=attempts,
        )
        remaining = token_budget - used
        estimated_prompt_tokens = (
            estimate_tokens(prompt)
            if budget_prompt_estimator == "legacy_whitespace"
            else estimate_prompt_tokens_for_budget(prompt)
        )
        if estimated_prompt_tokens >= remaining:
            termination_reason = "insufficient_budget_for_prompt"
            break
        outcome = invoke_worker_call(
            worker,
            node_id="worker_001",
            prompt=prompt,
            max_completion_tokens=max(1, remaining - estimated_prompt_tokens),
            request_limiter=active_request_limiter,
            response_format=(
                graph_coloring_agent_action_schema(
                    problem,
                    max_moves=v11_max_moves or len(problem.nodes),
                )
                if (
                    isinstance(problem, GraphColoringProblem)
                    and v11_agent_output
                )
                else graph_coloring_structured_output_schema(
                    problem,
                    mode="full_colors",
                    minimal_output=minimal_graph_coloring_output,
                )
                if (
                    isinstance(problem, GraphColoringProblem)
                    and manifest.structured_output_policy != "none"
                )
                else None
            ),
            clock=perf_counter,
        )
        if outcome.error is not None:
            raise outcome.error
        report = outcome.report
        if report is None:  # pragma: no cover - guarded by retry outcome contract
            raise RuntimeError("solo worker outcome contained neither report nor error")
        duration_ms = outcome.duration_ms
        queue_wait_ms = outcome.queue_wait_ms
        model_generation_time_ms += duration_ms
        attempts += 1
        raw.append(report.raw_response)
        attempt_tokens = report.prompt_tokens + report.completion_tokens
        prompt_tokens += report.prompt_tokens
        completion_tokens += report.completion_tokens
        used += attempt_tokens
        all_token_counts_from_provider = all_token_counts_from_provider and report.token_count_source == "provider"
        if isinstance(problem, GPQAQuestion):
            scored = score_gpqa_response(problem, report.raw_response)
        elif v11_agent_output:
            parsed_action, action_validation = parse_graph_coloring_agent_action(
                report.raw_response,
                problem,
                max_moves=v11_max_moves or len(problem.nodes),
            )
            colors = (
                parsed_action.colors
                if parsed_action is not None
                and parsed_action.action_kind == "restart"
                and parsed_action.coordination.parent_record_id is None
                else None
            )
            validation = (
                validate_color_assignment(problem, colors)
                if action_validation.is_syntactically_valid
                else action_validation
            )
            verification = (
                verify_color_assignment(problem, colors)
                if validation.is_syntactically_valid
                else verify_color_assignment(problem, None)
            )
            scored = GraphColoringScore(
                colors=colors,
                validation_report=validation,
                verification_result=verification,
            )
        else:
            scored = score_graph_coloring_response(
                problem,
                report.raw_response,
                require_collaboration_output=(
                    graph_coloring_task_prompt_version
                    == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION
                    or strict_collaboration_graph_coloring_output
                ),
                minimal_output=minimal_graph_coloring_output,
                strict_json_output=(
                    minimal_graph_coloring_output
                    or strict_collaboration_graph_coloring_output
                ),
            )
        artifact = (
            {"answer": scored.answer}
            if isinstance(problem, GPQAQuestion)
            else {"colors": scored.colors}
        )
        if typed_self_correction:
            validation_payload = scored.validation_report.model_dump(
                mode="json"
            )
            verification_payload = scored.verification_result.model_dump(
                mode="json"
            )
            try:
                json.loads(report.raw_response.strip())
                malformed_json = False
            except (ValueError, TypeError, RecursionError):
                malformed_json = True
            typed_self_feedback = {
                "error_code": (
                    None
                    if scored.validation_report.is_syntactically_valid
                    else (
                        "MALFORMED_JSON"
                        if malformed_json
                        else "INVALID_OUTPUT_SCHEMA"
                    )
                ),
                "validation": validation_payload,
                "verification": verification_payload,
                "parsed_artifact": artifact,
            }
        attempt_over_budget = used > token_budget
        over_budget = over_budget or attempt_over_budget
        attempt_records.append(
            {
                "attempt": attempts,
                "rendered_prompt": report.rendered_prompt,
                "raw_completion": report.raw_response,
                "parsed_artifact": artifact,
                "validation_report": scored.validation_report.model_dump(mode="json"),
                "verification_result": scored.verification_result.model_dump(mode="json"),
                "prompt_tokens": report.prompt_tokens,
                "completion_tokens": report.completion_tokens,
                "total_tokens": attempt_tokens,
                "cumulative_tokens": used,
                "token_count_source": report.token_count_source,
                "provider_token_usage": report.provider_token_usage,
                "provider_call_attempts": outcome.attempt_count,
                "retry_count": max(0, outcome.attempt_count - 1),
                "retry_policy_version": RETRY_POLICY_VERSION,
                "retry_failures": [
                    {
                        "attempt": failure.attempt,
                        "error_type": type(failure.error).__name__,
                        "duration_ms": failure.duration_ms,
                        "queue_wait_ms": failure.queue_wait_ms,
                        "backoff_ms": failure.backoff_ms,
                    }
                    for failure in outcome.failed_attempts
                ],
                "duration_ms": duration_ms,
                "queue_wait_ms": queue_wait_ms,
                "over_budget": attempt_over_budget,
            }
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "problem_id": problem.problem_id,
                    "attempts_completed": attempts,
                    "tokens_used": used,
                    "token_budget": token_budget,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "provider_call_attempts": outcome.attempt_count,
                    "retry_count": max(0, outcome.attempt_count - 1),
                    "elapsed_ms": (perf_counter() - baseline_start) * 1000.0,
                }
            )
        if attempt_over_budget:
            termination_reason = "token_budget_overrun"
            break
        score = scored.verification_result.score
        best_score = max(best_score, score)
        if scored.verification_result.is_semantically_correct and score >= 1.0:
            final_correct = True
            termination_reason = "verified_correct"
            break
    execution_time_ms = (perf_counter() - baseline_start) * 1000.0
    coordination_time_ms = max(0.0, execution_time_ms - model_generation_time_ms)
    return SoloBaselineResult(
        comparable=not over_budget,
        reason="within target budget" if not over_budget else "baseline completion exceeded target budget",
        token_budget=token_budget,
        token_used=used,
        attempts=attempts,
        final_score=best_score,
        raw_completions=raw,
        token_count_source=(
            "provider"
            if all_token_counts_from_provider and (used > 0 or completion_fn is None)
            else "estimated"
        ),
        attempt_records=attempt_records,
        over_budget=over_budget,
        final_correct=final_correct,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        execution_time_ms=execution_time_ms,
        model_generation_time_ms=model_generation_time_ms,
        coordination_time_ms=coordination_time_ms,
        termination_reason=termination_reason,
        baseline_protocol_version=(
            SOLO_TYPED_SELF_CORRECTION_PROTOCOL_VERSION
            if typed_self_correction
            else SOLO_BASELINE_PROTOCOL_VERSION
        ),
    )
