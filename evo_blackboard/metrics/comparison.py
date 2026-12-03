from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from evo_blackboard.genomes.contracts import RunTrace


def build_condition_comparison(
    evolved_traces: Sequence[RunTrace],
    solo_results: Sequence[Mapping[str, Any]],
    *,
    replicate_id: str | None = None,
) -> dict[str, Any]:
    """Build one paired evolved-versus-solo comparison.

    Inputs are positional pairs over the same held-out problem order. Deltas are
    always evolved minus solo, so positive accuracy/score deltas favor the
    evolved topology while positive token/time deltas mean that it cost more.
    """

    if len(evolved_traces) != len(solo_results):
        raise ValueError(
            "evolved traces and solo results must contain the same number of aligned problems"
        )

    rows = [
        _comparison_row(
            trace,
            solo_result,
            pair_index=index,
            replicate_id=replicate_id,
        )
        for index, (trace, solo_result) in enumerate(
            zip(evolved_traces, solo_results, strict=True)
        )
    ]
    summary = _summarize_rows(rows)
    return {
        "replicate_id": replicate_id,
        **summary,
        "rows": rows,
    }


def build_trace_condition_comparison(
    left_traces: Sequence[RunTrace],
    right_traces: Sequence[RunTrace],
    *,
    left_condition: str,
    right_condition: str,
    replicate_id: str | None = None,
) -> dict[str, Any]:
    """Compare two traced conditions on the same ordered held-out problems."""

    if not left_condition or not right_condition or left_condition == right_condition:
        raise ValueError("trace comparison condition labels must be distinct and non-empty")
    if len(left_traces) != len(right_traces):
        raise ValueError("traced conditions must contain the same number of aligned problems")
    rows = [
        _trace_comparison_row(
            left,
            right,
            pair_index=index,
            replicate_id=replicate_id,
        )
        for index, (left, right) in enumerate(
            zip(left_traces, right_traces, strict=True)
        )
    ]
    comparable_rows = [row for row in rows if row["comparable"]]
    left_only = sum(
        1 for row in comparable_rows if row["left_correct"] and not row["right_correct"]
    )
    right_only = sum(
        1 for row in comparable_rows if row["right_correct"] and not row["left_correct"]
    )
    both_correct = sum(
        1 for row in comparable_rows if row["left_correct"] and row["right_correct"]
    )
    both_incorrect = sum(
        1 for row in comparable_rows if not row["left_correct"] and not row["right_correct"]
    )
    return {
        "replicate_id": replicate_id,
        "left_condition": left_condition,
        "right_condition": right_condition,
        "delta_direction": "left_minus_right",
        "comparable": bool(rows) and len(comparable_rows) == len(rows),
        "comparability_reasons": _unique(
            f"{row['problem_id']}: {reason}"
            for row in rows
            for reason in row["comparability_reasons"]
        ),
        "problem_count": len(rows),
        "comparable_problem_count": len(comparable_rows),
        "exact_accuracy": _generic_pair_summary(
            comparable_rows,
            "left_correct",
            "right_correct",
        ),
        "partial_score": _generic_pair_summary(
            comparable_rows,
            "left_partial_score",
            "right_partial_score",
        ),
        "actual_tokens": _generic_resource_summary(
            comparable_rows,
            "left_actual_tokens",
            "right_actual_tokens",
        ),
        "execution_time_ms": _generic_resource_summary(
            comparable_rows,
            "left_execution_time_ms",
            "right_execution_time_ms",
        ),
        "paired_outcomes": {
            "both_correct": both_correct,
            "left_only_correct": left_only,
            "right_only_correct": right_only,
            "both_incorrect": both_incorrect,
            "discordant": left_only + right_only,
        },
        "mcnemar_exact_p_value": paired_exact_mcnemar_p_value(left_only, right_only),
        "rows": rows,
    }


def _trace_comparison_row(
    left: RunTrace,
    right: RunTrace,
    *,
    pair_index: int,
    replicate_id: str | None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if left.problem.problem_id != right.problem.problem_id:
        reasons.append(
            "problem alignment mismatch: "
            f"left={left.problem.problem_id}, right={right.problem.problem_id}"
        )
    if left.worker_manifest != right.worker_manifest:
        reasons.append("worker manifests differ")
    if left.requested_token_budget != right.requested_token_budget:
        reasons.append("requested token budgets differ")
    for label, trace in (("left", left), ("right", right)):
        if trace.token_budget_exceeded or int(trace.token_usage.get("budget_overruns", 0)):
            reasons.append(f"{label} trace exceeded its token budget")
        if int(trace.token_usage.get("calls_failed", 0)):
            reasons.append(f"{label} trace contains failed worker calls")
    left_tokens = _nonnegative_int(left.token_usage.get("total"))
    right_tokens = _nonnegative_int(right.token_usage.get("total"))
    if left_tokens is None or right_tokens is None:
        reasons.append("actual token usage is unavailable")
    left_time = _nonnegative_float(left.execution_time_ms)
    right_time = _nonnegative_float(right.execution_time_ms)
    if left_time is None or right_time is None:
        reasons.append("execution time is unavailable")
    left_score = _evolved_partial_score(left)
    right_score = _evolved_partial_score(right)
    reasons = _unique(reasons)
    return {
        "pair_index": pair_index,
        "replicate_id": replicate_id,
        "problem_id": left.problem.problem_id,
        "comparable": not reasons,
        "comparability_reasons": reasons,
        "left_correct": left.final_candidate is not None,
        "right_correct": right.final_candidate is not None,
        "accuracy_delta": int(left.final_candidate is not None)
        - int(right.final_candidate is not None),
        "left_partial_score": left_score,
        "right_partial_score": right_score,
        "partial_score_delta": left_score - right_score,
        "left_actual_tokens": left_tokens,
        "right_actual_tokens": right_tokens,
        "actual_token_delta": (
            left_tokens - right_tokens
            if left_tokens is not None and right_tokens is not None
            else None
        ),
        "left_execution_time_ms": left_time,
        "right_execution_time_ms": right_time,
        "execution_time_ms_delta": (
            left_time - right_time
            if left_time is not None and right_time is not None
            else None
        ),
    }


def _generic_pair_summary(
    rows: Sequence[Mapping[str, Any]],
    left_key: str,
    right_key: str,
) -> dict[str, Any]:
    usable = [
        row
        for row in rows
        if _pair_number(row.get(left_key)) is not None
        and _pair_number(row.get(right_key)) is not None
    ]
    left_values = [float(row[left_key]) for row in usable]
    right_values = [float(row[right_key]) for row in usable]
    left_mean = _mean(left_values) if left_values else None
    right_mean = _mean(right_values) if right_values else None
    return {
        "paired_problem_count": len(usable),
        "left": left_mean,
        "right": right_mean,
        "delta": (
            left_mean - right_mean
            if left_mean is not None and right_mean is not None
            else None
        ),
    }


def _pair_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    return _finite_number(value)


def _generic_resource_summary(
    rows: Sequence[Mapping[str, Any]],
    left_key: str,
    right_key: str,
) -> dict[str, Any]:
    usable = _rows_with_finite_values(rows, left_key, right_key)
    left_values = [float(row[left_key]) for row in usable]
    right_values = [float(row[right_key]) for row in usable]
    left_total = sum(left_values) if left_values else None
    right_total = sum(right_values) if right_values else None
    return {
        "paired_problem_count": len(usable),
        "left_total": left_total,
        "right_total": right_total,
        "total_delta": (
            left_total - right_total
            if left_total is not None and right_total is not None
            else None
        ),
        "left_mean": _mean(left_values) if left_values else None,
        "right_mean": _mean(right_values) if right_values else None,
        "mean_delta": (
            _mean(left_values) - _mean(right_values)
            if left_values and right_values
            else None
        ),
    }


def aggregate_study_comparisons(
    comparisons: Sequence[Mapping[str, Any]],
    *,
    bootstrap_seed: int = 0,
    bootstrap_samples: int = 2000,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Aggregate replicate comparisons with deterministic cluster bootstrap CIs.

    Each input comparison is one bootstrap cluster. Resampling whole comparison
    clusters preserves within-replicate dependence among held-out problems.
    """

    _validate_bootstrap_settings(
        bootstrap_samples=bootstrap_samples,
        confidence_level=confidence_level,
    )
    rows: list[dict[str, Any]] = []
    comparable_replicates = 0
    for comparison_index, comparison in enumerate(comparisons):
        if not isinstance(comparison, Mapping):
            raise TypeError("each study comparison must be a mapping")
        raw_rows = comparison.get("rows")
        if not isinstance(raw_rows, list):
            raise ValueError("each study comparison must contain a rows list")
        if comparison.get("comparable") is True:
            comparable_replicates += 1
        declared_id = comparison.get("replicate_id")
        cluster_id = (
            str(declared_id)
            if declared_id is not None
            else f"replicate_{comparison_index:06d}"
        )
        # The positional suffix keeps separately supplied comparisons as
        # independent clusters even if a caller accidentally reuses a label.
        bootstrap_cluster_id = f"{comparison_index:06d}:{cluster_id}"
        for raw_row in raw_rows:
            if not isinstance(raw_row, Mapping):
                raise ValueError("comparison rows must be mappings")
            row = dict(raw_row)
            row["replicate_id"] = cluster_id
            row["bootstrap_cluster_id"] = bootstrap_cluster_id
            rows.append(row)

    summary = _summarize_rows(rows)
    bootstrap = {
        "method": "cluster_percentile",
        "cluster_unit": "replicate",
        "seed": bootstrap_seed,
        "samples": bootstrap_samples,
        "confidence_level": confidence_level,
        "accuracy_delta": cluster_bootstrap_confidence_interval(
            rows,
            value_key="accuracy_delta",
            cluster_key="bootstrap_cluster_id",
            seed=bootstrap_seed,
            samples=bootstrap_samples,
            confidence_level=confidence_level,
        ),
        "partial_score_delta": cluster_bootstrap_confidence_interval(
            rows,
            value_key="partial_score_delta",
            cluster_key="bootstrap_cluster_id",
            seed=bootstrap_seed + 1,
            samples=bootstrap_samples,
            confidence_level=confidence_level,
        ),
        "actual_token_delta": cluster_bootstrap_confidence_interval(
            rows,
            value_key="actual_token_delta",
            cluster_key="bootstrap_cluster_id",
            seed=bootstrap_seed + 2,
            samples=bootstrap_samples,
            confidence_level=confidence_level,
        ),
        "execution_time_ms_delta": cluster_bootstrap_confidence_interval(
            rows,
            value_key="execution_time_ms_delta",
            cluster_key="bootstrap_cluster_id",
            seed=bootstrap_seed + 3,
            samples=bootstrap_samples,
            confidence_level=confidence_level,
        ),
    }
    return {
        "replicate_count": len(comparisons),
        "comparable_replicate_count": comparable_replicates,
        **summary,
        "bootstrap": bootstrap,
        "rows": rows,
    }


def cluster_bootstrap_confidence_interval(
    rows: Sequence[Mapping[str, Any]],
    *,
    value_key: str,
    cluster_key: str,
    seed: int,
    samples: int,
    confidence_level: float,
) -> dict[str, Any] | None:
    """Return a deterministic percentile CI for a paired mean delta.

    Only scientifically comparable rows with a finite value participate. Whole
    clusters are sampled with replacement using a local seeded RNG.
    """

    _validate_bootstrap_settings(
        bootstrap_samples=samples,
        confidence_level=confidence_level,
    )
    grouped: dict[str, list[float]] = defaultdict(list)
    for row_index, row in enumerate(rows):
        if row.get("comparable") is not True:
            continue
        value = _finite_number(row.get(value_key))
        if value is None:
            continue
        cluster_value = row.get(cluster_key)
        cluster_id = (
            str(cluster_value)
            if cluster_value is not None
            else f"row_{row_index:06d}"
        )
        grouped[cluster_id].append(value)
    if not grouped:
        return None

    cluster_ids = sorted(grouped)
    observed = [value for cluster_id in cluster_ids for value in grouped[cluster_id]]
    estimate = _mean(observed)
    rng = random.Random(seed)
    bootstrap_estimates: list[float] = []
    for _ in range(samples):
        sampled_values: list[float] = []
        for _cluster_index in cluster_ids:
            sampled_cluster = cluster_ids[rng.randrange(len(cluster_ids))]
            sampled_values.extend(grouped[sampled_cluster])
        bootstrap_estimates.append(_mean(sampled_values))

    bootstrap_estimates.sort()
    tail = (1.0 - confidence_level) / 2.0
    return {
        "estimate": estimate,
        "lower": _percentile(bootstrap_estimates, tail),
        "upper": _percentile(bootstrap_estimates, 1.0 - tail),
        "cluster_count": len(cluster_ids),
        "paired_observation_count": len(observed),
        "seed": seed,
        "samples": samples,
        "confidence_level": confidence_level,
    }


def paired_exact_mcnemar_p_value(evolved_only: int, solo_only: int) -> float:
    """Return the two-sided exact McNemar/binomial p-value.

    The test is secondary to effect sizes and confidence intervals. Only
    discordant paired binary outcomes contribute.
    """

    if type(evolved_only) is not int or type(solo_only) is not int:
        raise TypeError("paired outcome counts must be integers")
    if evolved_only < 0 or solo_only < 0:
        raise ValueError("paired outcome counts cannot be negative")
    discordant = evolved_only + solo_only
    if discordant == 0:
        return 1.0
    lower_tail_count = min(evolved_only, solo_only)
    numerator = 2 * sum(
        math.comb(discordant, successes)
        for successes in range(lower_tail_count + 1)
    )
    probability = Fraction(numerator, 2**discordant)
    return float(min(Fraction(1, 1), probability))


def _comparison_row(
    trace: RunTrace,
    solo_result: Mapping[str, Any],
    *,
    pair_index: int,
    replicate_id: str | None,
) -> dict[str, Any]:
    if not isinstance(trace, RunTrace):
        raise TypeError("evolved entries must be RunTrace objects")
    if not isinstance(solo_result, Mapping):
        raise TypeError("solo entries must be mappings")

    problem_id = trace.problem.problem_id
    reasons: list[str] = []
    details = solo_result.get("comparison_details")
    comparison_details = details if isinstance(details, Mapping) else {}
    if solo_result.get("comparable") is not True:
        reason = str(solo_result.get("reason") or "solo result is marked non-comparable")
        reasons.append(reason)
    if comparison_details.get("derived_comparable") is False:
        reasons.append("baseline condition comparison failed")
    detail_reasons = comparison_details.get("reasons")
    if isinstance(detail_reasons, list):
        reasons.extend(str(reason) for reason in detail_reasons if str(reason))

    solo_problem_id = _first_present(
        comparison_details.get("baseline_problem_id"),
        solo_result.get("baseline_problem_id"),
        solo_result.get("problem_id"),
    )
    if solo_problem_id is not None and str(solo_problem_id) != problem_id:
        reasons.append(
            f"problem alignment mismatch: evolved={problem_id}, solo={solo_problem_id}"
        )
    recorded_evolved_problem_id = comparison_details.get("evolved_problem_id")
    if (
        recorded_evolved_problem_id is not None
        and str(recorded_evolved_problem_id) != problem_id
    ):
        reasons.append(
            "evolved comparison detail does not match the aligned trace problem: "
            f"trace={problem_id}, detail={recorded_evolved_problem_id}"
        )

    if trace.token_budget_exceeded or int(trace.token_usage.get("budget_overruns", 0)) > 0:
        reasons.append("evolved trace exceeded its token budget")
    if trace.token_usage.get("budget_compliant") == 0:
        reasons.append("evolved trace is marked budget non-compliant")
    if solo_result.get("over_budget") is True:
        reasons.append("solo result exceeded its token budget")

    evolved_tokens = _nonnegative_int(trace.token_usage.get("total"))
    solo_tokens = _nonnegative_int(solo_result.get("token_used"))
    if evolved_tokens is None:
        reasons.append("evolved actual token usage is unavailable")
    if solo_tokens is None:
        reasons.append("solo actual token usage is unavailable")
    detailed_evolved_tokens = _nonnegative_int(
        comparison_details.get("evolved_actual_tokens")
    )
    detailed_target_tokens = _nonnegative_int(
        comparison_details.get("baseline_target_tokens")
    )
    detailed_evolved_budget = _nonnegative_int(
        comparison_details.get("evolved_comparison_budget")
    )
    comparison_budget = (
        detailed_evolved_budget
        if detailed_evolved_budget is not None
        else detailed_evolved_tokens
    )
    if (
        detailed_evolved_tokens is not None
        and evolved_tokens is not None
        and detailed_evolved_tokens != evolved_tokens
    ):
        reasons.append("recorded evolved token usage does not match the aligned trace")
    if (
        comparison_budget is not None
        and detailed_target_tokens is not None
        and comparison_budget != detailed_target_tokens
    ):
        reasons.append("evolved and solo comparison token targets differ")
    solo_prompt_tokens = _nonnegative_int(solo_result.get("prompt_tokens"))
    solo_completion_tokens = _nonnegative_int(solo_result.get("completion_tokens"))
    if (
        solo_prompt_tokens is not None
        and solo_completion_tokens is not None
        and solo_tokens is not None
        and solo_prompt_tokens + solo_completion_tokens != solo_tokens
    ):
        reasons.append("solo prompt and completion tokens do not sum to token_used")

    evolved_partial_score = _evolved_partial_score(trace)
    solo_partial_score = _finite_number(solo_result.get("final_score"))
    if solo_partial_score is None:
        reasons.append("solo partial score is unavailable")

    evolved_correct = trace.final_candidate is not None
    raw_final_correct = solo_result.get("final_correct")
    if isinstance(raw_final_correct, bool):
        solo_correct = raw_final_correct
    elif solo_partial_score is not None:
        # Backward-compatible interpretation for pre-field baseline artifacts.
        solo_correct = solo_partial_score >= 1.0
    else:
        solo_correct = False
        reasons.append("solo exact correctness is unavailable")
    if solo_correct and solo_partial_score is not None and solo_partial_score < 1.0:
        reasons.append("solo exact correctness conflicts with its partial score")

    evolved_time_ms = _nonnegative_float(trace.execution_time_ms)
    solo_time_ms = _nonnegative_float(solo_result.get("execution_time_ms"))
    reasons = _unique(reasons)
    comparable = not reasons
    return {
        "pair_index": pair_index,
        "replicate_id": replicate_id,
        "problem_id": problem_id,
        "comparable": comparable,
        "comparability_reasons": reasons,
        "evolved_correct": evolved_correct,
        "solo_correct": solo_correct,
        "accuracy_delta": int(evolved_correct) - int(solo_correct),
        "evolved_partial_score": evolved_partial_score,
        "solo_partial_score": solo_partial_score,
        "partial_score_delta": (
            evolved_partial_score - solo_partial_score
            if solo_partial_score is not None
            else None
        ),
        "evolved_actual_tokens": evolved_tokens,
        "solo_actual_tokens": solo_tokens,
        "actual_token_delta": (
            evolved_tokens - solo_tokens
            if evolved_tokens is not None and solo_tokens is not None
            else None
        ),
        "evolved_execution_time_ms": evolved_time_ms,
        "solo_execution_time_ms": solo_time_ms,
        "execution_time_ms_delta": (
            evolved_time_ms - solo_time_ms
            if evolved_time_ms is not None and solo_time_ms is not None
            else None
        ),
        "time_comparison_available": (
            evolved_time_ms is not None and solo_time_ms is not None
        ),
    }


def _summarize_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    comparable_rows = [row for row in rows if row.get("comparable") is True]
    exact_rows = [
        row
        for row in comparable_rows
        if isinstance(row.get("evolved_correct"), bool)
        and isinstance(row.get("solo_correct"), bool)
    ]
    partial_rows = _rows_with_finite_values(
        comparable_rows,
        "evolved_partial_score",
        "solo_partial_score",
    )
    token_rows = _rows_with_finite_values(
        comparable_rows,
        "evolved_actual_tokens",
        "solo_actual_tokens",
    )
    time_rows = _rows_with_finite_values(
        comparable_rows,
        "evolved_execution_time_ms",
        "solo_execution_time_ms",
    )

    both_correct = sum(
        1 for row in exact_rows if row["evolved_correct"] and row["solo_correct"]
    )
    evolved_only = sum(
        1 for row in exact_rows if row["evolved_correct"] and not row["solo_correct"]
    )
    solo_only = sum(
        1 for row in exact_rows if not row["evolved_correct"] and row["solo_correct"]
    )
    both_incorrect = sum(
        1
        for row in exact_rows
        if not row["evolved_correct"] and not row["solo_correct"]
    )
    reasons = _unique(
        f"{row.get('problem_id', 'unknown')}: {reason}"
        for row in rows
        for reason in row.get("comparability_reasons", [])
    )

    return {
        "comparable": bool(rows) and len(comparable_rows) == len(rows),
        "comparability_reasons": reasons,
        "problem_count": len(rows),
        "comparable_problem_count": len(comparable_rows),
        "exact_accuracy": _mean_pair(exact_rows, "evolved_correct", "solo_correct"),
        "partial_score": _mean_pair(
            partial_rows,
            "evolved_partial_score",
            "solo_partial_score",
        ),
        "actual_tokens": _resource_summary(
            token_rows,
            "evolved_actual_tokens",
            "solo_actual_tokens",
        ),
        "execution_time_ms": _resource_summary(
            time_rows,
            "evolved_execution_time_ms",
            "solo_execution_time_ms",
        ),
        "paired_outcomes": {
            "both_correct": both_correct,
            "evolved_only_correct": evolved_only,
            "solo_only_correct": solo_only,
            "both_incorrect": both_incorrect,
            "discordant": evolved_only + solo_only,
        },
        "mcnemar_exact_p_value": paired_exact_mcnemar_p_value(
            evolved_only,
            solo_only,
        ),
    }


def _evolved_partial_score(trace: RunTrace) -> float:
    scores = [
        score
        for event in trace.events
        if event.event_type == "verification_completed"
        and isinstance(event.payload.get("verification_result"), Mapping)
        for score in [_finite_number(event.payload["verification_result"].get("score"))]
        if score is not None
    ]
    best = max(scores, default=0.0)
    return max(best, 1.0 if trace.final_candidate is not None else 0.0)


def _mean_pair(
    rows: Sequence[Mapping[str, Any]],
    evolved_key: str,
    solo_key: str,
) -> dict[str, Any]:
    evolved_values = [float(row[evolved_key]) for row in rows]
    solo_values = [float(row[solo_key]) for row in rows]
    evolved_mean = _mean(evolved_values) if evolved_values else None
    solo_mean = _mean(solo_values) if solo_values else None
    return {
        "paired_problem_count": len(rows),
        "evolved": evolved_mean,
        "solo": solo_mean,
        "delta": (
            evolved_mean - solo_mean
            if evolved_mean is not None and solo_mean is not None
            else None
        ),
    }


def _resource_summary(
    rows: Sequence[Mapping[str, Any]],
    evolved_key: str,
    solo_key: str,
) -> dict[str, Any]:
    evolved_values = [float(row[evolved_key]) for row in rows]
    solo_values = [float(row[solo_key]) for row in rows]
    evolved_total = sum(evolved_values) if evolved_values else None
    solo_total = sum(solo_values) if solo_values else None
    evolved_mean = _mean(evolved_values) if evolved_values else None
    solo_mean = _mean(solo_values) if solo_values else None
    return {
        "paired_problem_count": len(rows),
        "evolved_total": evolved_total,
        "solo_total": solo_total,
        "total_delta": (
            evolved_total - solo_total
            if evolved_total is not None and solo_total is not None
            else None
        ),
        "evolved_mean": evolved_mean,
        "solo_mean": solo_mean,
        "mean_delta": (
            evolved_mean - solo_mean
            if evolved_mean is not None and solo_mean is not None
            else None
        ),
    }


def _rows_with_finite_values(
    rows: Sequence[Mapping[str, Any]],
    *keys: str,
) -> list[Mapping[str, Any]]:
    return [
        row
        for row in rows
        if all(_finite_number(row.get(key)) is not None for key in keys)
    ]


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _nonnegative_float(value: Any) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number >= 0.0 else None


def _nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _first_present(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _unique(values: Any) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values if str(value)))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute a percentile of an empty sequence")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    position = (len(sorted_values) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(
        sorted_values[lower]
        + (sorted_values[upper] - sorted_values[lower]) * fraction
    )


def _validate_bootstrap_settings(
    *,
    bootstrap_samples: int,
    confidence_level: float,
) -> None:
    if type(bootstrap_samples) is not int or bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be a positive integer")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(float(confidence_level))
        or not 0.0 < float(confidence_level) < 1.0
    ):
        raise ValueError("confidence_level must be finite and strictly between 0 and 1")
