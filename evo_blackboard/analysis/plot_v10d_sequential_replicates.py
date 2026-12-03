from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


COLORS = {2: "#2563EB", 3: "#E11D48"}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    integer_fields = {
        "seed",
        "worker_count",
        "collective_exact",
        "collective_token_cost",
        "accepted_changed",
        "improving_transitions",
        "equal_transitions",
        "rejected_seen",
        "rejected_worse",
        "retry_exhausted",
        "baseline_exact",
        "baseline_token_used",
        "baseline_attempts",
    }
    float_fields = {
        "collective_best_score",
        "model_generation_time_ms",
        "coordination_time_ms",
        "coordination_overhead_ratio",
        "parse_failure_rate",
        "verification_success_rate",
        "time_to_first_verified_candidate",
        "baseline_best_score",
        "total_execution_time_ms",
    }
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            for field in integer_fields:
                row[field] = int(row[field])
            for field in float_fields:
                row[field] = (
                    None if row[field] == "" else float(row[field])
                )
            rows.append(row)
    return rows


def _wilson(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    proportion = successes / count
    denominator = 1.0 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / count
            + z * z / (4 * count * count)
        )
        / denominator
    )
    return center - half_width, center + half_width


def _paired_sign_flip_pvalue(differences: np.ndarray) -> float:
    nonzero = differences[np.abs(differences) > 1e-12]
    if nonzero.size == 0:
        return 1.0
    observed = abs(float(nonzero.mean()))
    exceedances = 0
    total = 2 ** nonzero.size
    for mask in range(total):
        signs = np.array(
            [1.0 if mask & (1 << index) else -1.0 for index in range(nonzero.size)]
        )
        if abs(float((nonzero * signs).mean())) >= observed - 1e-12:
            exceedances += 1
    return exceedances / total


def _group(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["worker_count"]].append(row)
    for worker_count in grouped:
        grouped[worker_count].sort(key=lambda item: item["seed"])
    if set(grouped) != {2, 3}:
        raise ValueError("expected exactly the 2-agent and 3-agent arms")
    if [row["seed"] for row in grouped[2]] != [
        row["seed"] for row in grouped[3]
    ]:
        raise ValueError("the two arms must use identical paired seeds")
    return dict(grouped)


def _style_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#CBD5E1", alpha=0.55, linewidth=0.8)
    axis.set_axisbelow(True)


def _plot_accuracy(
    grouped: dict[int, list[dict[str, Any]]],
    output_dir: Path,
) -> None:
    labels = ["2 agents\ncollective", "2 agents\nsolo", "3 agents\ncollective", "3 agents\nsolo"]
    successes = [
        sum(row["collective_exact"] for row in grouped[2]),
        sum(row["baseline_exact"] for row in grouped[2]),
        sum(row["collective_exact"] for row in grouped[3]),
        sum(row["baseline_exact"] for row in grouped[3]),
    ]
    counts = [len(grouped[2]), len(grouped[2]), len(grouped[3]), len(grouped[3])]
    proportions = np.array(successes) / np.array(counts)
    intervals = [_wilson(success, count) for success, count in zip(successes, counts)]
    lower = proportions - np.array([item[0] for item in intervals])
    upper = np.array([item[1] for item in intervals]) - proportions
    colors = [COLORS[2], "#93C5FD", COLORS[3], "#FDA4AF"]

    figure, axis = plt.subplots(figsize=(8.4, 5.2))
    positions = np.arange(len(labels))
    bars = axis.bar(
        positions,
        proportions,
        color=colors,
        width=0.68,
        edgecolor="white",
        linewidth=1.0,
    )
    axis.errorbar(
        positions,
        proportions,
        yerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor="#334155",
        capsize=5,
        linewidth=1.4,
    )
    for bar, success, count in zip(bars, successes, counts):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.035,
            f"{success}/{count}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Proportion of exact solutions")
    figure.suptitle(
        "V10D accuracy: tie between 2 and 3 agents",
        x=0.11,
        y=0.98,
        ha="left",
        fontweight="bold",
        fontsize=16,
    )
    axis.set_title(
        "95% Wilson interval; five replicates per arm",
        loc="left",
        fontsize=9.5,
        color="#475569",
        pad=12,
    )
    _style_axis(axis)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(output_dir / "exact_accuracy.png", dpi=180)
    figure.savefig(output_dir / "exact_accuracy.svg")
    plt.close(figure)


def _plot_paired_quality(
    grouped: dict[int, list[dict[str, Any]]],
    output_dir: Path,
) -> None:
    seeds = [str(row["seed"])[-2:] for row in grouped[2]]
    positions = np.arange(len(seeds))
    figure, axis = plt.subplots(figsize=(9.2, 5.4))
    for worker_count in (2, 3):
        collective = [row["collective_best_score"] for row in grouped[worker_count]]
        baseline = [row["baseline_best_score"] for row in grouped[worker_count]]
        axis.plot(
            positions,
            collective,
            marker="o",
            markersize=7,
            linewidth=2.2,
            color=COLORS[worker_count],
            label=f"Collective, {worker_count} agents",
        )
        axis.plot(
            positions,
            baseline,
            marker="x",
            markersize=6,
            linewidth=1.2,
            linestyle="--",
            alpha=0.6,
            color=COLORS[worker_count],
            label=f"Solo matched to {worker_count} agents",
        )
    axis.axhline(1.0, color="#0F172A", linewidth=1.0, linestyle=":", label="Exact solution")
    axis.set_xticks(positions, [f"Seed …{seed}" for seed in seeds])
    axis.set_ylim(0.68, 1.015)
    axis.set_ylabel("Best fraction of satisfied edges")
    axis.set_title("Quality by seed: paired comparison", loc="left", fontweight="bold")
    axis.legend(frameon=False, ncol=2, fontsize=9)
    _style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_dir / "paired_best_quality.png", dpi=180)
    figure.savefig(output_dir / "paired_best_quality.svg")
    plt.close(figure)


def _plot_cost_and_failures(
    grouped: dict[int, list[dict[str, Any]]],
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.9))
    positions = np.arange(5)
    width = 0.34
    seeds = [str(row["seed"])[-2:] for row in grouped[2]]
    for offset, worker_count in ((-width / 2, 2), (width / 2, 3)):
        tokens = [
            row["collective_token_cost"] / 1_000_000
            for row in grouped[worker_count]
        ]
        axes[0].bar(
            positions + offset,
            tokens,
            width=width,
            color=COLORS[worker_count],
            label=f"{worker_count} agents",
        )
        parse_rates = [
            100 * row["parse_failure_rate"] for row in grouped[worker_count]
        ]
        axes[1].plot(
            positions,
            parse_rates,
            marker="o",
            linewidth=2,
            color=COLORS[worker_count],
            label=f"{worker_count} agents",
        )
    axes[0].set_xticks(positions, [f"…{seed}" for seed in seeds])
    axes[0].set_ylabel("Collective tokens (millions)")
    axes[0].set_title("Cost by seed", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)
    axes[1].set_xticks(positions, [f"…{seed}" for seed in seeds])
    axes[1].set_ylabel("Parse failures (%)")
    axes[1].set_title("Structured-contract fragility", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.set_xlabel("Seed")
        _style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_dir / "cost_and_parse_failures.png", dpi=180)
    figure.savefig(output_dir / "cost_and_parse_failures.svg")
    plt.close(figure)


def _statistics(
    grouped: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": {}, "paired": {}}
    for worker_count in (2, 3):
        rows = grouped[worker_count]
        exact = sum(row["collective_exact"] for row in rows)
        low, high = _wilson(exact, len(rows))
        result["arms"][str(worker_count)] = {
            "replicates": len(rows),
            "exact_successes": exact,
            "exact_accuracy": exact / len(rows),
            "exact_accuracy_wilson_95": [low, high],
            "mean_best_score": float(
                np.mean([row["collective_best_score"] for row in rows])
            ),
            "mean_collective_tokens": float(
                np.mean([row["collective_token_cost"] for row in rows])
            ),
            "mean_parse_failure_rate": float(
                np.mean([row["parse_failure_rate"] for row in rows])
            ),
            "mean_retry_exhausted": float(
                np.mean([row["retry_exhausted"] for row in rows])
            ),
            "solo_exact_successes": sum(row["baseline_exact"] for row in rows),
            "mean_solo_best_score": float(
                np.mean([row["baseline_best_score"] for row in rows])
            ),
        }
    quality_2 = np.array(
        [row["collective_best_score"] for row in grouped[2]], dtype=float
    )
    quality_3 = np.array(
        [row["collective_best_score"] for row in grouped[3]], dtype=float
    )
    tokens_2 = np.array(
        [row["collective_token_cost"] for row in grouped[2]], dtype=float
    )
    tokens_3 = np.array(
        [row["collective_token_cost"] for row in grouped[3]], dtype=float
    )
    differences = quality_3 - quality_2
    result["paired"] = {
        "seeds": [row["seed"] for row in grouped[2]],
        "best_score_differences_3_minus_2": differences.tolist(),
        "mean_best_score_difference_3_minus_2": float(differences.mean()),
        "median_best_score_difference_3_minus_2": float(np.median(differences)),
        "exact_sign_flip_pvalue_best_score": _paired_sign_flip_pvalue(
            differences
        ),
        "mean_token_ratio_3_over_2": float(tokens_3.mean() / tokens_2.mean()),
        "mean_token_difference_3_minus_2": float(
            tokens_3.mean() - tokens_2.mean()
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped = _group(_read_rows(args.input))
    _plot_accuracy(grouped, args.output_dir)
    _plot_paired_quality(grouped, args.output_dir)
    _plot_cost_and_failures(grouped, args.output_dir)
    statistics = _statistics(grouped)
    (args.output_dir / "statistics.json").write_text(
        json.dumps(statistics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
