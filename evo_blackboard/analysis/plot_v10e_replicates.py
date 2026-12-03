"""Generate aggregate tables and figures for the eight Zopi V10E replicas."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean, median, pstdev
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    integer_fields = {
        "seed", "collective_exact", "collective_token_cost", "accepted_changed",
        "improving_transitions", "equal_transitions", "rejected_seen",
        "rejected_invalid_moves", "rejected_worse", "retry_exhausted",
        "baseline_exact", "baseline_token_used",
    }
    float_fields = {
        "collective_best_score", "parse_failure_rate", "verification_success_rate",
        "coordination_overhead_ratio", "total_execution_time_ms", "baseline_best_score",
    }
    for row in rows:
        for field in integer_fields:
            row[field] = int(row[field])
        for field in float_fields:
            row[field] = float(row[field])
    return sorted(rows, key=lambda row: row["seed"])


def _save(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    figure.tight_layout()
    figure.savefig(output_dir / f"{stem}.png", dpi=180)
    figure.savefig(output_dir / f"{stem}.svg")
    plt.close(figure)


def _plot_quality(rows: list[dict[str, Any]], output_dir: Path) -> None:
    labels = [str(row["seed"])[-2:] for row in rows]
    positions = np.arange(len(rows))
    width = 0.38
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar(
        positions - width / 2,
        [100 * row["collective_best_score"] for row in rows],
        width,
        label="V10E collective",
        color="#2563eb",
    )
    axis.bar(
        positions + width / 2,
        [100 * row["baseline_best_score"] for row in rows],
        width,
        label="Solo token-matched",
        color="#94a3b8",
    )
    axis.set(title="Best partial quality by seed", xlabel="Seed 202607xx", ylabel="Satisfied edges (%)")
    axis.set_xticks(positions, labels)
    axis.set_ylim(50, 100)
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    _save(figure, output_dir, "quality_collective_vs_solo")


def _plot_search(rows: list[dict[str, Any]], output_dir: Path) -> None:
    labels = [str(row["seed"])[-2:] for row in rows]
    positions = np.arange(len(rows))
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    top.bar(positions, [row["rejected_seen"] for row in rows], label="Previously seen state", color="#dc2626")
    top.bar(
        positions,
        [row["rejected_invalid_moves"] for row in rows],
        bottom=[row["rejected_seen"] for row in rows],
        label="Invalid move",
        color="#f59e0b",
    )
    top.set(title="Rejection pressure during search", ylabel="Rejected proposals")
    top.legend(frameon=False, ncols=2)
    top.grid(axis="y", alpha=0.25)
    bottom.bar(positions - 0.2, [row["accepted_changed"] for row in rows], 0.4, label="Accepted changes", color="#0f766e")
    bottom.bar(positions + 0.2, [row["improving_transitions"] for row in rows], 0.4, label="Improvements", color="#22c55e")
    bottom.set(xlabel="Seed 202607xx", ylabel="Transitions")
    bottom.set_xticks(positions, labels)
    bottom.legend(frameon=False, ncols=2)
    bottom.grid(axis="y", alpha=0.25)
    _save(figure, output_dir, "search_productivity")


def _plot_cost(rows: list[dict[str, Any]], output_dir: Path) -> None:
    labels = [str(row["seed"])[-2:] for row in rows]
    positions = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.bar(positions, [row["collective_token_cost"] / 1_000_000 for row in rows], color="#7c3aed")
    axis.set(title="Collective cost per replicate", xlabel="Seed 202607xx", ylabel="Tokens (millions)")
    axis.set_xticks(positions, labels)
    axis.grid(axis="y", alpha=0.25)
    time_axis = axis.twinx()
    time_axis.plot(positions, [row["total_execution_time_ms"] / 60_000 for row in rows], color="#ea580c", marker="o", label="Time")
    time_axis.set_ylabel("Duration (minutes)", color="#ea580c")
    time_axis.tick_params(axis="y", labelcolor="#ea580c")
    _save(figure, output_dir, "cost_and_runtime")


def _statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    collective = [row["collective_best_score"] for row in rows]
    baseline = [row["baseline_best_score"] for row in rows]
    differences = [left - right for left, right in zip(collective, baseline, strict=True)]
    return {
        "replica_count": len(rows),
        "completed_count": len(rows),
        "collective_exact_success_count": sum(row["collective_exact"] for row in rows),
        "baseline_exact_success_count": sum(row["baseline_exact"] for row in rows),
        "collective_best_score_mean": fmean(collective),
        "collective_best_score_median": median(collective),
        "collective_best_score_population_sd": pstdev(collective),
        "baseline_best_score_mean": fmean(baseline),
        "paired_score_difference_mean": fmean(differences),
        "paired_score_difference_median": median(differences),
        "collective_better_than_baseline_count": sum(value > 0 for value in differences),
        "collective_token_cost_mean": fmean(row["collective_token_cost"] for row in rows),
        "runtime_minutes_mean": fmean(row["total_execution_time_ms"] for row in rows) / 60_000,
        "accepted_changed_mean": fmean(row["accepted_changed"] for row in rows),
        "improving_transitions_mean": fmean(row["improving_transitions"] for row in rows),
        "rejected_seen_total": sum(row["rejected_seen"] for row in rows),
        "rejected_invalid_moves_total": sum(row["rejected_invalid_moves"] for row in rows),
        "retry_exhausted_total": sum(row["retry_exhausted"] for row in rows),
        "parse_failure_rate_mean": fmean(row["parse_failure_rate"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(args.input)
    _plot_quality(rows, args.output_dir)
    _plot_search(rows, args.output_dir)
    _plot_cost(rows, args.output_dir)
    with (args.output_dir / "statistics.json").open("w", encoding="utf-8") as handle:
        json.dump(_statistics(rows), handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
