"""Aggregate and plot the 36 Zopi V10F causal-frontier replicas."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    integer_fields = {
        "workers", "seed", "exact", "token_cost", "accepted_changed",
        "improving_transitions", "rejected_seen", "rejected_invalid_moves",
        "rejected_worse", "retry_exhausted",
    }
    float_fields = {
        "best_score", "parse_failure_rate", "verification_success_rate",
        "total_execution_time_ms", "coordination_overhead_ratio",
    }
    for row in rows:
        for field in integer_fields:
            row[field] = int(row[field])
        for field in float_fields:
            row[field] = float(row[field])
    return rows


def _group(rows: list[dict[str, Any]]) -> dict[tuple[int, str], list[dict[str, Any]]]:
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["workers"], row["topology"])].append(row)
    return dict(groups)


def _mean(group: list[dict[str, Any]], field: str) -> float:
    return fmean(row[field] for row in group)


def _save(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    figure.tight_layout()
    figure.savefig(output_dir / f"{stem}.png", dpi=180)
    figure.savefig(output_dir / f"{stem}.svg")
    plt.close(figure)


def _group_table(groups: dict[tuple[int, str], list[dict[str, Any]]], output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (workers, topology), group in sorted(groups.items()):
        rows.append({
            "workers": workers,
            "topology": topology,
            "replica_count": len(group),
            "exact_accuracy": _mean(group, "exact"),
            "best_score_mean": _mean(group, "best_score"),
            "parse_failure_rate_mean": _mean(group, "parse_failure_rate"),
            "verification_success_rate_mean": _mean(group, "verification_success_rate"),
            "token_cost_mean": _mean(group, "token_cost"),
            "runtime_minutes_mean": _mean(group, "total_execution_time_ms") / 60000,
            "coordination_overhead_ratio_mean": _mean(group, "coordination_overhead_ratio"),
            "accepted_changed_mean": _mean(group, "accepted_changed"),
            "improving_transitions_mean": _mean(group, "improving_transitions"),
            "rejected_seen_mean": _mean(group, "rejected_seen"),
            "retry_exhausted_mean": _mean(group, "retry_exhausted"),
        })
    with (output_dir / "summary_by_group.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _plot_quality(groups: dict[tuple[int, str], list[dict[str, Any]]], output_dir: Path) -> None:
    workers = [2, 3, 4, 5]
    topologies = ["chain", "cycle", "fully_connected"]
    matrix = np.array([[100 * _mean(groups[(worker, topology)], "best_score") for topology in topologies] for worker in workers])
    figure, axis = plt.subplots(figsize=(9, 5.5))
    image = axis.imshow(matrix, cmap="Blues", vmin=50, vmax=100, aspect="auto")
    axis.set(title="V10F: mean partial quality", xlabel="Topology", ylabel="Number of workers")
    axis.set_xticks(range(len(topologies)), ["Chain", "Cycle", "Fully connected"])
    axis.set_yticks(range(len(workers)), workers)
    for i in range(len(workers)):
        for j in range(len(topologies)):
            axis.text(j, i, f"{matrix[i, j]:.1f}%", ha="center", va="center", color="black")
    figure.colorbar(image, ax=axis, label="Satisfied edges (%)")
    _save(figure, output_dir, "v10f_quality_heatmap")


def _plot_exact_parse(groups: dict[tuple[int, str], list[dict[str, Any]]], output_dir: Path) -> None:
    workers = [2, 3, 4, 5]
    topologies = ["chain", "cycle", "fully_connected"]
    positions = np.arange(len(workers))
    width = 0.24
    colors = {"chain": "#64748b", "cycle": "#0f766e", "fully_connected": "#2563eb"}
    figure, (exact_axis, parse_axis) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for index, topology in enumerate(topologies):
        offset = (index - 1) * width
        exact_axis.bar(positions + offset, [100 * _mean(groups[(worker, topology)], "exact") for worker in workers], width, label=topology.replace("_", " "), color=colors[topology])
        parse_axis.bar(positions + offset, [100 * _mean(groups[(worker, topology)], "parse_failure_rate") for worker in workers], width, label=topology.replace("_", " "), color=colors[topology])
    exact_axis.set(title="Accuracy by worker count and topology", ylabel="Exact solutions (%)", ylim=(0, 105))
    exact_axis.legend(frameon=False, ncols=3)
    exact_axis.grid(axis="y", alpha=0.25)
    parse_axis.set(title="Parse failures by worker count and topology", xlabel="Number of workers", ylabel="Failures (%)", ylim=(0, 105))
    parse_axis.set_xticks(positions, workers)
    parse_axis.legend(frameon=False, ncols=3)
    parse_axis.grid(axis="y", alpha=0.25)
    _save(figure, output_dir, "v10f_exact_and_parse")


def _plot_cost_search(groups: dict[tuple[int, str], list[dict[str, Any]]], output_dir: Path) -> None:
    workers = [2, 3, 4, 5]
    topologies = ["chain", "cycle", "fully_connected"]
    colors = {"chain": "#64748b", "cycle": "#0f766e", "fully_connected": "#2563eb"}
    figure, (cost_axis, search_axis) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for topology in topologies:
        cost_axis.plot(workers, [_mean(groups[(worker, topology)], "token_cost") / 1_000_000 for worker in workers], marker="o", linewidth=2, label=topology.replace("_", " "), color=colors[topology])
        search_axis.plot(workers, [_mean(groups[(worker, topology)], "rejected_seen") for worker in workers], marker="o", linewidth=2, label=topology.replace("_", " "), color=colors[topology])
    cost_axis.set(title="Mean V10F cost", ylabel="Tokens (millions)")
    cost_axis.legend(frameon=False, ncols=3)
    cost_axis.grid(alpha=0.25)
    search_axis.set(title="Rejected repeated states", xlabel="Number of workers", ylabel="Proposals per replicate")
    search_axis.set_xticks(workers)
    search_axis.legend(frameon=False, ncols=3)
    search_axis.grid(alpha=0.25)
    _save(figure, output_dir, "v10f_cost_and_search")


def _statistics(rows: list[dict[str, Any]], groups: dict[tuple[int, str], list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        "replica_count": len(rows),
        "completed_count": sum(row["run_status"] == "completed" for row in rows),
        "exact_success_count": sum(row["exact"] for row in rows),
        "exact_accuracy": _mean(rows, "exact"),
        "best_score_mean": _mean(rows, "best_score"),
        "parse_failure_rate_mean": _mean(rows, "parse_failure_rate"),
        "token_cost_mean": _mean(rows, "token_cost"),
        "runtime_minutes_mean": _mean(rows, "total_execution_time_ms") / 60000,
        "accepted_changed_mean": _mean(rows, "accepted_changed"),
        "improving_transitions_mean": _mean(rows, "improving_transitions"),
        "rejected_seen_total": sum(row["rejected_seen"] for row in rows),
        "retry_exhausted_total": sum(row["retry_exhausted"] for row in rows),
        "by_group": {
            f"{workers}_{topology}": {
                "exact_accuracy": _mean(group, "exact"),
                "best_score_mean": _mean(group, "best_score"),
                "parse_failure_rate_mean": _mean(group, "parse_failure_rate"),
                "token_cost_mean": _mean(group, "token_cost"),
                "rejected_seen_mean": _mean(group, "rejected_seen"),
            }
            for (workers, topology), group in sorted(groups.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(args.input)
    groups = _group(rows)
    _group_table(groups, args.output_dir)
    _plot_quality(groups, args.output_dir)
    _plot_exact_parse(groups, args.output_dir)
    _plot_cost_search(groups, args.output_dir)
    with (args.output_dir / "statistics.json").open("w", encoding="utf-8") as handle:
        json.dump(_statistics(rows, groups), handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
