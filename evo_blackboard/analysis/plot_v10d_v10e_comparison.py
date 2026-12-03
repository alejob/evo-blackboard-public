"""Plot the paired two-worker V10D versus V10E comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _paired(v10d_path: Path, v10e_path: Path) -> list[dict[str, Any]]:
    v10d = {
        int(row["seed"]): row
        for row in _read(v10d_path)
        if int(row["worker_count"]) == 2
    }
    v10e = {int(row["seed"]): row for row in _read(v10e_path)}
    seeds = sorted(set(v10d) & set(v10e))
    return [
        {
            "seed": seed,
            "v10d_exact": int(v10d[seed]["collective_exact"]),
            "v10e_exact": int(v10e[seed]["collective_exact"]),
            "v10d_score": float(v10d[seed]["collective_best_score"]),
            "v10e_score": float(v10e[seed]["collective_best_score"]),
            "v10d_parse": float(v10d[seed]["parse_failure_rate"]),
            "v10e_parse": float(v10e[seed]["parse_failure_rate"]),
            "v10d_tokens": int(v10d[seed]["collective_token_cost"]),
            "v10e_tokens": int(v10e[seed]["collective_token_cost"]),
            "v10d_improvements": int(v10d[seed]["improving_transitions"]),
            "v10e_improvements": int(v10e[seed]["improving_transitions"]),
            "v10d_rejected_seen": int(v10d[seed]["rejected_seen"]),
            "v10e_rejected_seen": int(v10e[seed]["rejected_seen"]),
        }
        for seed in seeds
    ]


def _save(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    figure.tight_layout()
    figure.savefig(output_dir / f"{stem}.png", dpi=180)
    figure.savefig(output_dir / f"{stem}.svg")
    plt.close(figure)


def _overview(rows: list[dict[str, Any]], output_dir: Path) -> None:
    conditions = ["V10D", "V10E"]
    exact = [fmean(row["v10d_exact"] for row in rows), fmean(row["v10e_exact"] for row in rows)]
    parse = [fmean(row["v10d_parse"] for row in rows), fmean(row["v10e_parse"] for row in rows)]
    quality = [fmean(row["v10d_score"] for row in rows), fmean(row["v10e_score"] for row in rows)]
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    colors = ["#475569", "#2563eb"]
    for axis, values, title in zip(
        axes,
        ([100 * value for value in parse], [100 * value for value in exact], [100 * value for value in quality]),
        ("Parse failures", "Exact solutions", "Best partial quality"),
        strict=True,
    ):
        bars = axis.bar(conditions, values, color=colors, width=0.62)
        axis.set(title=title, ylabel="Percentage (%)", ylim=(0, 105))
        axis.bar_label(bars, fmt="%.1f%%", padding=3)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("V10D vs V10E: five paired seeds", fontsize=15)
    _save(figure, output_dir, "v10d_v10e_objectives")


def _paired_quality(rows: list[dict[str, Any]], output_dir: Path) -> None:
    positions = np.arange(len(rows))
    labels = [str(row["seed"])[-2:] for row in rows]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    for index, row in enumerate(rows):
        axis.plot(
            [index - 0.16, index + 0.16],
            [100 * row["v10d_score"], 100 * row["v10e_score"]],
            color="#94a3b8",
            linewidth=2,
        )
    axis.scatter(positions - 0.16, [100 * row["v10d_score"] for row in rows], color="#475569", s=75, label="V10D", zorder=3)
    axis.scatter(positions + 0.16, [100 * row["v10e_score"] for row in rows], color="#2563eb", s=75, label="V10E", zorder=3)
    axis.set(title="Partial-quality change by seed", xlabel="Seed 202607xx", ylabel="Satisfied edges (%)")
    axis.set_xticks(positions, labels)
    axis.set_ylim(85, 101)
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    _save(figure, output_dir, "v10d_v10e_paired_quality")


def _search(rows: list[dict[str, Any]], output_dir: Path) -> None:
    positions = np.arange(len(rows))
    labels = [str(row["seed"])[-2:] for row in rows]
    width = 0.36
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    top.bar(positions - width / 2, [row["v10d_rejected_seen"] for row in rows], width, label="V10D", color="#475569")
    top.bar(positions + width / 2, [row["v10e_rejected_seen"] for row in rows], width, label="V10E", color="#2563eb")
    top.set(title="Rejected repeated states", ylabel="Proposals")
    top.legend(frameon=False)
    top.grid(axis="y", alpha=0.25)
    bottom.bar(positions - width / 2, [row["v10d_improvements"] for row in rows], width, label="V10D", color="#475569")
    bottom.bar(positions + width / 2, [row["v10e_improvements"] for row in rows], width, label="V10E", color="#2563eb")
    bottom.set(title="Genuinely improving transitions", xlabel="Seed 202607xx", ylabel="Transitions")
    bottom.set_xticks(positions, labels)
    bottom.legend(frameon=False)
    bottom.grid(axis="y", alpha=0.25)
    _save(figure, output_dir, "v10d_v10e_search_behavior")


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "paired_seed_count": len(rows),
        "seeds": [row["seed"] for row in rows],
        "v10d_exact_accuracy": fmean(row["v10d_exact"] for row in rows),
        "v10e_exact_accuracy": fmean(row["v10e_exact"] for row in rows),
        "v10d_parse_failure_rate_mean": fmean(row["v10d_parse"] for row in rows),
        "v10e_parse_failure_rate_mean": fmean(row["v10e_parse"] for row in rows),
        "v10d_best_score_mean": fmean(row["v10d_score"] for row in rows),
        "v10e_best_score_mean": fmean(row["v10e_score"] for row in rows),
        "paired_best_score_change_mean": fmean(row["v10e_score"] - row["v10d_score"] for row in rows),
        "v10d_token_cost_mean": fmean(row["v10d_tokens"] for row in rows),
        "v10e_token_cost_mean": fmean(row["v10e_tokens"] for row in rows),
        "v10d_improving_transitions_mean": fmean(row["v10d_improvements"] for row in rows),
        "v10e_improving_transitions_mean": fmean(row["v10e_improvements"] for row in rows),
        "v10d_rejected_seen_mean": fmean(row["v10d_rejected_seen"] for row in rows),
        "v10e_rejected_seen_mean": fmean(row["v10e_rejected_seen"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v10d", type=Path, required=True)
    parser.add_argument("--v10e", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = _paired(args.v10d, args.v10e)
    _overview(rows, args.output_dir)
    _paired_quality(rows, args.output_dir)
    _search(rows, args.output_dir)
    with (args.output_dir / "comparison_statistics.json").open("w", encoding="utf-8") as handle:
        json.dump(_stats(rows), handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
