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


PROTOCOL_COLORS = {"V10C": "#D97706", "V10D": "#2563EB"}


def _read(path: Path, protocol: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = dict(raw)
            row["protocol"] = protocol
            for field in (
                "seed",
                "worker_count",
                "collective_exact",
                "collective_token_cost",
                "baseline_exact",
                "baseline_token_used",
            ):
                row[field] = int(row[field])
            for field in (
                "collective_best_score",
                "parse_failure_rate",
                "baseline_best_score",
            ):
                row[field] = float(row[field])
            rows.append(row)
    return rows


def _group(rows: list[dict[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["protocol"], row["worker_count"])].append(row)
    expected = {(protocol, workers) for protocol in ("V10C", "V10D") for workers in (2, 3)}
    if set(grouped) != expected:
        raise ValueError(f"expected four protocol/worker arms, got {sorted(grouped)}")
    expected_seeds: list[int] | None = None
    for key, arm in grouped.items():
        arm.sort(key=lambda item: item["seed"])
        seeds = [item["seed"] for item in arm]
        if len(seeds) != 5:
            raise ValueError(f"{key} has {len(seeds)} rows, expected 5")
        if expected_seeds is None:
            expected_seeds = seeds
        elif seeds != expected_seeds:
            raise ValueError(f"unpaired seeds in {key}: {seeds} != {expected_seeds}")
    return dict(grouped)


def _style(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#CBD5E1", alpha=0.55, linewidth=0.8)
    axis.set_axisbelow(True)


def _wilson(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    proportion = successes / count
    denominator = 1.0 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    half = z * math.sqrt(
        proportion * (1 - proportion) / count + z * z / (4 * count * count)
    ) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def _save(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    figure.tight_layout()
    figure.savefig(output_dir / f"{stem}.png", dpi=180)
    figure.savefig(output_dir / f"{stem}.svg")
    plt.close(figure)


def _plot_accuracy(grouped: dict[tuple[str, int], list[dict[str, Any]]], output_dir: Path) -> None:
    keys = [(p, w) for p in ("V10C", "V10D") for w in (2, 3)]
    successes = [sum(row["collective_exact"] for row in grouped[key]) for key in keys]
    rates = np.array(successes, dtype=float) / 5
    intervals = [_wilson(success, 5) for success in successes]
    errors = np.vstack([
        rates - np.array([low for low, _ in intervals]),
        np.array([high for _, high in intervals]) - rates,
    ])
    figure, axis = plt.subplots(figsize=(8.8, 5.3))
    positions = np.arange(4)
    bars = axis.bar(
        positions,
        rates,
        color=[PROTOCOL_COLORS[p] for p, _ in keys],
        width=0.66,
        edgecolor="white",
    )
    axis.errorbar(positions, rates, yerr=errors, fmt="none", ecolor="#334155", capsize=5)
    for bar, success in zip(bars, successes):
        axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.035, f"{success}/5", ha="center", fontweight="bold")
    axis.set_xticks(positions, [f"{p}\n{w} agents" for p, w in keys])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Proportion of exact solutions")
    axis.set_title(
        "Accuracy: synchronous V10C control versus sequential V10D chain\n"
        "95% Wilson interval; five paired seeds per arm",
        loc="left",
        fontweight="bold",
        pad=12,
    )
    _style(axis)
    _save(figure, output_dir, "exact_accuracy_v10c_vs_v10d")


def _plot_quality(grouped: dict[tuple[str, int], list[dict[str, Any]]], output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.1), sharey=True)
    for axis, workers in zip(axes, (2, 3)):
        seeds = [str(row["seed"])[-2:] for row in grouped[("V10C", workers)]]
        positions = np.arange(5)
        for protocol in ("V10C", "V10D"):
            values = [100 * row["collective_best_score"] for row in grouped[(protocol, workers)]]
            axis.plot(positions, values, marker="o", linewidth=2.2, color=PROTOCOL_COLORS[protocol], label=protocol)
        axis.axhline(100, color="#0F172A", linestyle=":", linewidth=1)
        axis.set_xticks(positions, [f"…{seed}" for seed in seeds])
        axis.set_xlabel("Seed")
        axis.set_title(f"{workers} agents", loc="left", fontweight="bold")
        axis.legend(frameon=False)
        _style(axis)
    axes[0].set_ylabel("Best fraction of satisfied edges (%)")
    figure.suptitle("Partial quality by paired seed", x=0.08, ha="left", fontweight="bold", fontsize=15)
    _save(figure, output_dir, "paired_best_quality_v10c_vs_v10d")


def _plot_cost_parse(grouped: dict[tuple[str, int], list[dict[str, Any]]], output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    labels = [f"{p}-{w}" for p in ("V10C", "V10D") for w in (2, 3)]
    keys = [(p, w) for p in ("V10C", "V10D") for w in (2, 3)]
    mean_tokens = [np.mean([row["collective_token_cost"] for row in grouped[key]]) / 1_000_000 for key in keys]
    mean_parse = [100 * np.mean([row["parse_failure_rate"] for row in grouped[key]]) for key in keys]
    colors = [PROTOCOL_COLORS[p] for p, _ in keys]
    axes[0].bar(labels, mean_tokens, color=colors)
    axes[0].set_ylabel("Mean collective tokens (millions)")
    axes[0].set_title("Mean cost", loc="left", fontweight="bold")
    axes[1].bar(labels, mean_parse, color=colors)
    axes[1].set_ylabel("Mean parse failures (%)")
    axes[1].set_title("Contract fragility", loc="left", fontweight="bold")
    for axis in axes:
        _style(axis)
    _save(figure, output_dir, "cost_and_parse_v10c_vs_v10d")


def _statistics(grouped: dict[tuple[str, int], list[dict[str, Any]]]) -> dict[str, Any]:
    result: dict[str, Any] = {"arms": {}, "paired_v10d_minus_v10c": {}}
    for protocol in ("V10C", "V10D"):
        for workers in (2, 3):
            rows = grouped[(protocol, workers)]
            exact = sum(row["collective_exact"] for row in rows)
            result["arms"][f"{protocol}_{workers}_agents"] = {
                "replicates": 5,
                "exact_successes": exact,
                "exact_accuracy": exact / 5,
                "exact_accuracy_wilson_95": list(_wilson(exact, 5)),
                "mean_best_score": float(np.mean([row["collective_best_score"] for row in rows])),
                "sample_std_best_score": float(np.std([row["collective_best_score"] for row in rows], ddof=1)),
                "mean_collective_tokens": float(np.mean([row["collective_token_cost"] for row in rows])),
                "mean_parse_failure_rate": float(np.mean([row["parse_failure_rate"] for row in rows])),
                "solo_exact_successes": sum(row["baseline_exact"] for row in rows),
                "mean_solo_best_score": float(np.mean([row["baseline_best_score"] for row in rows])),
            }
    for workers in (2, 3):
        c = np.array([row["collective_best_score"] for row in grouped[("V10C", workers)]])
        d = np.array([row["collective_best_score"] for row in grouped[("V10D", workers)]])
        result["paired_v10d_minus_v10c"][f"{workers}_agents"] = {
            "per_seed_best_score_difference": (d - c).tolist(),
            "mean_best_score_difference": float(np.mean(d - c)),
            "median_best_score_difference": float(np.median(d - c)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v10c", type=Path, required=True)
    parser.add_argument("--v10d", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped = _group(_read(args.v10c, "V10C") + _read(args.v10d, "V10D"))
    _plot_accuracy(grouped, args.output_dir)
    _plot_quality(grouped, args.output_dir)
    _plot_cost_parse(grouped, args.output_dir)
    (args.output_dir / "statistics.json").write_text(
        json.dumps(_statistics(grouped), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
