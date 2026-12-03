from __future__ import annotations

import argparse
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def write_type2_epoch_dashboard(run_dir: str | Path, output_path: str | Path | None = None) -> Path:
    run_path = Path(run_dir)
    summary = _read_json(run_path / "summary.json")
    progress_path = _latest(run_path, "type2_progress_*.jsonl")
    calls_path = _latest(run_path, "type2_calls_*.jsonl")
    progress = _read_jsonl(progress_path)
    calls = _read_jsonl(calls_path)
    model = _build_model(summary, progress, calls, progress_path, calls_path)
    output = Path(output_path) if output_path is not None else run_path / "type2_epoch_dashboard.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_render(model), encoding="utf-8")
    return output


def _build_model(
    summary: dict[str, Any],
    progress: list[dict[str, Any]],
    calls: list[dict[str, Any]],
    progress_path: Path,
    calls_path: Path,
) -> dict[str, Any]:
    generation_records = summary.get("generation_records") or []
    completed = [event for event in progress if event.get("event_type") == "generation_completed"]
    completed_by_generation = {int(event["generation"]): event for event in completed if "generation" in event}
    best_answers = _best_smoke_answers(generation_records, calls)
    epochs = []
    for record in generation_records:
        generation = int(record.get("generation", len(epochs)))
        progress_event = completed_by_generation.get(generation, {})
        best_genome = _first(record.get("rank_signal")) or progress_event.get("best_genome_id")
        epochs.append(
            {
                "generation": generation,
                "fitness": float(record.get("best_evolution_fitness") or 0.0),
                "proxy_quality": record.get("best_type2_proxy_quality"),
                "diversity": record.get("population_diversity"),
                "best_genome_id": best_genome,
                "calls_completed": progress_event.get("calls_completed"),
                "rank_signal": record.get("rank_signal") or [],
                "solution": best_answers.get((generation, best_genome)),
            }
        )
    status = _read_optional_json(Path(summary.get("summary_path", "")).parent / "status.json")
    latest_progress = progress[-1] if progress else {}
    best_epoch = max(epochs, key=lambda item: item["fitness"], default={})
    return {
        "summary": summary,
        "status": status,
        "latest_progress": latest_progress,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "held_out": _held_out_packages(summary),
        "progress_path": str(progress_path),
        "calls_path": str(calls_path),
        "call_totals": _call_totals(progress, calls),
    }


def _best_smoke_answers(generation_records: list[dict[str, Any]], calls: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    best_keys = {
        (int(record.get("generation", -1)), _first(record.get("rank_signal")))
        for record in generation_records
        if _first(record.get("rank_signal"))
    }
    answers: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for event in calls:
        if event.get("event_type") != "call_completed" or event.get("problem_id") != "type2_smoke_001":
            continue
        key = (int(event.get("generation", -1)), event.get("genome_id"))
        if key not in best_keys:
            continue
        payload = _parse_completion(event.get("raw_completion", ""))
        if not payload:
            continue
        answers[key].append(
            {
                "node_id": event.get("node_id"),
                "step": event.get("step"),
                "claim": payload.get("claim", ""),
                "answer_type": payload.get("answer_type", ""),
                "confidence": payload.get("confidence"),
                "supporting_arguments": payload.get("supporting_arguments") or [],
                "assumptions": payload.get("assumptions") or [],
                "counterarguments": payload.get("counterarguments") or [],
                "uncertainties": payload.get("uncertainties") or [],
                "suggested_checks": payload.get("suggested_checks") or [],
                "source_ids": payload.get("source_ids") or [],
            }
        )
    return {key: _primary_answer(value) for key, value in answers.items()}


def _primary_answer(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[_claim_key(row.get("claim", ""))].append(row)
    ranked = sorted(
        clusters.values(),
        key=lambda cluster: (
            -len(cluster),
            -_mean([float(item.get("confidence") or 0.0) for item in cluster]),
            cluster[0].get("claim", ""),
        ),
    )
    cluster = ranked[0] if ranked else rows
    representative = max(cluster, key=lambda row: float(row.get("confidence") or 0.0))
    representative = dict(representative)
    representative["agreement_count"] = len(cluster)
    representative["answer_count"] = len(rows)
    representative["mean_confidence"] = _mean([float(item.get("confidence") or 0.0) for item in cluster])
    return representative


def _held_out_packages(summary: dict[str, Any]) -> list[dict[str, Any]]:
    packages = summary.get("type2_resolution_packages")
    if not isinstance(packages, list):
        return []
    return [package for package in packages if isinstance(package, dict)]


def _call_totals(progress: list[dict[str, Any]], calls: list[dict[str, Any]]) -> dict[str, Any]:
    final = progress[-1] if progress else {}
    completed = [event for event in calls if event.get("event_type") == "call_completed"]
    return {
        "started": final.get("calls_started"),
        "completed": final.get("calls_completed"),
        "failed": final.get("calls_failed"),
        "planned": final.get("planned_api_calls_upper_bound"),
        "prompt_tokens": sum(int(event.get("prompt_tokens") or 0) for event in completed),
        "completion_tokens": sum(int(event.get("completion_tokens") or 0) for event in completed),
    }


def _render(model: dict[str, Any]) -> str:
    summary = model["summary"]
    epochs = model["epochs"]
    held_out = model["held_out"]
    best = model["best_epoch"]
    calls = model["call_totals"]
    token_usage = summary.get("token_usage") or {}
    total_epochs = len(epochs)
    fitness_values = [epoch["fitness"] for epoch in epochs]
    best_fitness = best.get("fitness", 0.0)
    cards = [
        ("Generations", f"{total_epochs}", f"Configured maximum: {_h(_path(summary, 'convergence_settings.max_generations', 'n/a'))}"),
        ("Best proxy fitness", _num(best_fitness), f"Epoch {_h(best.get('generation', 'n/a'))}"),
        ("API calls", f"{_h(calls.get('completed', 'n/a'))}/{_h(calls.get('planned', 'n/a'))}", f"Failures: {_h(calls.get('failed', 0))}"),
        ("Held-out packages", str(len(held_out)), "External adjudication required"),
        ("Token usage", _int_text(token_usage.get("total")), "Held-out summary total"),
    ]
    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            "<title>Type 2 Epoch Dashboard</title>",
            "<style>",
            _css(),
            "</style>",
            "</head>",
            "<body>",
            '<main class="page">',
            _hero(summary, model),
            _metric_grid(cards),
            _section("Fitness By Epoch", _fitness_panel(epochs, fitness_values)),
            _section("Best Provisional Smoke Strategy By Epoch", _epoch_table(epochs) + _solution_cards(epochs)),
            _section("Held-Out Provisional Packages", _held_out_panel(held_out)),
            _section("Run Metadata", _metadata(summary, model)),
            "</main>",
            "</body>",
            "</html>",
        ]
    )


def _hero(summary: dict[str, Any], model: dict[str, Any]) -> str:
    latest = model.get("latest_progress") or {}
    status = "Complete" if summary.get("summary_path") else "In progress"
    return f"""
<header class="hero">
  <div>
    <p class="eyebrow">Evo-Blackboard · Type 2 Resolution Experiment</p>
    <h1>Epoch Results Dashboard</h1>
    <p class="subtitle">Live API run with provisional Type 2 outputs. Proxy fitness summarizes consensus, source coverage, counterarguments, suggested checks, and cost; it is not benchmark accuracy.</p>
  </div>
  <div class="runbox">
    <span class="pill pill-green">{_h(status)}</span>
    <dl>
      <div><dt>Model</dt><dd>{_h(summary.get("model_tag", "unknown"))}</dd></div>
      <div><dt>Selection</dt><dd>{_h(summary.get("selection_mode", "unknown"))}</dd></div>
      <div><dt>Last event</dt><dd>{_h(latest.get("event_type", "summary_written"))}</dd></div>
    </dl>
  </div>
</header>
"""


def _metric_grid(cards: list[tuple[str, str, str]]) -> str:
    return '<section class="metrics">' + "".join(
        f'<article class="metric"><span>{_h(label)}</span><strong>{_h(value)}</strong><small>{_h(note)}</small></article>'
        for label, value, note in cards
    ) + "</section>"


def _fitness_panel(epochs: list[dict[str, Any]], values: list[float]) -> str:
    rows = "".join(
        f"""
        <tr>
          <td>{_h(epoch["generation"])}</td>
          <td><strong>{_num(epoch["fitness"])}</strong></td>
          <td>{_num(epoch.get("diversity"))}</td>
          <td>{_h(_short(epoch.get("best_genome_id"), 46))}</td>
          <td>{_h(epoch.get("calls_completed", ""))}</td>
        </tr>
        """
        for epoch in epochs
    )
    return f"""
<div class="chart-grid">
  {_line_chart(values)}
  <div class="table-wrap">
    <table>
      <thead><tr><th>Epoch</th><th>Best fitness</th><th>Diversity</th><th>Best genome</th><th>Calls</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>
</div>
"""


def _epoch_table(epochs: list[dict[str, Any]]) -> str:
    rows = []
    for epoch in epochs:
        solution = epoch.get("solution") or {}
        rows.append(
            f"""
            <tr>
              <td>{_h(epoch["generation"])}</td>
              <td>{_num(epoch["fitness"])}</td>
              <td>{_h(_short(epoch.get("best_genome_id"), 34))}</td>
              <td>{_h(_short(solution.get("claim", "No smoke answer captured for the winning genome."), 140))}</td>
              <td>{_h(solution.get("agreement_count", ""))}/{_h(solution.get("answer_count", ""))}</td>
              <td>{_num(solution.get("confidence"))}</td>
            </tr>
            """
        )
    return f"""
<div class="table-wrap">
  <table>
    <thead><tr><th>Epoch</th><th>Fitness</th><th>Winner</th><th>Primary claim for type2_smoke_001</th><th>Agreement</th><th>Confidence</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</div>
"""


def _solution_cards(epochs: list[dict[str, Any]]) -> str:
    cards = []
    for epoch in epochs:
        solution = epoch.get("solution") or {}
        cards.append(
            f"""
<article class="solution">
  <div class="solution-head">
    <div>
      <span class="pill">Epoch {_h(epoch["generation"])}</span>
      <h3>{_h(_short(epoch.get("best_genome_id"), 74))}</h3>
    </div>
    <strong>{_num(epoch["fitness"])}</strong>
  </div>
  <p class="claim">{_h(solution.get("claim", "No captured answer for type2_smoke_001 from this epoch winner."))}</p>
  <div class="columns">
    {_list_block("Suggested checks", solution.get("suggested_checks") or [])}
    {_list_block("Risks and uncertainties", (solution.get("counterarguments") or [])[:2] + (solution.get("uncertainties") or [])[:2])}
  </div>
</article>
"""
        )
    return '<div class="solutions">' + "".join(cards) + "</div>"


def _held_out_panel(packages: list[dict[str, Any]]) -> str:
    if not packages:
        return '<p class="muted">No held-out Type 2 packages are available yet.</p>'
    cards = []
    for package in packages:
        primary = package.get("primary_claim") or {}
        metrics = package.get("metrics") or {}
        cards.append(
            f"""
<article class="held">
  <div class="solution-head">
    <div>
      <span class="pill pill-amber">{_h(package.get("status", "provisional"))}</span>
      <h3>{_h(package.get("problem_id", "unknown"))}</h3>
    </div>
    <strong>{_num((primary.get("confidence_summary") or {}).get("mean"))}</strong>
  </div>
  <p class="claim">{_h(primary.get("claim", "No primary claim recorded."))}</p>
  <dl class="mini">
    <div><dt>Agreement</dt><dd>{_h(primary.get("agreement_count", 0))}</dd></div>
    <div><dt>Dissent</dt><dd>{_h(metrics.get("dissent_count", 0))}</dd></div>
    <div><dt>Source coverage</dt><dd>{_num(metrics.get("source_coverage"))}</dd></div>
    <div><dt>Suggested checks</dt><dd>{_num(metrics.get("suggested_check_coverage"))}</dd></div>
  </dl>
</article>
"""
        )
    return '<div class="held-grid">' + "".join(cards) + "</div>"


def _metadata(summary: dict[str, Any], model: dict[str, Any]) -> str:
    rows = [
        ("Experiment", summary.get("experiment_type")),
        ("Evolution problems", ", ".join(summary.get("evolution_problem_ids") or [])),
        ("Held-out problems", ", ".join(summary.get("held_out_problem_ids") or [])),
        ("Verifier", summary.get("verifier_version")),
        ("Accuracy", summary.get("accuracy_omitted_reason")),
        ("Progress log", model.get("progress_path")),
        ("Call log", model.get("calls_path")),
    ]
    return "<dl class=\"metadata\">" + "".join(
        f"<div><dt>{_h(label)}</dt><dd>{_h(value)}</dd></div>" for label, value in rows
    ) + "</dl>"


def _line_chart(values: list[float]) -> str:
    if not values:
        return '<div class="chart empty">No completed epochs.</div>'
    width, height = 760, 260
    pad_l, pad_r, pad_t, pad_b = 52, 24, 24, 42
    lo = min(values)
    hi = max(values)
    if hi == lo:
        hi += 0.01
        lo -= 0.01
    usable_w = width - pad_l - pad_r
    usable_h = height - pad_t - pad_b
    points = []
    for index, value in enumerate(values):
        x = pad_l + (usable_w * index / max(1, len(values) - 1))
        y = pad_t + usable_h - ((value - lo) / (hi - lo) * usable_h)
        points.append((x, y, value))
    path = " ".join(("M" if index == 0 else "L") + f"{x:.2f},{y:.2f}" for index, (x, y, _value) in enumerate(points))
    dots = "".join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4"><title>Epoch {i}: {_num(v)}</title></circle>' for i, (x, y, v) in enumerate(points))
    labels = "".join(
        f'<text x="{x:.2f}" y="{height - 14}" text-anchor="middle">{i}</text>'
        for i, (x, _y, _v) in enumerate(points)
        if i % max(1, len(points) // 10) == 0 or i == len(points) - 1
    )
    grid = "".join(
        f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{pad_t + usable_h * k / 4:.2f}" y2="{pad_t + usable_h * k / 4:.2f}" />'
        for k in range(5)
    )
    return f"""
<figure class="chart">
  <svg viewBox="0 0 {width} {height}" role="img" aria-label="Best proxy fitness by epoch">
    <g class="grid">{grid}</g>
    <path d="{path}" />
    <g class="dots">{dots}</g>
    <g class="axis">{labels}<text x="{pad_l}" y="18">fitness</text><text x="{width - pad_r}" y="{height - 14}" text-anchor="end">epoch</text></g>
  </svg>
</figure>
"""


def _section(title: str, content: str) -> str:
    return f'<section class="panel"><h2>{_h(title)}</h2>{content}</section>'


def _list_block(title: str, items: list[Any]) -> str:
    if not items:
        return f'<div><h4>{_h(title)}</h4><p class="muted">None recorded.</p></div>'
    return f'<div><h4>{_h(title)}</h4><ul>' + "".join(f"<li>{_h(item)}</li>" for item in items[:6]) + "</ul></div>"


def _css() -> str:
    return """
:root {
  --bg: #f6f8fb;
  --ink: #17202a;
  --muted: #667085;
  --line: #d8dee8;
  --panel: #ffffff;
  --blue: #235c9f;
  --teal: #0f766e;
  --green: #287a46;
  --amber: #9a5b00;
  --red: #b42318;
  --violet: #6941c6;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.45 Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
.page { max-width: 1440px; margin: 0 auto; padding: 28px; }
.hero { display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: 24px; align-items: stretch; padding: 28px 0 18px; }
.eyebrow { margin: 0 0 8px; color: var(--teal); font-weight: 700; text-transform: uppercase; font-size: 12px; letter-spacing: 0; }
h1 { margin: 0; font-size: 38px; line-height: 1.05; letter-spacing: 0; }
.subtitle { max-width: 860px; margin: 14px 0 0; color: var(--muted); font-size: 16px; }
.runbox, .metric, .panel, .solution, .held { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; box-shadow: 0 1px 2px rgba(16, 24, 40, .04); }
.runbox { padding: 18px; }
.runbox dl, .metadata, .mini { margin: 16px 0 0; display: grid; gap: 10px; }
dt { color: var(--muted); font-size: 12px; text-transform: uppercase; font-weight: 700; letter-spacing: 0; }
dd { margin: 2px 0 0; overflow-wrap: anywhere; }
.pill { display: inline-flex; align-items: center; min-height: 24px; padding: 3px 9px; border-radius: 999px; background: #eef4ff; color: var(--blue); border: 1px solid #bfd7ff; font-weight: 700; font-size: 12px; }
.pill-green { background: #eaf7ee; color: var(--green); border-color: #bde4c8; }
.pill-amber { background: #fff4df; color: var(--amber); border-color: #efd39d; }
.metrics { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 14px; margin: 14px 0 20px; }
.metric { padding: 16px; min-height: 116px; }
.metric span, .metric small { display: block; color: var(--muted); }
.metric strong { display: block; margin: 8px 0; font-size: 26px; line-height: 1; overflow-wrap: anywhere; }
.panel { padding: 20px; margin: 16px 0; }
h2 { margin: 0 0 16px; font-size: 22px; letter-spacing: 0; }
h3 { margin: 8px 0 0; font-size: 16px; letter-spacing: 0; overflow-wrap: anywhere; }
h4 { margin: 0 0 8px; font-size: 13px; text-transform: uppercase; color: var(--muted); letter-spacing: 0; }
.chart-grid { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(420px, .85fr); gap: 18px; align-items: start; }
.chart { margin: 0; min-height: 260px; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfe; overflow: hidden; }
svg { display: block; width: 100%; height: auto; }
.chart path { fill: none; stroke: var(--teal); stroke-width: 3; }
.chart .dots circle { fill: var(--blue); stroke: #fff; stroke-width: 2; }
.chart .grid line { stroke: #e5eaf1; stroke-width: 1; }
.chart .axis text { fill: var(--muted); font-size: 12px; }
.table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; background: #fff; table-layout: fixed; }
th, td { padding: 10px 12px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; overflow-wrap: anywhere; }
th { color: var(--muted); font-size: 12px; text-transform: uppercase; background: #f9fafc; letter-spacing: 0; }
tr:last-child td { border-bottom: 0; }
.solutions { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; margin-top: 16px; }
.solution, .held { padding: 16px; }
.solution-head { display: flex; justify-content: space-between; gap: 14px; align-items: flex-start; }
.solution-head strong { color: var(--teal); font-size: 22px; }
.claim { font-size: 15px; margin: 14px 0; }
.columns { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
ul { margin: 0; padding-left: 18px; }
li { margin: 5px 0; }
.held-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }
.mini { grid-template-columns: repeat(4, minmax(0, 1fr)); padding-top: 10px; border-top: 1px solid var(--line); }
.metadata { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.metadata div { padding: 10px 0; border-bottom: 1px solid var(--line); }
.muted { color: var(--muted); }
@media (max-width: 980px) {
  .page { padding: 18px; }
  .hero, .chart-grid, .solutions, .held-grid, .columns, .metadata { grid-template-columns: 1fr; }
  .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  h1 { font-size: 30px; }
  .chart-grid .table-wrap { min-width: 0; }
}
@media (max-width: 560px) {
  .metrics, .mini { grid-template-columns: 1fr; }
  th, td { padding: 8px; }
}
"""


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return _read_json(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _latest(run_path: Path, pattern: str) -> Path:
    matches = sorted(run_path.glob(pattern), key=lambda item: item.stat().st_mtime)
    if not matches:
        raise FileNotFoundError(f"no files matching {pattern} in {run_path}")
    return matches[-1]


def _parse_completion(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _claim_key(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, list) and value else None


def _path(data: dict[str, Any], dotted: str, default: Any = None) -> Any:
    current: Any = data
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _num(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _int_text(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def _short(value: Any, limit: int = 80) -> str:
    text = "" if value is None else str(value)
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def _h(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an English Type 2 epoch-results dashboard.")
    parser.add_argument("--run-dir", required=True, help="Run directory containing summary.json and Type2 JSONL logs")
    parser.add_argument("--output", help="HTML output path; defaults to <run-dir>/type2_epoch_dashboard.html")
    args = parser.parse_args()
    output = write_type2_epoch_dashboard(args.run_dir, args.output)
    print(output)


if __name__ == "__main__":
    main()
