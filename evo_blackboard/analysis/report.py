from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any


EVIDENCE_STATUSES = [
    "VERIFIED_CERTIFIED",
    "FORMAT_VALID",
    "VALIDATED",
    "PLAUSIBLE",
    "DRAFT",
    "REJECTED",
    "INCOMPLETE",
]

EVIDENCE_MEANINGS = {
    "VERIFIED_CERTIFIED": "Deterministic semantic checker accepted this record; benchmark candidates may be based on it.",
    "FORMAT_VALID": "Format validation passed, but semantic correctness is not certified.",
    "VALIDATED": "Syntactic validation passed, but semantic correctness is not certified.",
    "PLAUSIBLE": "Intermediate claim only; not ground truth.",
    "DRAFT": "Unvalidated intermediate artifact.",
    "REJECTED": "Invalid or failed artifact retained for audit only.",
    "INCOMPLETE": "Dependent artifact that cannot currently support a final claim.",
}

TYPE2_MEANINGS = {
    "provisional": "Open-ended Type 2 resolution with no external correctness label.",
    "human_adjudicated": "Resolution was reviewed by an external human adjudication record.",
    "empirically_tested": "Resolution has an attached external empirical test record.",
    "formally_checked": "Resolution has an attached formal check or certificate pointer.",
    "externally_verified": "Resolution has an attached external verifier record.",
    "rejected": "Resolution was externally rejected.",
    "inconclusive": "External adjudication did not settle the result.",
}

TYPE2_EXTERNAL = {"human_adjudicated", "empirically_tested", "formally_checked", "externally_verified"}


def load_report_data(summary_path: str | Path, trace_dir: str | Path | None = None) -> dict[str, Any]:
    summary_file = Path(summary_path)
    if not summary_file.exists():
        raise FileNotFoundError(
            f"summary JSON not found: {summary_file}. Create one with python -m evo_blackboard.experiments.smoke ... --output-dir <run-dir>"
        )
    summary = _load_json(summary_file)
    if not isinstance(summary, dict):
        raise ValueError(f"summary JSON must contain an object: {summary_file}")
    base = Path(trace_dir) if trace_dir is not None else summary_file.parent
    raw_paths = [str(path) for path in summary.get("trace_paths", []) if path is not None]
    trace_paths = [_resolve_trace_path(raw_path, base) for raw_path in raw_paths]
    if not trace_paths and trace_dir is not None:
        trace_paths = _discover_trace_files(base, exclude={summary_file.resolve()})
        raw_paths = [str(path) for path in trace_paths]
    traces = [
        _load_trace_entry(raw_paths[index] if index < len(raw_paths) else str(path), path)
        for index, path in enumerate(trace_paths)
    ]
    return {"summary_path": str(summary_file), "run_dir": str(base), "summary": summary, "traces": traces}


def load_report_data_from_run_dir(run_dir: str | Path) -> dict[str, Any]:
    run_path = Path(run_dir)
    if not run_path.exists():
        raise FileNotFoundError(f"run directory not found: {run_path}")
    if not run_path.is_dir():
        raise NotADirectoryError(f"run path is not a directory: {run_path}")
    summary_file = _find_summary_file(run_path)
    if summary_file is not None:
        return load_report_data(summary_file, trace_dir=run_path)
    traces = [_load_trace_entry(str(path), path) for path in _discover_trace_files(run_path, exclude=set())]
    return {
        "summary_path": None,
        "run_dir": str(run_path),
        "summary": _synthetic_summary(run_path, traces),
        "traces": traces,
    }


def write_html_report(summary_path: str | Path, output_path: str | Path, trace_dir: str | Path | None = None) -> Path:
    data = load_report_data(summary_path, trace_dir)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html_report(data), encoding="utf-8")
    return output


def write_html_report_from_run_dir(run_dir: str | Path, output_path: str | Path) -> Path:
    data = load_report_data_from_run_dir(run_dir)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html_report(data), encoding="utf-8")
    return output


def render_html_report(data: dict[str, Any]) -> str:
    summary = _map(data.get("summary"))
    trace_entries = [entry for entry in data.get("traces", []) if isinstance(entry, dict)]
    traces = [_map(entry.get("trace")) for entry in trace_entries if isinstance(entry.get("trace"), dict)]
    model = _model(summary, traces, trace_entries)
    css = """
:root { color-scheme: light; --bg:#f5f7fa; --panel:#fff; --ink:#18212f; --muted:#5b6677; --line:#d8dee8; --soft:#eef2f7; --blue:#1d5fd1; --green:#147a45; --amber:#9a5b00; --red:#a43434; --purple:#6954b8; --cyan:#116a7b; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
header { background:var(--panel); border-bottom:1px solid var(--line); padding:22px 28px 16px; }
main { display:grid; gap:18px; padding:20px 28px 36px; }
h1 { margin:0 0 8px; font-size:25px; line-height:1.2; }
h2 { margin:0 0 12px; font-size:18px; }
h3 { margin:16px 0 8px; font-size:15px; }
section { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th, td { border-bottom:1px solid var(--line); padding:8px 9px; text-align:left; vertical-align:top; }
th { color:var(--muted); font-weight:650; width:220px; }
thead th { width:auto; background:#f8fafc; color:var(--ink); }
pre { white-space:pre-wrap; overflow-wrap:anywhere; margin:0; background:#111827; color:#eef2ff; padding:11px; border-radius:6px; max-height:420px; overflow:auto; }
ul { margin:0; padding-left:20px; } li { margin:5px 0; }
details { border:1px solid var(--line); border-radius:7px; padding:9px 10px; background:#fbfcfe; }
details + details { margin-top:10px; } summary { cursor:pointer; font-weight:650; }
.subtle { color:var(--muted); } .unavailable { color:var(--muted); font-style:italic; }
.badge-row { display:flex; flex-wrap:wrap; gap:7px; align-items:center; }
.badge,.status-pill { display:inline-flex; align-items:center; border:1px solid var(--line); border-radius:999px; padding:3px 8px; font-size:12px; line-height:1.2; background:var(--soft); }
.live { background:#e8f6ee; color:var(--green); border-color:#b8dfc9; } .fake { background:#fff4e4; color:var(--amber); border-color:#edd2a5; } .type2 { background:#f0edff; color:var(--purple); border-color:#d7d0fb; } .transfer { background:#e7f7fa; color:var(--cyan); border-color:#b8e0e7; }
.metric-grid { display:grid; grid-template-columns:repeat(5,minmax(150px,1fr)); gap:10px; margin-top:12px; }
.metric { border:1px solid var(--line); border-radius:8px; padding:10px; background:#fbfcfe; min-height:82px; }
.metric .label { color:var(--muted); font-size:12px; margin-bottom:5px; } .metric .value { font-size:18px; font-weight:720; line-height:1.25; } .metric .note { color:var(--muted); font-size:12px; margin-top:5px; }
.grid-2 { display:grid; grid-template-columns:minmax(320px,1fr) minmax(320px,1fr); gap:16px; }
.diagram-box { border:1px solid var(--line); border-radius:7px; padding:10px; background:#fbfcfe; overflow-x:auto; }
.diagram-box svg { display:block; width:100%; height:auto; min-width:560px; }
.status-VERIFIED_CERTIFIED { background:#e8f6ee; color:var(--green); border-color:#b8dfc9; } .status-FORMAT_VALID,.status-VALIDATED { background:#eaf2ff; color:var(--blue); border-color:#bfd4fb; } .status-PLAUSIBLE,.status-DRAFT { background:#fff4e4; color:var(--amber); border-color:#edd2a5; } .status-REJECTED { background:#fdecec; color:var(--red); border-color:#f2c1c1; } .status-INCOMPLETE { background:#f1f3f6; color:var(--muted); border-color:var(--line); } .status-type2 { background:#f0edff; color:var(--purple); border-color:#d7d0fb; }
.trace-card summary { display:flex; flex-wrap:wrap; gap:8px; align-items:center; } .trace-meta { display:flex; flex-wrap:wrap; gap:8px; margin:8px 0 12px; }
.compact th,.compact td { padding:6px 7px; font-size:12px; }
@media (max-width:980px) { header,main { padding-left:16px; padding-right:16px; } .metric-grid,.grid-2 { grid-template-columns:1fr; } th { width:160px; } }
"""
    html_parts = [
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        f"<title>{_h('Evo-Blackboard Dashboard - ' + model['experiment_type'])}</title><style>{css}</style></head><body>",
        _header(model),
        "<main>",
        _outcome(model),
        _how_to_read(model),
        _diagrams(model),
        _identity(model, data),
        _results(model, summary),
        _trust(model),
        _champion(model),
        _generation(summary),
        _traces(data),
        "</main>",
        f"<script id=\"report-data\" type=\"application/json\">{_safe_json(data)}</script>",
        "</body></html>",
    ]
    return "\n".join(html_parts)


def _model(summary: dict[str, Any], traces: list[dict[str, Any]], trace_entries: list[dict[str, Any]]) -> dict[str, Any]:
    first = traces[0] if traces else {}
    manifest = _first_map(summary.get("worker_manifest"), first.get("worker_manifest"))
    provider_metadata = _first_map(summary.get("provider_metadata"), first.get("provider_metadata"))
    run_status = _first_map(summary.get("run_status"), first.get("run_status"))
    champion = _first_map(summary.get("champion_genome"), summary.get("source_champion"), first.get("genome"))
    experiment_type = _text(summary.get("experiment_type"), "trace_directory")
    completion_mode = _text(summary.get("completion_mode"), first.get("completion_mode"))
    family, split = _family_split(summary, traces)
    status_counts = _status_counts(traces)
    type2_counts = _type2_counts(summary, traces)
    is_type2 = "type2" in experiment_type.lower() or bool(type2_counts)
    is_transfer = "transfer" in experiment_type.lower()
    token_usage = _token_usage(summary, traces)
    accuracy = _held_out_accuracy(summary, traces, is_type2)
    baseline = _baseline(summary.get("baseline_budget"))
    node_count, edge_count = _genome_size(champion)
    verdict, trust, verified = _labels(summary, traces, status_counts, type2_counts, is_type2)
    caveats = _caveats(summary, trace_entries, is_type2, completion_mode)
    return {
        "summary": summary,
        "traces": traces,
        "trace_entries": trace_entries,
        "manifest": manifest,
        "champion": champion,
        "experiment_type": experiment_type,
        "completion_mode": completion_mode,
        "provider_mode": _text(provider_metadata.get("provider_mode"), completion_mode),
        "provider_metadata": provider_metadata,
        "run_status": run_status,
        "run_info": _map(summary.get("run_info")),
        "run_kind": _run_kind(experiment_type, completion_mode, is_type2, is_transfer),
        "family": family,
        "split": split,
        "seed": _text(summary.get("seed"), first.get("seed")),
        "model_tag": _text(summary.get("model_tag"), manifest.get("model_tag")),
        "prompt_version": _text(summary.get("prompt_version"), manifest.get("prompt_version")),
        "parser_version": _text(summary.get("parser_version"), manifest.get("parser_version")),
        "verifier_version": _text(summary.get("verifier_version"), manifest.get("verifier_version")),
        "decoding": _first_map(summary.get("decoding_parameters"), _decoding(manifest)),
        "token_usage": token_usage,
        "token_count_source": _text(summary.get("token_count_source"), first.get("token_count_source")),
        "held_out_accuracy": accuracy,
        "baseline": baseline,
        "status_counts": status_counts,
        "type2_status_counts": type2_counts,
        "is_type2": is_type2,
        "is_transfer": is_transfer,
        "verdict": verdict,
        "trust": trust,
        "verified_status": verified,
        "caveats": caveats,
        "node_count": node_count,
        "edge_count": edge_count,
        "trace_count": len(trace_entries),
        "missing_trace_count": len([entry for entry in trace_entries if entry.get("error")]),
    }


def _header(model: dict[str, Any]) -> str:
    badges = [
        _badge(model["provider_mode"], "live" if model["provider_mode"] in {"live_ollama", "live_api"} else "fake"),
        _badge(model["run_kind"], "type2" if model["is_type2"] else "transfer" if model["is_transfer"] else ""),
        _badge(f"family: {model['family']}"),
        _badge(f"split: {model['split']}"),
    ]
    return f"<header><h1>Evo-Blackboard Results Dashboard</h1><div class=\"subtle\">{_h(model['experiment_type'])}</div><div class=\"badge-row\" style=\"margin-top:10px\">{''.join(badges)}</div></header>"


def _outcome(model: dict[str, Any]) -> str:
    metrics = [
        ("Outcome", model["verdict"], model["verified_status"]),
        ("Trust status", model["trust"], "derived from recorded statuses"),
        ("Held-out accuracy", _percent(model["held_out_accuracy"]), "not reported for provisional Type 2" if model["held_out_accuracy"] is None else "from summary or trace metrics"),
        ("Token cost", _int_text(model["token_usage"].get("total")), f"{model['token_count_source']} counts"),
        ("Baseline", model["baseline"]["headline"], model["baseline"]["note"]),
        ("Caveats", f"{len(model['caveats'])} caveat(s)" if model["caveats"] else "none", "; ".join(model["caveats"][:2]) if model["caveats"] else "no major caveat recorded"),
    ]
    cards = "".join(f"<div class=\"metric\"><div class=\"label\">{_h(label)}</div><div class=\"value\">{_h(value)}</div><div class=\"note\">{_h(note)}</div></div>" for label, value, note in metrics)
    caveats = "".join(f"<li>{_h(item)}</li>" for item in model["caveats"]) or "<li>No dashboard-level caveats were detected in the available metadata.</li>"
    return f"<section><h2>Plain-Language Result</h2><p>{_h(model['verdict'])} {_h(model['trust'])}</p><div class=\"metric-grid\">{cards}</div><h3>Key Caveats</h3><ul>{caveats}</ul></section>"


def _how_to_read(model: dict[str, Any]) -> str:
    lines = [
        f"This is a passive report for {model['experiment_type']} using recorded {model['provider_mode']} artifacts.",
        f"The benchmark family is {model['family']} and the detected split is {model['split']}.",
        f"Worker configuration is identified by model {model['model_tag']}, prompt {model['prompt_version']}, parser {model['parser_version']}, and verifier {model['verifier_version']}.",
        "Certified benchmark claims require VERIFIED_CERTIFIED evidence and deterministic verification records.",
    ]
    if model["is_type2"]:
        lines.append("Type 2 resolutions are provisional unless their package status shows an external adjudication state.")
    if model["missing_trace_count"]:
        lines.append(f"{model['missing_trace_count']} listed trace file(s) could not be loaded; unavailable fields are shown explicitly.")
    return "<section><h2>How To Read This Run</h2><ul>" + "".join(f"<li>{_h(line)}</li>" for line in lines) + "</ul></section>"


def _diagrams(model: dict[str, Any]) -> str:
    legend = "".join(_status_pill(f"{status}: {model['status_counts'].get(status, 0)}") for status in EVIDENCE_STATUSES)
    legend += "".join(_status_pill(f"Type 2 {status}: {count}", type2=True) for status, count in sorted(model["type2_status_counts"].items()))
    return (
        '<section><h2>Experiment Diagrams</h2><div class="grid-2">'
        + f'<div><h3>Champion Communication Topology</h3><div class="diagram-box">{_topology_svg(model["champion"])}</div></div>'
        + f'<div><h3>Experiment Flow</h3><div class="diagram-box">{_flow_svg(model)}</div></div>'
        + f'</div><h3>Champion Visibility Graph</h3>{_visibility_graph_table(model["champion"])}'
        + f'<h3>Evidence Legend</h3><div class="badge-row">{legend}</div></section>'
    )


def _identity(model: dict[str, Any], data: dict[str, Any]) -> str:
    rows = [
        ("Experiment type", model["experiment_type"]),
        ("Run kind", model["run_kind"]),
        ("Benchmark family", model["family"]),
        ("Detected split", model["split"]),
        ("Seed", model["seed"]),
        ("Completion mode", model["completion_mode"]),
        ("Provider mode", model["provider_mode"]),
        ("Provider metadata", model["provider_metadata"]),
        ("Run status", model["run_status"]),
        ("Run info", model["run_info"]),
        ("Selection mode", model["summary"].get("selection_mode")),
        ("Model tag", model["model_tag"]),
        ("Prompt version", model["prompt_version"]),
        ("Parser version", model["parser_version"]),
        ("Verifier version", model["verifier_version"]),
        ("Decoding parameters", model["decoding"]),
        ("Worker manifest", model["manifest"]),
        ("Worker client config", model["summary"].get("worker_client_config")),
        ("Summary path", data.get("summary_path")),
        ("Run directory", data.get("run_dir")),
        ("Trace count", model["trace_count"]),
        ("Trace paths", [entry.get("path") for entry in model["trace_entries"]]),
    ]
    return "<section><h2>Experiment Identity</h2>" + _table(rows) + "</section>"


def _results(model: dict[str, Any], summary: dict[str, Any]) -> str:
    rows = [
        ("Success/failure status", model["verdict"]),
        ("Verified correctness status", model["verified_status"]),
        ("Held-out accuracy", _percent(model["held_out_accuracy"])),
        ("Held-out results", summary.get("held_out_results")),
        ("Token usage", model["token_usage"]),
        ("Token count source", model["token_count_source"]),
        ("Completion status", model["run_status"].get("completion_status")),
        ("Problem progress", {"completed": model["run_status"].get("completed_problem_count"), "total": model["run_status"].get("total_problem_count"), "phase": model["run_status"].get("current_phase")}),
        ("Baseline comparison", model["baseline"]["details"]),
        ("Metric records", summary.get("metrics")),
        ("Accuracy reported", summary.get("accuracy_reported")),
        ("Accuracy omitted reason", summary.get("accuracy_omitted_reason")),
    ]
    if model["is_type2"]:
        rows.extend([("Type 2 resolution packages", summary.get("type2_resolution_packages")), ("Adjudication statuses", summary.get("adjudication_statuses"))])
    return "<section><h2>Results And Metrics</h2>" + _table(rows) + "</section>"


def _trust(model: dict[str, Any]) -> str:
    status_rows = [[_status_pill(status), _int_text(model["status_counts"].get(status, 0)), EVIDENCE_MEANINGS[status]] for status in EVIDENCE_STATUSES]
    for status, count in sorted(model["status_counts"].items()):
        if status not in EVIDENCE_STATUSES:
            status_rows.append([_status_pill(status), _int_text(count), "Unrecognized legacy status preserved from source trace."])
    type2_rows = [[_status_pill(status, type2=True), _int_text(count), TYPE2_MEANINGS.get(status, "Unrecognized Type 2 status preserved from source artifact.")] for status, count in sorted(model["type2_status_counts"].items())]
    type2_table = "<h3>Type 2 External Adjudication States</h3>" + _html_table(["Status", "Count", "Meaning"], type2_rows, escape=False) if type2_rows else ""
    return "<section><h2>Trust And Evidence States</h2>" + f"<p>{_h(model['trust'])}</p>" + _html_table(["Evidence status", "Count", "Meaning"], status_rows, escape=False) + type2_table + "</section>"


def _champion(model: dict[str, Any]) -> str:
    genome = model["champion"]
    rows = [
        ("Genome ID", genome.get("genome_id")),
        ("Generation", genome.get("generation")),
        ("Node count", model["node_count"]),
        ("Directed edge count", model["edge_count"]),
        ("Node IDs", genome.get("node_ids")),
        ("Schedule", genome.get("schedule")),
        ("Read permissions", genome.get("read_permissions")),
        ("Write permissions", genome.get("write_permissions")),
        ("Evidence transition policy", genome.get("evidence_transition_policy")),
        ("Aggregation rules", genome.get("aggregation_rules")),
        ("Parent genome IDs", genome.get("parent_genome_ids")),
        ("Mutation metadata", genome.get("mutation_metadata")),
        ("Visibility adjacency", _adjacency(genome)),
    ]
    return "<section><h2>Champion Genome And Permissions</h2>" + _table(rows) + "</section>"


def _generation(summary: dict[str, Any]) -> str:
    records = summary.get("generation_records")
    if not records:
        return "<section><h2>Evolution Records</h2><p class=\"unavailable\">unavailable or not applicable</p></section>"
    return "<section><h2>Evolution Records</h2>" + _json_block(records) + "</section>"


def _traces(data: dict[str, Any]) -> str:
    entries = [entry for entry in data.get("traces", []) if isinstance(entry, dict)]
    if not entries:
        return "<section><h2>Trace Drill-Down</h2><p class=\"unavailable\">No trace paths were available.</p></section>"
    rendered = []
    for index, entry in enumerate(entries):
        trace = _map(entry.get("trace"))
        label = _trace_label(entry, index)
        if entry.get("error"):
            rendered.append("<details class=\"trace-card\">" + f"<summary>{_h(label)} {_badge('missing trace')}</summary>" + _table([("Path", entry.get("path")), ("Resolved path", entry.get("resolved_path")), ("Error", entry.get("error"))]) + "</details>")
            continue
        badges = [_badge(_trace_outcome(trace)), _badge(_text(_map(trace.get("problem")).get("family"))), _badge(f"tokens: {_int_text(_map(trace.get('token_usage')).get('total'))}")]
        overview = [
            ("Run ID", trace.get("run_id")),
            ("Seed", trace.get("seed")),
            ("Completion mode", trace.get("completion_mode")),
            ("Problem", trace.get("problem")),
            ("Token usage", trace.get("token_usage")),
            ("Token count source", trace.get("token_count_source")),
            ("Execution time ms", trace.get("execution_time_ms")),
            ("Baseline budget", trace.get("baseline_budget")),
            ("Final candidate", trace.get("final_candidate")),
            ("Type 2 resolution", trace.get("type2_resolution")),
            ("Adjudication records", trace.get("adjudication_records")),
            ("Worker manifest", trace.get("worker_manifest")),
        ]
        rendered.append(
            "<details class=\"trace-card\">"
            + f"<summary><span>{_h(label)}</span>{''.join(badges)}</summary><div class=\"trace-meta\">{''.join(badges)}</div>"
            + "<h3>Trace Overview</h3>" + _table(overview)
            + "<h3>Blackboard Records</h3>" + _records_table(trace.get("records"))
            + "<h3>Events, Prompts, Completions, Validation, Verification, And Aggregation</h3>" + _events_table(trace.get("events"))
            + "</details>"
        )
    return "<section><h2>Trace Drill-Down</h2>" + "".join(rendered) + "</section>"


def _topology_svg(genome: dict[str, Any]) -> str:
    nodes = [str(node) for node in genome.get("node_ids", [])]
    if not nodes:
        return _empty_svg("No genome topology was available.")
    adjacency = _adjacency(genome)
    width, height = 760, 430
    cx, cy = width / 2, height / 2
    radius = min(width, height) * 0.34
    node_radius = 28 if len(nodes) <= 8 else 23
    positions = {}
    for idx, node in enumerate(nodes):
        angle = 2 * math.pi * idx / max(len(nodes), 1) - math.pi / 2
        positions[node] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
    parts = [f'<svg role="img" aria-label="Directed topology graph with {len(nodes)} nodes" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg"><defs><marker id="topology-arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L8,3 z" fill="#5f6b7a" /></marker></defs><rect x="0" y="0" width="760" height="430" fill="#fbfcfe" />']
    for source, targets in adjacency.items():
        for target in _map(targets):
            if source not in positions or target not in positions:
                continue
            sx, sy = positions[source]
            tx, ty = positions[target]
            if source == target:
                parts.append(f'<path d="M {sx + node_radius:.1f} {sy - node_radius:.1f} C {sx + 78:.1f} {sy - 82:.1f}, {sx - 78:.1f} {sy - 82:.1f}, {sx - node_radius:.1f} {sy - node_radius:.1f}" fill="none" stroke="#5f6b7a" stroke-width="1.8" marker-end="url(#topology-arrow)" />')
                continue
            dx, dy = tx - sx, ty - sy
            length = max(math.hypot(dx, dy), 1.0)
            start_x = sx + dx / length * (node_radius + 2)
            start_y = sy + dy / length * (node_radius + 2)
            end_x = tx - dx / length * (node_radius + 8)
            end_y = ty - dy / length * (node_radius + 8)
            parts.append(f'<line x1="{start_x:.1f}" y1="{start_y:.1f}" x2="{end_x:.1f}" y2="{end_y:.1f}" stroke="#5f6b7a" stroke-width="1.8" marker-end="url(#topology-arrow)" />')
    for idx, node in enumerate(nodes, 1):
        x, y = positions[node]
        label = node if len(node) <= 14 else node[:11] + "..."
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{node_radius}" fill="#ffffff" stroke="#1d5fd1" stroke-width="2.2" /><title>{_h(node)}</title>')
        parts.append(_svg_text(x, y - 3, [label], size=12, weight="700"))
        parts.append(_svg_text(x, y + node_radius + 15, [f"{idx}. {label}"], size=11, fill="#5b6677"))
    edge_count = sum(len(_map(targets)) for targets in adjacency.values())
    parts.append(_svg_text(18, 24, [f"Nodes: {len(nodes)}", f"Directed edges: {edge_count}"], size=12, anchor="start"))
    parts.append("</svg>")
    return "".join(parts)


def _visibility_graph_table(genome: dict[str, Any]) -> str:
    edges = _visibility_edges(genome)
    if not edges:
        return '<p class="unavailable">No directed visibility edges are present in this champion genome.</p>'
    rows = [
        [_h(source), _h(target), _h(_text(weight))]
        for source, target, weight in edges
    ]
    return _html_table(["Source worker", "Readable by", "Weight"], rows, escape=False, css_class="compact")


def _visibility_edges(genome: dict[str, Any]) -> list[tuple[str, str, Any]]:
    adjacency = _adjacency(genome)
    edges = []
    for source in sorted(adjacency):
        targets = _map(adjacency.get(source))
        for target in sorted(targets):
            edges.append((str(source), str(target), targets[target]))
    return edges


def _flow_svg(model: dict[str, Any]) -> str:
    status_lines = [f"{status}: {count}" for status, count in model["status_counts"].items() if count][:2] or ["records unavailable"]
    final = "Type 2 package" if model["is_type2"] else "Candidate solution"
    verifier = "External adjudication" if model["is_type2"] else "Deterministic verification"
    boxes = [
        ("Problem input", [f"family: {model['family']}", f"split: {model['split']}"]),
        ("Worker rounds", [f"{model['node_count']} node(s)", f"{model['edge_count']} edge(s)"]),
        ("Blackboard", status_lines),
        ("Validation", [f"parser: {model['parser_version']}", "syntax reports logged"]),
        (verifier, [f"verifier: {model['verifier_version']}", model["verified_status"][:44]]),
        ("Aggregation", [final, model["verdict"][:44]]),
    ]
    xs = [28, 178, 328, 478, 628, 778]
    parts = ['<svg role="img" aria-label="Experiment flow diagram" viewBox="0 0 900 360" xmlns="http://www.w3.org/2000/svg"><defs><marker id="flow-arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L8,3 z" fill="#5f6b7a" /></marker></defs><rect x="0" y="0" width="900" height="360" fill="#fbfcfe" />']
    for idx, (title, lines) in enumerate(boxes):
        x = xs[idx]
        y = 64 if idx % 2 == 0 else 174
        parts.append(f'<rect x="{x}" y="{y}" width="124" height="104" rx="7" fill="#ffffff" stroke="#d8dee8" stroke-width="1.5" />')
        parts.append(_svg_text(x + 62, y + 24, [title], size=12, weight="700"))
        parts.append(_svg_text(x + 62, y + 52, _wrap_lines(lines, 24)[:3], size=10, fill="#5b6677"))
        if idx < len(boxes) - 1:
            nx = xs[idx + 1]
            ny = 64 if (idx + 1) % 2 == 0 else 174
            parts.append(f'<path d="M {x + 124} {y + 52} C {x + 146} {y + 52}, {nx - 22} {ny + 52}, {nx - 4} {ny + 52}" fill="none" stroke="#5f6b7a" stroke-width="1.8" marker-end="url(#flow-arrow)" />')
    parts.append(_svg_text(28, 316, ["All explanations are derived from stored summary and trace metadata; raw model text is escaped in drill-downs."], size=12, anchor="start", fill="#5b6677"))
    parts.append("</svg>")
    return "".join(parts)


def _records_table(records: Any) -> str:
    if not isinstance(records, list) or not records:
        return '<p class="unavailable">No blackboard records were present in this trace.</p>'
    rows = []
    for record in records:
        item = _map(record)
        rows.append([
            _h(_text(item.get("record_id"))),
            _h(_text(item.get("creator_node_id"))),
            _h(_text(item.get("artifact_type"))),
            _status_pill(_text(item.get("evidence_status"))),
            _h(_text(item.get("confidence"))),
            _h(_text(item.get("timestamp"))),
            _detail("content", item.get("content")),
            _detail("validation/dependencies", {"validation_state": item.get("validation_state"), "dependencies": item.get("dependencies"), "parent_ids": item.get("parent_ids")}),
        ])
    return _html_table(["Record ID", "Creator", "Artifact", "Status", "Confidence", "Timestamp", "Content", "Validation / Dependencies"], rows, escape=False, css_class="compact")


def _events_table(events: Any) -> str:
    if not isinstance(events, list) or not events:
        return '<p class="unavailable">No trace events were present in this trace.</p>'
    rows = []
    for event in events:
        item = _map(event)
        payload = _map(item.get("payload"))
        headline = payload.get("record_id") or payload.get("selected_candidate") or payload.get("node_id") or payload.get("status")
        rows.append([_h(_text(item.get("step"))), _h(_text(item.get("event_type"))), _h(_text(headline)), _detail("payload", payload)])
    return _html_table(["Step", "Event", "Record / Selection / Node", "Payload"], rows, escape=False, css_class="compact")


def _table(rows: list[tuple[str, Any]]) -> str:
    return _html_table(["Field", "Value"], [[_h(key), _value(value)] for key, value in rows], escape=False)


def _html_table(headers: list[str], rows: list[list[Any]], *, escape: bool = True, css_class: str = "") -> str:
    head = "".join(f"<th>{_h(header)}</th>" for header in headers)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{_h(cell) if escape else cell}</td>" for cell in row) + "</tr>")
    cls = f' class="{_h(css_class)}"' if css_class else ""
    return f"<table{cls}><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _value(value: Any) -> str:
    if value is None or value == "":
        return '<span class="unavailable">unavailable</span>'
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return _json_block(value)
    return _h(value)


def _json_block(value: Any) -> str:
    return f"<pre>{_h(_json_text(value))}</pre>"


def _detail(label: str, value: Any) -> str:
    return f"<details><summary>{_h(label)}</summary>{_json_block(value)}</details>"


def _badge(label: Any, kind: str = "") -> str:
    return f'<span class="badge {kind}">{_h(_text(label))}</span>'


def _status_pill(status: Any, *, type2: bool = False) -> str:
    raw = _text(status)
    klass = "status-type2" if type2 else "status-" + "".join(ch if ch.isalnum() or ch in "_-" else "-" for ch in raw.split(":", 1)[0])
    return f'<span class="status-pill {klass}">{_h(raw)}</span>'


def _labels(summary: dict[str, Any], traces: list[dict[str, Any]], counts: dict[str, int], type2_counts: dict[str, int], is_type2: bool) -> tuple[str, str, str]:
    if is_type2:
        external = sum(count for status, count in type2_counts.items() if status in TYPE2_EXTERNAL)
        rejected = type2_counts.get("rejected", 0)
        provisional = type2_counts.get("provisional", 0)
        if external:
            return (f"Externally adjudicated Type 2 output ({external} package(s))", "External adjudication is recorded, but this remains separate from benchmark certification.", "externally adjudicated Type 2 status")
        if rejected:
            return (f"Rejected Type 2 output ({rejected} package(s))", "The resolution package records an external or aggregation-level rejection.", "not certified")
        return (f"Provisional Type 2 output ({provisional or sum(type2_counts.values())} package(s))", "Type 2 output is provisional and must not be read as verified benchmark correctness.", "provisional, not VERIFIED_CERTIFIED")
    results = summary.get("held_out_results")
    if isinstance(results, list) and results:
        verdict = f"{sum(1 for item in results if bool(item))}/{len(results)} held-out trace(s) produced a final candidate"
    elif traces:
        verdict = f"{sum(1 for trace in traces if trace.get('final_candidate'))}/{len(traces)} loaded trace(s) produced a final candidate"
    else:
        verdict = "No loaded trace result is available"
    if counts.get("VERIFIED_CERTIFIED", 0):
        return (verdict, "Final benchmark candidates are supported by VERIFIED_CERTIFIED records where present.", f"{counts.get('VERIFIED_CERTIFIED', 0)} VERIFIED_CERTIFIED record(s)")
    if counts.get("FORMAT_VALID", 0) or counts.get("VALIDATED", 0):
        return (verdict, "Only syntactically validated records were found; semantic certification is absent.", "validated but not certified")
    return (verdict, "No certified or validated evidence was found in the loaded traces.", "not certified")


def _caveats(summary: dict[str, Any], entries: list[dict[str, Any]], is_type2: bool, completion_mode: str) -> list[str]:
    caveats = []
    if completion_mode == "fake":
        caveats.append("Fake-completion smoke mode tests system behavior, not model capability.")
    if is_type2 and summary.get("accuracy_reported") is False:
        caveats.append(_text(summary.get("accuracy_omitted_reason"), "Type 2 accuracy is omitted without external adjudication labels."))
    if not summary.get("worker_manifest"):
        caveats.append("Worker manifest is unavailable in this summary; some older artifacts may lack fixed-model metadata.")
    if not summary.get("trace_paths") and entries:
        caveats.append("Trace paths were discovered from the run directory rather than listed in the summary.")
    missing = [entry for entry in entries if entry.get("error")]
    if missing:
        caveats.append(f"{len(missing)} trace file(s) could not be loaded.")
    if summary.get("token_count_source") == "estimated":
        caveats.append("Token cost uses local estimates rather than provider token counts.")
    return caveats


def _run_kind(experiment_type: str, completion_mode: str, is_type2: bool, is_transfer: bool) -> str:
    if is_type2:
        return "Type 2"
    if is_transfer:
        return "transfer"
    if completion_mode == "live_ollama":
        return "live-Ollama"
    if completion_mode == "live_api":
        return "live-API"
    if completion_mode == "fake":
        return "fake-completion"
    return "unavailable"


def _token_usage(summary: dict[str, Any], traces: list[dict[str, Any]]) -> dict[str, int | None]:
    keys = ("prompt", "completion", "total", "api_attempts")
    usage = _map(summary.get("token_usage"))
    if usage:
        return {key: _int_or_none(usage.get(key)) for key in keys}
    totals = {key: 0 for key in keys}
    found = False
    for trace in traces:
        usage = _map(trace.get("token_usage"))
        for key in totals:
            value = _int_or_none(usage.get(key))
            if value is not None:
                totals[key] += value
                found = True
    return totals if found else {key: None for key in keys}


def _held_out_accuracy(summary: dict[str, Any], traces: list[dict[str, Any]], is_type2: bool) -> float | None:
    if summary.get("accuracy_reported") is False or is_type2:
        return None
    results = summary.get("held_out_results")
    if isinstance(results, list) and results:
        return sum(1.0 for item in results if bool(item)) / len(results)
    metrics = summary.get("metrics")
    if isinstance(metrics, list):
        values = [item.get("held_out_accuracy") for item in metrics if isinstance(item, dict) and isinstance(item.get("held_out_accuracy"), (int, float))]
        if values:
            return sum(float(value) for value in values) / len(values)
    if traces:
        return sum(1.0 for trace in traces if trace.get("final_candidate")) / len(traces)
    return None


def _baseline(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, list) or not raw:
        return {"headline": "unavailable", "note": "no baseline records", "details": raw}
    scores = [item.get("final_score") for item in raw if isinstance(item, dict) and isinstance(item.get("final_score"), (int, float))]
    comparable = [item for item in raw if isinstance(item, dict) and item.get("comparable") is True]
    avg = sum(float(score) for score in scores) / len(scores) if scores else None
    return {
        "headline": _percent(avg),
        "note": f"{len(comparable)}/{len(raw)} comparable baseline record(s)",
        "details": {"average_final_score": avg, "record_count": len(raw), "comparable_count": len(comparable), "raw_records": raw},
    }


def _status_counts(traces: list[dict[str, Any]]) -> dict[str, int]:
    counts = {status: 0 for status in EVIDENCE_STATUSES}
    for trace in traces:
        records = trace.get("records") if isinstance(trace.get("records"), list) else []
        for record in records:
            status = _text(_map(record).get("evidence_status"))
            counts[status] = counts.get(status, 0) + 1
    return counts


def _type2_counts(summary: dict[str, Any], traces: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for package in _type2_packages(summary, traces):
        status = _text(package.get("status"))
        if status != "unavailable":
            counts[status] = counts.get(status, 0) + 1
    return counts


def _type2_packages(summary: dict[str, Any], traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    packages = []
    if isinstance(summary.get("type2_resolution_packages"), list):
        packages.extend(_map(item) for item in summary["type2_resolution_packages"] if isinstance(item, dict))
    for trace in traces:
        if isinstance(trace.get("type2_resolution"), dict):
            packages.append(trace["type2_resolution"])
    unique = {}
    for package in packages:
        unique[package.get("resolution_id") or _json_text(package)] = package
    return list(unique.values())


def _family_split(summary: dict[str, Any], traces: list[dict[str, Any]]) -> tuple[str, str]:
    families = set()
    splits = set()
    benchmark = _map(summary.get("benchmark"))
    if benchmark.get("family"):
        families.add(str(benchmark["family"]))
    for trace in traces:
        problem = _map(trace.get("problem"))
        if problem.get("family"):
            families.add(str(problem["family"]))
        raw_input = _map(problem.get("raw_input"))
        if raw_input.get("split_label"):
            splits.add(str(raw_input["split_label"]))
        problem_id = str(problem.get("problem_id", ""))
        if "held" in problem_id:
            splits.add("held-out")
        elif "evolution" in problem_id or "_train" in problem_id:
            splits.add("evolution")
    experiment_type = _text(summary.get("experiment_type"), "")
    if not families:
        if "graph_coloring" in experiment_type:
            families.add("graph_coloring")
        elif "gpqa" in experiment_type:
            families.add("gpqa")
        elif "type2" in experiment_type:
            families.add("open_ended")
    if not splits and summary.get("held_out_results") is not None:
        splits.add("held-out")
    return _join(families), _join(splits)


def _genome_size(genome: dict[str, Any]) -> tuple[int, int]:
    nodes = genome.get("node_ids")
    adjacency = _adjacency(genome)
    return (len(nodes) if isinstance(nodes, list) else 0, sum(len(_map(targets)) for targets in adjacency.values()))


def _adjacency(genome: dict[str, Any]) -> dict[str, Any]:
    return _map(_map(genome.get("visibility_graph")).get("adjacency"))


def _trace_outcome(trace: dict[str, Any]) -> str:
    if trace.get("final_candidate"):
        return "final candidate"
    package = _map(trace.get("type2_resolution"))
    if package:
        return f"Type 2 {package.get('status', 'unavailable')}"
    return "no final candidate"


def _trace_label(entry: dict[str, Any], index: int) -> str:
    return _text(_map(entry.get("trace")).get("run_id"), entry.get("path"), f"trace {index + 1}")


def _find_summary_file(run_dir: Path) -> Path | None:
    candidates = []
    preferred = run_dir / "summary.json"
    if preferred.exists():
        candidates.append(preferred)
    candidates.extend(path for path in sorted(run_dir.glob("*summary*.json")) if path != preferred)
    for candidate in candidates:
        try:
            payload = _load_json(candidate)
        except Exception:
            continue
        if isinstance(payload, dict) and ({"experiment_type", "trace_paths", "champion_genome", "type2_resolution_packages"} & set(payload)):
            return candidate
    return None


def _discover_trace_files(run_dir: Path, *, exclude: set[Path]) -> list[Path]:
    traces = []
    for path in sorted(run_dir.glob("*.json")):
        if path.resolve() in exclude:
            continue
        try:
            payload = _load_json(path)
        except Exception:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("run_id"), str) and ("records" in payload or "events" in payload or "problem" in payload):
            traces.append(path)
    return traces


def _load_trace_entry(raw_path: str, resolved: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {"path": str(raw_path), "resolved_path": str(resolved)}
    if not resolved.exists():
        entry["error"] = f"trace file not found: {resolved}"
        return entry
    try:
        trace = _load_json(resolved)
    except Exception as exc:
        entry["error"] = f"could not parse trace JSON: {exc}"
        return entry
    if not isinstance(trace, dict):
        entry["error"] = "trace JSON did not contain an object"
        return entry
    entry["trace"] = trace
    return entry


def _synthetic_summary(run_dir: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    traces = [_map(entry.get("trace")) for entry in entries if isinstance(entry.get("trace"), dict)]
    first = traces[0] if traces else {}
    manifest = _map(first.get("worker_manifest"))
    packages = [trace.get("type2_resolution") for trace in traces if isinstance(trace.get("type2_resolution"), dict)]
    summary: dict[str, Any] = {
        "experiment_type": "trace_directory",
        "completion_mode": first.get("completion_mode"),
        "seed": first.get("seed"),
        "worker_manifest": manifest,
        "provider_metadata": first.get("provider_metadata"),
        "run_status": first.get("run_status"),
        "worker_client_config": first.get("worker_client_config"),
        "model_tag": manifest.get("model_tag"),
        "prompt_version": manifest.get("prompt_version"),
        "parser_version": manifest.get("parser_version"),
        "verifier_version": manifest.get("verifier_version"),
        "decoding_parameters": _decoding(manifest),
        "champion_genome": first.get("genome"),
        "trace_paths": [entry.get("path") for entry in entries],
        "token_usage": _token_usage({}, traces),
        "token_count_source": first.get("token_count_source"),
        "source_note": f"Synthetic summary generated for trace-only run directory {run_dir}.",
    }
    if packages:
        summary["type2_resolution_packages"] = packages
        summary["accuracy_reported"] = False
        summary["accuracy_omitted_reason"] = "Trace-only Type 2 artifacts have no held-out accuracy without external labels."
    else:
        summary["held_out_results"] = [trace.get("final_candidate") is not None for trace in traces]
    return summary


def _resolve_trace_path(raw_path: str, base: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute() and path.exists():
        return path
    if path.exists():
        return path
    candidate = base / path
    if candidate.exists():
        return candidate
    return base / path.name


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_json(data: dict[str, Any]) -> str:
    return _json_text(data, compact=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _json_text(value: Any, *, compact: bool = False) -> str:
    kwargs = {"sort_keys": True}
    if not compact:
        kwargs["indent"] = 2
    try:
        return json.dumps(value, **kwargs)
    except TypeError:
        return json.dumps(value, default=str, **kwargs)


def _map(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _first_map(*values: Any) -> dict[str, Any]:
    for value in values:
        if isinstance(value, dict) and value:
            return value
    return {}


def _decoding(manifest: dict[str, Any]) -> dict[str, Any]:
    return {key: manifest[key] for key in ("temperature", "top_p", "seed") if manifest.get(key) is not None}


def _text(*values: Any) -> str:
    for value in values:
        if value is not None and value != "":
            return str(value)
    return "unavailable"


def _join(values: set[str]) -> str:
    clean = sorted(value for value in values if value)
    return ", ".join(clean) if clean else "unavailable"


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _int_text(value: Any) -> str:
    parsed = _int_or_none(value)
    return "unavailable" if parsed is None else f"{parsed:,}"


def _percent(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "unavailable"
    return f"{float(value) * 100:.1f}%"


def _h(value: Any) -> str:
    return html.escape(_text(value), quote=True)


def _wrap_lines(lines: list[str], width: int) -> list[str]:
    wrapped = []
    for line in lines:
        text = str(line)
        while len(text) > width:
            split_at = text.rfind(" ", 0, width)
            if split_at <= 0:
                split_at = width
            wrapped.append(text[:split_at])
            text = text[split_at:].strip()
        wrapped.append(text)
    return wrapped


def _svg_text(x: float, y: float, lines: list[str], *, size: int = 12, weight: str = "500", fill: str = "#18212f", anchor: str = "middle") -> str:
    tspans = []
    for index, line in enumerate(lines):
        dy = 0 if index == 0 else size + 3
        tspans.append(f'<tspan x="{x:.1f}" dy="{dy}">{_h(line)}</tspan>')
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{_h(weight)}" fill="{_h(fill)}" text-anchor="{_h(anchor)}" dominant-baseline="middle">{"".join(tspans)}</text>'


def _empty_svg(message: str) -> str:
    return '<svg role="img" aria-label="Unavailable diagram" viewBox="0 0 760 220" xmlns="http://www.w3.org/2000/svg"><rect x="0" y="0" width="760" height="220" fill="#fbfcfe" />' + _svg_text(380, 110, [message], size=14, fill="#5b6677") + "</svg>"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a self-contained explanatory Evo-Blackboard HTML dashboard.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--summary", help="Path to experiment summary JSON")
    source.add_argument("--run-dir", help="Run directory containing summary/traces, or trace JSON files only")
    parser.add_argument("--output", required=True, help="Path to write dashboard HTML")
    parser.add_argument("--trace-dir", help="Directory used to resolve relative trace paths when --summary is used")
    args = parser.parse_args()
    if args.run_dir:
        output = write_html_report_from_run_dir(args.run_dir, args.output)
    else:
        output = write_html_report(args.summary, args.output, args.trace_dir)
    print(str(output))


if __name__ == "__main__":
    main()
