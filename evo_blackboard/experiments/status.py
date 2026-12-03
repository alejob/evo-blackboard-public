from __future__ import annotations

import html
import json
import queue
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from evo_blackboard.genomes.contracts import CompletionMode, ProviderRuntimeMetadata, RunStatusSnapshot


_MILESTONE_EVENTS = frozenset(
    {
        "run_started",
        "generation_completed",
        "baseline_started",
        "baseline_problem_completed",
        "baseline_completed",
        "run_finished",
        "run_failed",
    }
)


def _format_duration(milliseconds: float | int | None) -> str:
    total_seconds = max(0, int(float(milliseconds or 0.0) / 1000.0))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes:d}m {seconds:02d}s"
    return f"{seconds:d}s"


def _progress_values(event: dict[str, Any]) -> tuple[int, int, float, float | None]:
    completed = int(event.get("completed_problem_count") or 0)
    total = int(event.get("total_problem_count") or 0)
    elapsed_ms = float(event.get("elapsed_ms") or 0.0)
    percent = 100.0 * completed / total if total > 0 else 0.0
    eta_ms: float | None = None
    if completed > 0 and total > completed and elapsed_ms > 0.0:
        eta_ms = elapsed_ms * (total - completed) / completed
    return completed, total, percent, eta_ms


def render_progress_html(event: dict[str, Any]) -> str:
    """Render a small self-refreshing viewer from orchestration metadata only."""

    completed, total, percent, eta_ms = _progress_values(event)
    phase_completed = event.get("phase_completed_units")
    phase_total = event.get("phase_total_units")
    phase_percent: float | None = None
    if isinstance(phase_completed, (int, float)) and isinstance(
        phase_total, (int, float)
    ) and phase_total > 0:
        phase_percent = 100.0 * float(phase_completed) / float(phase_total)
    rows = [
        ("Status", event.get("completion_status")),
        ("Phase", event.get("current_phase")),
        ("Latest event", event.get("event_type")),
        ("Problems", f"{completed:,} / {total:,}"),
        ("Generation", event.get("generation")),
        ("Elapsed", _format_duration(event.get("elapsed_ms"))),
        ("ETA", _format_duration(eta_ms) if eta_ms is not None else "pending"),
        ("Provider", event.get("provider_mode")),
        ("Last update (UTC)", event.get("recorded_at_utc")),
    ]
    if phase_percent is not None:
        rows.extend(
            [
                (
                    "Current phase",
                    f"{float(phase_completed):,.0f} / {float(phase_total):,.0f} "
                    f"{event.get('phase_unit') or 'units'}",
                ),
                ("Phase ETA", _format_duration(event.get("phase_eta_ms"))),
            ]
        )
    for key, label in (
        ("baseline_active_problem_count", "Active solo problems"),
        ("baseline_completed_problem_count", "Completed solo problems"),
        ("baseline_attempts_completed", "Solo attempts"),
        ("baseline_tokens_used", "Solo tokens"),
        ("baseline_token_budget_total", "Solo token ceiling"),
    ):
        if event.get(key) is not None:
            value = event[key]
            rows.append((label, f"{value:,}" if isinstance(value, int) else value))
    table = "".join(
        "<tr><th>{}</th><td>{}</td></tr>".format(
            html.escape(str(label)),
            html.escape("" if value is None else str(value)),
        )
        for label, value in rows
    )
    phase_bar = ""
    if phase_percent is not None:
        phase_bar = f"""
        <h2>Current phase</h2>
        <div class="bar"><span style="width:{min(100.0, phase_percent):.3f}%"></span></div>
        <p>{phase_percent:.2f}%</p>
        """
    compact_event = {
        key: value
        for key, value in event.items()
        if key not in {"provider_metadata"}
    }
    raw = html.escape(json.dumps(compact_event, indent=2, sort_keys=True, default=str))
    title = html.escape(str(event.get("experiment_type") or "Evo-Blackboard run"))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="2">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} progress</title>
  <style>
    :root {{ color-scheme: dark; font-family: system-ui, sans-serif; }}
    body {{ max-width: 900px; margin: 2rem auto; padding: 0 1rem; background:#111827; color:#e5e7eb; }}
    h1 {{ margin-bottom:.2rem; }} .muted {{ color:#9ca3af; }}
    .bar {{ height:1.25rem; background:#374151; border-radius:999px; overflow:hidden; }}
    .bar span {{ display:block; height:100%; background:#22c55e; }}
    table {{ width:100%; border-collapse:collapse; margin:1rem 0; }}
    th,td {{ text-align:left; padding:.55rem; border-bottom:1px solid #374151; }}
    th {{ width:42%; color:#9ca3af; }}
    pre {{ white-space:pre-wrap; overflow-wrap:anywhere; background:#0b1220; padding:1rem; border-radius:.5rem; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p class="muted">Auto-refreshes every two seconds. It reports deterministic orchestration metadata only.</p>
  <h2>Overall progress</h2>
  <div class="bar"><span style="width:{min(100.0, percent):.3f}%"></span></div>
  <p>{percent:.2f}%</p>
  {phase_bar}
  <table>{table}</table>
  <details><summary>Latest structured event</summary><pre>{raw}</pre></details>
</body>
</html>
"""


class _AsyncProgressWriter:
    """Persist progress without putting filesystem latency on worker threads."""

    def __init__(
        self,
        output_dir: Path,
        *,
        flush_interval_seconds: float = 0.5,
        viewer_interval_seconds: float = 1.0,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = output_dir / "progress.jsonl"
        self.snapshot_path = output_dir / "progress.json"
        self.viewer_path = output_dir / "progress.html"
        self.flush_interval_seconds = flush_interval_seconds
        self.viewer_interval_seconds = viewer_interval_seconds
        self._queue: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._closed = False
        self._close_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run,
            name=f"progress-writer-{output_dir.name}",
            daemon=True,
        )
        self._thread.start()

    def submit(self, serialized_event: str) -> None:
        if not self._closed:
            self._queue.put(serialized_event)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        self._thread.join(timeout=10.0)

    @staticmethod
    def _write_atomic(path: Path, content: str) -> None:
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)

    def _persist_snapshot(self, serialized_event: str) -> None:
        event = json.loads(serialized_event)
        self._write_atomic(
            self.snapshot_path,
            json.dumps(event, indent=2, sort_keys=True, default=str) + "\n",
        )
        self._write_atomic(self.viewer_path, render_progress_html(event))

    def _run(self) -> None:
        latest: str | None = None
        pending = False
        stop_requested = False
        last_viewer_write = 0.0
        with self.log_path.open("a", encoding="utf-8", buffering=262_144) as handle:
            while True:
                try:
                    item = self._queue.get(timeout=self.flush_interval_seconds)
                except queue.Empty:
                    item = ""
                if item is None:
                    stop_requested = True
                elif item:
                    handle.write(item + "\n")
                    latest = item
                    pending = True
                    try:
                        milestone = (
                            json.loads(item).get("event_type") in _MILESTONE_EVENTS
                        )
                    except json.JSONDecodeError:  # pragma: no cover - internal serialization
                        milestone = False
                    now = time.monotonic()
                    if milestone or now - last_viewer_write >= self.viewer_interval_seconds:
                        handle.flush()
                        self._persist_snapshot(item)
                        last_viewer_write = now
                        pending = False
                if stop_requested:
                    while True:
                        try:
                            queued = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        if queued is None:
                            continue
                        handle.write(queued + "\n")
                        latest = queued
                        pending = True
                    handle.flush()
                    if latest is not None:
                        self._persist_snapshot(latest)
                    break
                if not item and pending:
                    handle.flush()
                    if latest is not None:
                        self._persist_snapshot(latest)
                        last_viewer_write = time.monotonic()
                    pending = False


class RunStatusReporter:
    def __init__(
        self,
        *,
        experiment_type: str,
        benchmark_family: str,
        split: str,
        seed: int,
        worker_count: int,
        provider_metadata: ProviderRuntimeMetadata,
        output_dir: str | Path,
        total_problem_count: int,
        summary_path: str | Path | None = None,
        dashboard_path: str | Path | None = None,
        population_size: int | None = None,
        generations: int | None = None,
        selection_mode: str | None = None,
        stream: TextIO | None = None,
        persist_progress: bool = True,
    ) -> None:
        self.experiment_type = experiment_type
        self.benchmark_family = benchmark_family
        self.split = split
        self.seed = seed
        self.worker_count = worker_count
        self.provider_metadata = provider_metadata
        self.output_dir = str(output_dir)
        self.total_problem_count = max(0, int(total_problem_count))
        self.summary_path = str(summary_path) if summary_path is not None else None
        self.dashboard_path = str(dashboard_path) if dashboard_path is not None else None
        self.population_size = population_size
        self.generations = generations
        self.selection_mode = selection_mode
        self.stream = stream if stream is not None else sys.stderr
        self.started_at = time.perf_counter()
        self.completed_problem_count = 0
        self.current_phase = "initialization"
        self.last_completed_trace_path: str | None = None
        self.generation: int | None = None
        self.round_index: int | None = None
        self.completion_status = "initializing"
        self.events: list[dict[str, Any]] = []
        self._emit_lock = threading.RLock()
        self._progress_writer = (
            _AsyncProgressWriter(Path(self.output_dir))
            if persist_progress
            else None
        )
        self.progress_log_path = (
            str(self._progress_writer.log_path)
            if self._progress_writer is not None
            else None
        )
        self.progress_snapshot_path = (
            str(self._progress_writer.snapshot_path)
            if self._progress_writer is not None
            else None
        )
        self.progress_viewer_path = (
            str(self._progress_writer.viewer_path)
            if self._progress_writer is not None
            else None
        )

    @property
    def provider_mode(self) -> CompletionMode:
        return self.provider_metadata.provider_mode

    def start(self) -> dict[str, Any]:
        self.completion_status = "running"
        return self.emit("run_started", current_phase="initialization")

    def progress(
        self,
        event_type: str,
        *,
        current_phase: str | None = None,
        completed_problem_count: int | None = None,
        generation: int | None = None,
        round_index: int | None = None,
        last_completed_trace_path: str | Path | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        if current_phase is not None:
            self.current_phase = current_phase
        if completed_problem_count is not None:
            self.completed_problem_count = max(0, int(completed_problem_count))
        if generation is not None:
            self.generation = generation
        if round_index is not None:
            self.round_index = round_index
        if last_completed_trace_path is not None:
            self.last_completed_trace_path = str(last_completed_trace_path)
        return self.emit(event_type, **fields)

    def finish(
        self,
        *,
        completion_status: str = "completed",
        summary_path: str | Path | None = None,
        dashboard_path: str | Path | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        with self._emit_lock:
            self.current_phase = "completed" if completion_status == "completed" else "failed"
            self.completion_status = completion_status
            if summary_path is not None:
                self.summary_path = str(summary_path)
            if dashboard_path is not None:
                self.dashboard_path = str(dashboard_path)
            event = self.emit("run_finished", **fields)
            self.close()
            return event

    def close(self) -> None:
        if self._progress_writer is not None:
            self._progress_writer.close()

    def snapshot(self) -> RunStatusSnapshot:
        return RunStatusSnapshot(
            current_phase=self.current_phase,
            completed_problem_count=self.completed_problem_count,
            total_problem_count=self.total_problem_count,
            generation=self.generation,
            round_index=self.round_index,
            provider_mode=self.provider_mode,
            elapsed_ms=(time.perf_counter() - self.started_at) * 1000.0,
            last_completed_trace_path=self.last_completed_trace_path,
            output_dir=self.output_dir,
            summary_path=self.summary_path,
            dashboard_path=self.dashboard_path,
            completion_status=self.completion_status,
        )

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        with self._emit_lock:
            snapshot = self.snapshot().model_dump(mode="json")
            event = {
                "event_type": event_type,
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "experiment_type": self.experiment_type,
                "benchmark_family": self.benchmark_family,
                "split": self.split,
                "seed": self.seed,
                "worker_count": self.worker_count,
                "population_size": self.population_size,
                "generations": self.generations,
                "selection_mode": self.selection_mode,
                "provider_metadata": self.provider_metadata.model_dump(mode="json"),
                "progress_log_path": self.progress_log_path,
                "progress_snapshot_path": self.progress_snapshot_path,
                "progress_viewer_path": self.progress_viewer_path,
                **snapshot,
                **fields,
            }
            serialized = json.dumps(event, sort_keys=True, default=str)
            self.events.append(event)
            if self._progress_writer is not None:
                self._progress_writer.submit(serialized)
            print("EVO_STATUS " + serialized, file=self.stream, flush=True)
            return event

    def run_info(self) -> dict[str, Any]:
        return {
            "experiment_type": self.experiment_type,
            "benchmark_family": self.benchmark_family,
            "split": self.split,
            "seed": self.seed,
            "worker_count": self.worker_count,
            "population_size": self.population_size,
            "generations": self.generations,
            "selection_mode": self.selection_mode,
            "provider_mode": self.provider_mode,
            "model_manifest": self.provider_metadata.model_dump(mode="json"),
            "output_dir": self.output_dir,
            "summary_path": self.summary_path,
            "dashboard_path": self.dashboard_path,
            "progress_log_path": self.progress_log_path,
            "progress_snapshot_path": self.progress_snapshot_path,
            "progress_viewer_path": self.progress_viewer_path,
        }
