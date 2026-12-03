from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


def read_latest_progress(run_dir: str | Path) -> dict[str, Any]:
    run_path = Path(run_dir)
    snapshot_path = run_path / "progress.json"
    if snapshot_path.is_file():
        return json.loads(snapshot_path.read_text(encoding="utf-8"))
    log_path = run_path / "progress.jsonl"
    if not log_path.is_file():
        raise FileNotFoundError(
            f"no progress.json or progress.jsonl found under {run_path}"
        )
    latest = ""
    with log_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                latest = line
    if not latest:
        raise ValueError(f"progress log is empty: {log_path}")
    return json.loads(latest)


def _duration(milliseconds: Any) -> str:
    seconds = max(0, int(float(milliseconds or 0.0) / 1000.0))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _bar(completed: float, total: float, *, width: int = 32) -> str:
    ratio = max(0.0, min(1.0, completed / total)) if total > 0 else 0.0
    filled = int(width * ratio)
    return f"[{'#' * filled}{'-' * (width - filled)}] {100.0 * ratio:6.2f}%"


def format_progress(event: dict[str, Any]) -> str:
    completed = int(event.get("completed_problem_count") or 0)
    total = int(event.get("total_problem_count") or 0)
    elapsed_ms = float(event.get("elapsed_ms") or 0.0)
    eta_ms = (
        elapsed_ms * (total - completed) / completed
        if 0 < completed < total
        else 0.0
    )
    lines = [
        f"{event.get('experiment_type', 'run')} | {event.get('completion_status', 'unknown')}",
        (
            f"phase={event.get('current_phase')} "
            f"event={event.get('event_type')} "
            f"generation={event.get('generation')}"
        ),
        _bar(completed, total),
        (
            f"problems={completed:,}/{total:,} "
            f"elapsed={_duration(elapsed_ms)} "
            f"eta={_duration(eta_ms) if eta_ms else 'pending'}"
        ),
    ]
    phase_completed = event.get("phase_completed_units")
    phase_total = event.get("phase_total_units")
    if isinstance(phase_completed, (int, float)) and isinstance(
        phase_total, (int, float)
    ) and phase_total > 0:
        lines.extend(
            [
                _bar(float(phase_completed), float(phase_total)),
                (
                    f"phase_progress={phase_completed:,.0f}/{phase_total:,.0f} "
                    f"{event.get('phase_unit') or 'units'} "
                    f"phase_eta={_duration(event.get('phase_eta_ms'))}"
                ),
            ]
        )
    if event.get("baseline_attempts_completed") is not None:
        lines.append(
            "solo: "
            f"active={event.get('baseline_active_problem_count', 0)} "
            f"completed={event.get('baseline_completed_problem_count', 0)} "
            f"attempts={int(event.get('baseline_attempts_completed', 0)):,} "
            f"tokens={int(event.get('baseline_tokens_used', 0)):,}"
        )
    lines.append(f"updated={event.get('recorded_at_utc', 'unknown')}")
    return "\n".join(lines)


def watch_progress(
    run_dir: str | Path,
    *,
    interval_seconds: float = 2.0,
    stream: Any = None,
) -> None:
    output = stream if stream is not None else sys.stdout
    last_serialized = ""
    while True:
        event = read_latest_progress(run_dir)
        serialized = json.dumps(event, sort_keys=True, default=str)
        if serialized != last_serialized:
            if getattr(output, "isatty", lambda: False)():
                print("\033[2J\033[H", end="", file=output)
            print(format_progress(event), file=output, flush=True)
            last_serialized = serialized
        if event.get("completion_status") in {"completed", "failed"}:
            return
        time.sleep(interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Display a live Evo-Blackboard progress log."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be greater than zero")
    if args.watch:
        watch_progress(args.run_dir, interval_seconds=args.interval)
        return
    event = read_latest_progress(args.run_dir)
    if args.json:
        print(json.dumps(event, indent=2, sort_keys=True, default=str))
    else:
        print(format_progress(event))


if __name__ == "__main__":
    main()
