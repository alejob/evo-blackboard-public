"""A48: copy the runs' committed data into docs/a48_data (runs/ is gitignored).

    python scripts/a48/export_data.py

Per model: <model>_rows.jsonl (one row per pool), <model>_launches.jsonl (one per pool), <model>_summary.json, and
<model>_attempts.jsonl, one timed record per attempt without response bodies (A47's fields: no answers, rationales,
seeds or generation ids); the smoke tests' summaries as smoke_<model>_summary.json."""
from __future__ import annotations

import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEEP = ("model_set", "arm", "problem_id", "pool", "slot", "turn", "attempt", "dispatch_mono", "end_mono", "dispatch_wall", "end_wall",
        "duration", "ok", "error", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens", "cost",
        "cost_estimated", "provider", "service_tier", "finish_reason", "api_attempts", "reasoning_returned", "messages")


def main() -> None:
    dst = ROOT / "docs/a48_data"; dst.mkdir(parents=True, exist_ok=True)
    for ms in ("luna", "haiku"):
        run = ROOT / "runs/a48" / ms
        shutil.copyfile(run / "rows.jsonl", dst / f"{ms}_rows.jsonl")
        shutil.copyfile(run / "launches.jsonl", dst / f"{ms}_launches.jsonl")
        shutil.copyfile(run / "summary.json", dst / f"{ms}_summary.json")
        lines = []
        for line in (run / "attempts.jsonl").read_text().splitlines():
            if line.strip():
                a = json.loads(line)
                lines.append(json.dumps({k: a[k] for k in KEEP if k in a}))
        (dst / f"{ms}_attempts.jsonl").write_text("\n".join(lines) + "\n")
        smoke = ROOT / "runs/a48" / f"smoke_{ms}" / "summary.json"
        if smoke.exists():
            shutil.copyfile(smoke, dst / f"smoke_{ms}_summary.json")
        print(ms, len(lines), "attempts")


if __name__ == "__main__":
    main()
