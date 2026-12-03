"""A49: copy the runs' committed data into docs/a49_data (runs/ is gitignored).

    python scripts/a49/export_data.py

Per model: <model>_rows.jsonl, <model>_launches.jsonl, <model>_summary.json, <model>_attempts.jsonl (one timed record per
attempt without response bodies, A48's fields) and <model>_calls.jsonl (one record per call attempt with what the
separate recompute needs: role, slot or round, attempt, whether it failed, whether its answer was exact, and a short
hash of the answer grid in place of the grid, so the board's vote can be recounted without publishing answers); the
smoke tests' summaries as smoke_<model>_summary.json."""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEEP = ("model_set", "arm", "problem_id", "pool", "slot", "turn", "attempt", "dispatch_mono", "end_mono", "dispatch_wall", "end_wall",
        "duration", "ok", "error", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens", "cost",
        "cost_estimated", "provider", "service_tier", "finish_reason", "api_attempts", "reasoning_returned", "messages")
CALL_KEEP = ("problem_id", "pool", "phase", "slot", "turn", "attempt", "is_retry_source", "call_failed", "exact")


def grid_hash(g) -> str | None:
    return None if g is None else hashlib.sha256(json.dumps(g).encode()).hexdigest()[:16]


def main() -> None:
    dst = ROOT / "docs/a49_data"; dst.mkdir(parents=True, exist_ok=True)
    for ms in ("luna", "haiku"):
        run = ROOT / "runs/a49" / ms
        for name in ("rows.jsonl", "launches.jsonl", "summary.json"):
            shutil.copyfile(run / name, dst / f"{ms}_{name}")
        att = [json.loads(x) for x in (run / "attempts.jsonl").read_text().splitlines() if x.strip()]
        (dst / f"{ms}_attempts.jsonl").write_text("".join(json.dumps({k: a[k] for k in KEEP if k in a}) + "\n" for a in att))
        calls = [json.loads(x) for x in (run / "calls_partial.jsonl").read_text().splitlines() if x.strip()]
        (dst / f"{ms}_calls.jsonl").write_text("".join(json.dumps({**{k: c[k] for k in CALL_KEEP if k in c}, "grid": grid_hash(c.get("grid"))}) + "\n"
                                                       for c in calls))
        smoke = ROOT / "runs/a49" / f"smoke_{ms}" / "summary.json"
        if smoke.exists():
            shutil.copyfile(smoke, dst / f"smoke_{ms}_summary.json")
        print(ms, len(att), "attempts", len(calls), "call records")


if __name__ == "__main__":
    main()
