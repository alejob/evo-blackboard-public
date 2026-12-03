"""A47, post hoc (2026-11-02): add the five judges' answers to docs/a47_data, as short hashes (runs/ is gitignored).

    python scripts/a47/export_judge_grids.py [--runs runs/a47]

The committed rows give each judge's end time and whether it was right, but not which judges agreed with each other,
which a recount of the group's vote at an earlier moment needs. Per model this writes <model>_judge_grids.jsonl: one
record per judge call attempt (part, problem, board, slot, attempt, whether it failed, whether its answer was exact)
with a short hash of the answer grid in place of the grid, as A49's and A50's exports do."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEEP = ("part", "problem_id", "board", "slot", "attempt", "call_failed", "exact")


def grid_hash(g) -> str | None:
    return None if g is None else hashlib.sha256(json.dumps(g).encode()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(ROOT / "runs/a47"), help="A47's run folder holding luna/ and haiku/")
    a = ap.parse_args()
    for ms in ("luna", "haiku"):
        calls = [json.loads(x) for x in (pathlib.Path(a.runs) / ms / "calls_partial.jsonl").read_text().splitlines() if x.strip()]
        out = [{**{k: c[k] for k in KEEP if k in c}, "grid": grid_hash(c.get("grid"))} for c in calls if c.get("role") == "deep_judge"]
        (ROOT / "docs/a47_data" / f"{ms}_judge_grids.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
        print(f"{ms}: {len(out)} judge call attempts")


if __name__ == "__main__":
    main()
