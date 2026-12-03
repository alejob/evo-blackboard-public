"""A16 step 1: the task pool for the second-model screen (40 ARC-AGI-1 tasks, fixed before any call is made).
  - the 12 HILL tasks and the 12 NO-REWARD tasks of the Luna 6 evolution cells (A10), so we learn directly whether
    a second model's difficulty on Luna's cells falls in a usable range;
  - 16 more from the other 75 ARC-AGI-1 tasks of the 158-task curve, spread over Luna 6's solo rate: sort those 75
    by Luna 6's in-run solo rate (proposer format, 3 pools of 10 proposals each, curve rows), ties by task id, and
    take positions round((i + 0.5) * 75 / 16), i = 0..15.
Writes scripts/a16/screen_pool.json with the ids, the cell of each id and Luna 6's solo rate for comparison."""
from __future__ import annotations
import json, pathlib

root = pathlib.Path(__file__).resolve().parents[2]
curve = [json.loads(l) for f in ("curve_arc1_rows", "curve_arc1_mid_rows")
         for l in (root / f"docs/a10_data/curve_rows/{f}.jsonl").read_text().splitlines()]
by: dict[str, list[float]] = {}
for r in curve:
    by.setdefault(r["problem_id"], []).append(r["solo_rate_proposer_format"])
luna = {p: round(sum(v) / len(v), 4) for p, v in by.items()}
hill = json.loads((root / "scripts/a10/split_hill12.json").read_text())["evolution_pool"]
nore = json.loads((root / "scripts/a10/split_noreward12.json").read_text())["evolution_pool"]
assert len(luna) == 99 and set(hill) <= set(luna) and set(nore) <= set(luna) and not set(hill) & set(nore)
rest = sorted((p for p in luna if p not in hill and p not in nore), key=lambda p: (luna[p], p))
assert len(rest) == 75
spread = [rest[round((i + 0.5) * len(rest) / 16)] for i in range(16)]
ids = hill + nore + spread
assert len(set(ids)) == 40
cell = {**{p: "hill12" for p in hill}, **{p: "noreward12" for p in nore}, **{p: "spread16" for p in spread}}
out = {"arc1": ids, "cell": cell, "luna6_solo": {p: luna[p] for p in ids},
       "note": "A16 second-model screen: 40 ARC-AGI-1 tasks = HILL-12 + NO-REWARD-12 (A10 cells) + 16 spread over "
               "Luna 6's solo rate among the other 75 curve tasks (rule in scripts/a16/make_screen_pool.py)"}
(root / "scripts/a16/screen_pool.json").write_text(json.dumps(out, indent=1))
for c in ("hill12", "noreward12", "spread16"):
    v = [luna[p] for p in ids if cell[p] == c]
    print(c, len(v), "Luna 6 mean solo", round(sum(v) / len(v), 3), "range", min(v), max(v))
