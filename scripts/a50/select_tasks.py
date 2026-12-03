"""A50 step 2: the task selection from the screen (registration: docs/exploratory_a50_screened_time_matched_2026-10-30.md).

    python scripts/a50/select_tasks.py --screens runs/a50/screen_luna runs/a50/screen_haiku --out docs/a50_data/tasks.json

Per model: the problems in band (solved 1 to 3 of 6); more than 60: a seeded sample of 60
(stable_seed("a50sample", model)); fewer than 30: the model stops after the screen (no main run). The chosen problems,
with their screen rate (solved / 6) and source, and every (problem, pool) up to 4 pools in a fixed shuffled order
(stable_seed("a50order", model)); a run with P pools per problem takes the pools with index < P, in that order. Also
writes the screen's per-problem classes for both models (docs/a50_data/screen_results.json)."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.group_structure_evolution import stable_seed  # noqa: E402

SAMPLE, MINIMUM, POOLS_MAX = 60, 30, 4


def pool_list(ms: str, ids: list[str]) -> list[dict]:
    picks = [{"problem_id": p, "pool": k} for p in sorted(ids) for k in range(POOLS_MAX)]
    random.Random(stable_seed("a50order", ms)).shuffle(picks)
    return [{**p, "order": i} for i, p in enumerate(picks)]


def choose(ms: str, results: dict) -> dict:
    band = sorted(p for p, v in results.items() if v["class"] == "band")
    if len(band) < MINIMUM:
        return {"status": f"stopped after the screen: {len(band)} problems in band, fewer than {MINIMUM}", "band": band, "chosen": {}, "pool_order": []}
    pick = band if len(band) <= SAMPLE else sorted(random.Random(stable_seed("a50sample", ms)).sample(band, SAMPLE))
    chosen = {p: {"source": results[p]["source"], "solo": round(results[p]["solved"] / 6, 4), "task": p[:8]} for p in pick}
    return {"status": "main run", "band": band, "sampled": len(band) > SAMPLE, "chosen": chosen, "pool_order": pool_list(ms, list(chosen))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screens", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks, screen = {}, {}
    for d in a.screens:
        summ = json.loads((ROOT / d / "summary.json").read_text()); res = json.loads((ROOT / d / "results.json").read_text())
        ms = summ["model_set"]
        tasks[ms] = choose(ms, res)
        screen[ms] = {"summary": summ, "classes": {p: {"source": v["source"], "class": v["class"], "solved": v["solved"], "attempts": v["attempts"],
                                                       "failed": v["failed"]} for p, v in sorted(res.items())}}
        c = collections.Counter(v["source"] for v in tasks[ms]["chosen"].values())
        print(ms, tasks[ms]["status"], "band", len(tasks[ms]["band"]), "chosen", len(tasks[ms]["chosen"]), dict(c))
    (ROOT / a.out).write_text(json.dumps(tasks, indent=1) + "\n")
    (ROOT / a.out).with_name("screen_results.json").write_text(json.dumps(screen, indent=1) + "\n")


if __name__ == "__main__":
    main()
