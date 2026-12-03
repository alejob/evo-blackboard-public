"""A50 step 0: the candidate pool of never-used ARC tasks (registration: docs/exploratory_a50_screened_time_matched_2026-10-30.md).

    python scripts/a50/candidates.py --out docs/a50_data/candidates.json

A task is a candidate if its 8-character id appears nowhere in the repository's docs/, runs/, tasks/, scripts/ or
evo_blackboard/configs trees (regular files, symbolic links not followed; A50's own outputs left out), by the regex
below, and it is either an ARC-AGI-1 evaluation task or an ARC-AGI-2 training task that is not an ARC-AGI-1 task
(training or evaluation).
Each test input of a candidate task is its own problem (`<task>_<index:02d>`), as in the reward-curve set, which
includes _01 and _02 problems and several problems from one task."""
from __future__ import annotations

import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
TREES = ("docs", "runs", "tasks", "scripts", "evo_blackboard/configs")
PATTERN = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}(?![0-9a-f])")
SOURCES = {"arc1": ("data/arc_agi_1", "evaluation"), "arc2t": ("data/arc_agi_2", "training")}


# A50's own outputs name the candidates, so they are left out when the list is recomputed; so are A51's, which reuse
# A50's selected problems (docs/exploratory_a51_owned_hardware_2026-11-05.md).
OWN = ("docs/a50_data", "runs/a50", "docs/exploratory_a50_", "docs/a51_data", "runs/a51", "docs/exploratory_a51_")


def ids_in_trees(root: pathlib.Path = ROOT, trees=TREES, skip: tuple[str, ...] = OWN) -> set[str]:
    seen: set[str] = set()
    for tree in trees:
        for p in (root / tree).rglob("*"):
            if p.is_file() and not p.is_symlink() and not str(p.relative_to(root)).startswith(skip):
                seen |= set(PATTERN.findall(p.read_bytes().decode("utf-8", "ignore")))
    return seen


def task_ids(base: str, split: str) -> set[str]:
    return {p.stem for p in (ROOT / base / split).glob("*.json")}


def candidates(skip: tuple[str, ...] = OWN) -> dict:
    e1, t1 = task_ids("data/arc_agi_1", "evaluation"), task_ids("data/arc_agi_1", "training")
    t2 = task_ids("data/arc_agi_2", "training")
    seen = ids_in_trees(skip=skip)
    tasks = {"arc1": sorted(e1 - seen), "arc2t": sorted((t2 - (e1 | t1)) - seen)}
    problems = {}
    for src, ids in tasks.items():
        base, split = SOURCES[src]
        for t in ids:
            n = len(json.loads((ROOT / base / split / f"{t}.json").read_text())["test"])
            problems.update({f"{t}_{i:02d}": src for i in range(n)})
    return {"counts": {"arc1_evaluation_all": len(e1), "arc2_training_all": len(t2), "arc2_training_not_arc1": len(t2 - (e1 | t1)),
                       "candidate_tasks": {k: len(v) for k, v in tasks.items()},
                       "candidate_problems": {k: sum(1 for s in problems.values() if s == k) for k in tasks}},
            "tasks": tasks, "problems": dict(sorted(problems.items()))}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = ROOT / a.out
    res = candidates()
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["counts"]))


if __name__ == "__main__":
    main()
