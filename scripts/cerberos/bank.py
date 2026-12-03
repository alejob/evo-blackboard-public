"""A model's answers on file, gathered from its reward-curve runs into one bank, with its task classes.

Every successful solo answer in the given run folders (the "propose" calls of scripts/a12/curve_n.py, or of an
evolution run) becomes one line of bank.jsonl: the task, the benchmark, the answer grid, its reasons and confidence,
whether it is right, and where it came from. task_classes.json applies A25's rule and A28's environments to the bank
(scripts/a32/common.task_classes, as for Haiku): Trap = 3 or more of 5 random answers agree on a wrong answer in at
least 30% of draws; Easy = solo rate above .5; Hill = .05 to .5; Hard = below .05.

The bank is what lets later runs skip the solo calls: scripts/group_structure_evolution.py --proposal-bank draws its
pools from it, and scripts/cerberos/three_role_endpoint.py draws its boards from it.

  python scripts/cerberos/bank.py --runs arc1=runs/gemma/curve10_arc1 arc1=runs/gemma/curve10_arc1_mid \
      arc2=runs/gemma/curve10_arc2 --out runs/gemma/bank
Each run folder is given with its benchmark (arc1 or arc2), because a few task names exist in both. No model call."""
from __future__ import annotations
import argparse, collections, json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
ROOT = pathlib.Path(__file__).resolve().parents[2]


def gather(pairs: list[tuple[str, pathlib.Path]]) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """(task -> answers, task -> benchmark) from (benchmark, run folder) pairs."""
    bank: dict[str, list[dict]] = collections.defaultdict(list); bench: dict[str, str] = {}
    for benchmark, folder in pairs:
        if benchmark not in ("arc1", "arc2"):
            raise SystemExit(f"benchmark must be arc1 or arc2, not {benchmark!r}")
        f = folder / "calls.jsonl"
        if not f.exists():
            f = folder / "calls_partial.jsonl"
        if not f.exists():
            raise SystemExit(f"{folder}: no calls.jsonl")
        for line in open(f):
            c = json.loads(line)
            if c.get("phase") != "propose" or c.get("call_failed") or c.get("is_retry_source") or c.get("grid") is None or c.get("from_bank"):
                continue
            pid = c["problem_id"]
            if bench.setdefault(pid, benchmark) != benchmark:
                raise SystemExit(f"{pid} appears under both benchmarks; give each run folder its own benchmark")
            bank[pid].append({"problem_id": pid, "benchmark": benchmark, "grid": c["grid"], "rationale": c.get("rationale"),
                              "confidence": c.get("confidence"), "exact": bool(c["exact"]), "source": folder.name, "seed": c["seed"]})
    return bank, bench


def classes(bank: dict[str, list[dict]], bench: dict[str, str], min_answers: int = 10) -> dict:
    from scripts.a32.common import task_classes
    enough = {p: v for p, v in bank.items() if len(v) >= min_answers}
    res = task_classes(enough)
    res["benchmark"] = {p: bench[p] for p in enough}
    res["proposals_on_file"] = sum(len(v) for v in bank.values())
    res["answers_per_task"] = {p: len(v) for p, v in sorted(bank.items())}
    res["left_out_fewer_than_min_answers"] = sorted(p for p in bank if p not in enough)
    return res


def write(out: pathlib.Path, bank: dict[str, list[dict]], bench: dict[str, str], min_answers: int = 10) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "bank.jsonl").write_text("".join(json.dumps(q) + "\n" for p in sorted(bank) for q in bank[p]))
    res = classes(bank, bench, min_answers)
    (out / "task_classes.json").write_text(json.dumps(res, indent=1))
    return res


def bank_lines(folder: pathlib.Path):
    """The lines of folder/bank.jsonl, or of folder/bank.jsonl.gz when only the compressed file is there."""
    import gzip
    plain, packed = folder / "bank.jsonl", folder / "bank.jsonl.gz"
    return open(plain) if plain.exists() else gzip.open(packed, "rt")


def read(folder: pathlib.Path) -> tuple[dict[str, list[dict]], dict]:
    bank: dict[str, list[dict]] = collections.defaultdict(list)
    with bank_lines(folder) as lines:
        for line in lines:
            q = json.loads(line); bank[q["problem_id"]].append(q)
    return bank, json.loads((folder / "task_classes.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="benchmark=folder pairs, e.g. arc1=runs/gemma/curve10_arc1")
    ap.add_argument("--out", required=True); ap.add_argument("--min-answers", type=int, default=10)
    a = ap.parse_args()
    pairs = []
    for item in a.runs:
        benchmark, _, folder = item.partition("=")
        pairs.append((benchmark, ROOT / folder))
    bank, bench = gather(pairs)
    res = write(ROOT / a.out, bank, bench, a.min_answers)
    counts = sorted(len(v) for v in bank.values())
    print(f"{len(bank)} tasks, {res['proposals_on_file']} answers (fewest on a task {counts[0]}, median {counts[len(counts) // 2]}); "
          f"environments {dict(collections.Counter(res['env'].values()))}; left out {len(res['left_out_fewer_than_min_answers'])}")


if __name__ == "__main__":
    main()
