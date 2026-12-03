"""Replay the registered Cerberos analysis on the compact published export."""
import json
import random
from collections import defaultdict
from pathlib import Path

CAP = 24
SHARDS = 6

def summarize(shards, m):
    if len(shards) != SHARDS:
        raise ValueError(f"Expected {SHARDS} shard summaries")
    rows = [row for shard in shards for row in shard["rows"]]
    actual = {(r["source"], r["problem"], r["rep"]) for r in rows}
    expected = {tuple(p) for shard in m["pool_assignment"] for p in shard}
    if len(rows) != len(expected) or actual != expected:
        raise RuntimeError("pool uniqueness or coverage mismatch")
    instances = defaultdict(list)
    for r in rows:
        instances[r["source"], r["problem"]].append(r)
    def contrast(selected, key):
        families = defaultdict(list)
        for label, tid in selected:
            pools = instances[label, tid]
            families[label.split("_")[0], tid.rsplit("_", 1)[0]].append(
                sum(int(r["board"]) - int(r[key]) for r in pools) / len(pools))
        vals = [sum(v)/len(v) for v in families.values()]
        rng = random.Random(2026112201)
        stats = sorted(sum(rng.choices(vals, k=len(vals)))/len(vals) for _ in range(10000))
        return {"families": len(vals), "difference": sum(vals)/len(vals), "ci95": [stats[250], stats[9750]]}
    p = contrast(instances, "vote_tokens")
    matched = sum(r["reached"] for r in rows) / len(rows)
    failed = sum(r["failed"] for r in rows) / (len(rows)*(CAP+5))
    result = {
        "condition": m["condition"], "pools": len(rows), "task_instances": len(instances),
        "physical_calls": len(rows)*(CAP+5), "token_coverage": matched, "call_failure_rate": failed,
        "board_tokens": sum(r["board_tokens"] for r in rows),
        "voting_tokens": sum(r["voting_tokens"] for r in rows),
        "physical_tokens": sum(r["physical_tokens"] for r in rows),
        "primary": p,
        "board_beat_voting": p["ci95"][0] > 0 and matched >= .95 and failed <= .05,
        "call_matched": contrast(instances, "vote10"),
        "by_benchmark": {benchmark: contrast([k for k in instances if k[0].startswith(benchmark)], "vote_tokens")
                         for benchmark in ("arc1", "arc2")},
    }
    return result


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    registration = json.loads((directory / "registration.json").read_text())
    shards = [json.loads(line) for line in (directory / "shards.jsonl").read_text().splitlines()]
    result = summarize(shards, registration)
    expected = json.loads((directory / "summary.json").read_text())
    if result != expected:
        raise SystemExit("Replay does not match the Cerberos summary")
    print(json.dumps(result, indent=2, sort_keys=True))
