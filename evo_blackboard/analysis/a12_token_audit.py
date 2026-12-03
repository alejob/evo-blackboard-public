"""Audit original A12 call logs without rerunning models or altering old results."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

from evo_blackboard.experiments.checkpoint import atomic_json


def usage(records: list[dict[str, Any]]) -> dict[str, Any]:
    reported = [r for r in records if not r.get("call_failed") and
             all(type(r.get(k)) is int and r[k] >= 0 for k in ("prompt_tokens", "completion_tokens"))
             and r["prompt_tokens"] + r["completion_tokens"] > 0]
    # Historical failures wrote zero counts even when the provider might have
    # billed them. A zero is not evidence of zero cost; preserve that uncertainty.
    # LiveModel.complete discarded both fields from CompletionResponse. That
    # client could retry internally OR estimate usage. Even successful original
    # records therefore cannot establish exact provider consumption on their own.
    verified = [r for r in reported if r.get("token_count_source") == "provider"
                and type(r.get("api_attempts")) is int and r["api_attempts"] == 1]
    p = sum(r["prompt_tokens"] for r in reported)
    c = sum(r["completion_tokens"] for r in reported)
    complete = len(reported) == len(records)
    proven = len(verified) == len(records)
    return {"logged_attempts": len(records), "counter_present_attempts": len(reported),
        "unknown_usage_attempts": len(records) - len(reported),
        "unverified_counter_attempts": len(reported) - len(verified),
        "recorded_prompt_subtotal": p, "recorded_completion_subtotal": c, "recorded_subtotal_tokens": p + c,
        "recorded_total_tokens": p + c if complete else None,
        "prompt_tokens": p if proven else None, "completion_tokens": c if proven else None,
        "total_tokens": p + c if proven else None, "recorded_usage_complete": complete,
        "provider_usage_verified": proven}


def audit(calls: list[dict[str, Any]], rows: list[dict[str, Any]], summary: dict[str, Any], *,
          seed: int) -> dict[str, Any]:
    """Attribute 25 blind calls vs the first 13 blind calls + 12 deliberations.

    Shared proposals count in each hypothetical arm's cost, but once in the
    actual study invoice. These are different denominators and are never summed.
    """
    if type(seed) is not int or summary.get("agents") != 25:
        raise ValueError("explicit seed and original 25-agent A12 summary required")
    expected = {(r["problem_id"], r["rep"]) for r in rows}
    if len(expected) != len(rows) or len(rows) != summary.get("pools"):
        raise ValueError("original rows/summary contain duplicate or incomplete pools")
    grouped: dict[tuple[str, int, str, int], list[dict[str, Any]]] = defaultdict(list)
    identities = set()
    for r in calls:
        ident = (r["problem_id"], r["rep"], r["phase"], r["slot"], r["attempt"])
        if ident in identities or (r["problem_id"], r["rep"]) not in expected:
            raise ValueError("duplicate call attempt or unexpected pool")
        identities.add(ident)
        grouped[ident[:4]].append(r)
    agents = summary["agents"]
    expected_phases = {"propose": agents, "blind_grid": agents // 2,
                       **{name: values[1] for name, values in summary["arms"].items()}}
    expected_keys = {(pid, rep, phase, slot) for pid, rep in expected
                     for phase, n in expected_phases.items() for slot in range(n)}
    if set(grouped) != expected_keys:
        raise ValueError("call log missing scheduled slots or contains unexpected phases")
    for attempts in grouped.values():
        ordered = sorted(attempts, key=lambda r: r["attempt"])
        if [r["attempt"] for r in ordered] != list(range(len(ordered))):
            raise ValueError("missing retry attempt")
        if (any(not r.get("is_retry_source", False) for r in ordered[:-1])
                or ordered[-1].get("is_retry_source", False)):
            raise ValueError("incomplete retry chain")
    if len(grouped) != summary["calls"] or len(calls) - len(grouped) != summary["retried"]:
        raise ValueError("call counts do not reconcile with the original summary")
    if summary["arms"].get("half_all_prc", [])[:2] != [13, 12]:
        raise ValueError("unexpected original blackboard structure")
    pools = []
    attributed: dict[str, list[dict[str, Any]]] = {"voting": [], "blackboard": []}
    for pid, rep in sorted(expected):
        def phase(name: str, n: int) -> list[dict[str, Any]]:
            return [r for slot in range(n) for r in grouped[(pid, rep, name, slot)]]
        voting = phase("propose", 25)
        board = phase("propose", 13) + phase("half_all_prc", 12)
        attributed["voting"].extend(voting)
        attributed["blackboard"].extend(board)
        pools.append({"problem_id": pid, "replicate": rep, "voting": usage(voting), "blackboard": usage(board)})
    return {"audit_version": "a12_token_audit_v1.0.0", "seed": seed, "pools": pools,
        "study_log_usage": usage(calls), "attributed_arm_usage": {k: usage(v) for k, v in attributed.items()},
        "attribution": "shared proposal attempts charged once per hypothetical arm; arm totals must not be summed as study cost",
        "reasoning_tokens": None,
        "limitations": ["historical logs omit separate reasoning counters and exact raw response envelopes",
                        "historical wrapper discarded count provenance and internal retry counts; logged counters may be estimates or omit billed attempts",
                        "failed calls recorded as zero have unknown cost; no price-based token reconstruction",
                        "observed token totals do not turn a call-matched historical study into a token-budgeted trial"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calls", "rows", "summary", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--source-host", required=True)
    parser.add_argument("--source-run-path", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if not Path(args.source_run_path).is_absolute():
        parser.error("source-run-path must be the complete absolute path on the source host")
    calls = [json.loads(line) for line in args.calls.read_text().splitlines() if line.strip()]
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line.strip()]
    result = audit(calls, rows, json.loads(args.summary.read_text()), seed=args.seed)
    result.update(source_host=args.source_host, complete_remote_run_path=args.source_run_path,
        input_sha256={name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
                      for name in ("calls", "rows", "summary")})
    atomic_json(args.out, result)  # create-only, never replace a previous audit
    print(args.out)


if __name__ == "__main__":
    main()
