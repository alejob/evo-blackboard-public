"""Durable local A16 condition; historical API runners remain frozen."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Callable
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.agents.schema_translation import build_response_format
from evo_blackboard.benchmarks.arc_agi import ArcTask, load_arc_tasks, score_arc_response
from evo_blackboard.experiments.checkpoint import (
    CheckpointSession, PauseRequested, atomic_bytes, atomic_json, content_hash,
)
from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.group_structure_evolution import stable_seed


@dataclass(frozen=True)
class Job:
    task: ArcTask
    slot: int
    endpoint: str
    payload: dict

    @property
    def namespace(self) -> str:
        return f"arc1/{self.task.problem_id}/{self.slot}"

    @property
    def identity(self) -> dict:
        return {"endpoint": self.endpoint, "payload": self.payload,
                "task_fingerprint": self.task.instance_fingerprint}


def make_jobs(tasks: list[ArcTask], endpoints: list[str], model: str) -> list[Job]:
    if not endpoints or any(urllib.parse.urlsplit(url).hostname != "127.0.0.1" for url in endpoints):
        raise ValueError("This condition requires explicit loopback endpoints")
    jobs = []
    for task in tasks:
        schema = build_response_format(proposer_schema(task))
        schema.pop("_unenforced_server_side", None)
        for slot in range(4):
            jobs.append(Job(task, slot, endpoints[len(jobs) % len(endpoints)], {
                "model": model, "messages": [{"role": "user", "content": render_proposer_prompt(task)}],
                "temperature": 1.0, "top_p": 1.0, "max_tokens": 32768,
                "seed": stable_seed("a10solo", 116001, "arc1", task.problem_id, slot),
                "response_format": schema, "chat_template_kwargs": {"enable_thinking": True},
                "stream": False,
            }))
    return jobs


def invoke_http(job: Job, *, timeout: float | None = 900) -> CompletionResponse:
    """One transport attempt only; persist complete error/length-out bodies too."""
    request = urllib.request.Request(job.endpoint, data=json.dumps(job.payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode()
    except urllib.error.HTTPError as error:
        body = error.read().decode()
        # An HTTP response has a known outcome; a dropped connection does not.
        json.loads(body)
    parsed = json.loads(body)
    usage = parsed.get("usage") or {}
    return CompletionResponse(body, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                              "provider", {k: v for k, v in usage.items() if isinstance(v, int)})


def score_job(job: Job, saved) -> dict:
    body = json.loads(saved.response.text)
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content") or ""
    reason = choice.get("finish_reason")
    failure = bool(body.get("error")) or not text.strip() or reason == "length"
    result = score_arc_response(job.task, text)
    try:
        fields = json.loads(text)
    except (ValueError, TypeError):
        fields = {}
    if not isinstance(fields, dict):
        fields = {}
    return {"source": "arc1", "problem_id": job.task.problem_id, "attempt_slot": job.slot,
            "seed": job.payload["seed"], "attempt": 0, "call_failed": failure,
            "length_out": reason == "length", "finish_reason": reason,
            "error": (f"finish_reason={reason!r}; error={body.get('error')}" if failure else None),
            "grid": None if failure else result.grid,
            "exact": not failure and bool(result.verification_result.is_semantically_correct),
            "parse_errors": result.validation_report.errors,
            "rationale": fields.get("rationale"), "confidence": fields.get("confidence"),
            "prompt_tokens": saved.response.prompt_tokens,
            "completion_tokens": saved.response.completion_tokens, "seconds": saved.seconds,
            "completion_tokens_per_client_second": saved.response.completion_tokens / saved.seconds
            if saved.seconds > 0 else None}


def run_jobs(session: CheckpointSession, jobs: list[Job],
             invoke: Callable[[Job], CompletionResponse] = invoke_http,
             *, concurrency: int = 64, required_seconds: float = 900) -> list[dict]:
    # Audit the whole previously dispatched set before admitting ANY new call.
    for job in jobs:
        session.validate_call(job.namespace, "completion", request=job.identity)
        session.load_value(job.namespace, "rows", identity=job.identity)

    def one(job):
        row = session.load_value(job.namespace, "rows", identity=job.identity)
        if row is not None:
            return row
        saved = session.call(job.namespace, "completion", request=job.identity,
                             invoke=lambda: invoke(job), required_seconds=required_seconds)
        row = score_job(job, saved)
        session.save_value(job.namespace, "rows", row, identity=job.identity)
        return row

    rows = []
    for offset in range(0, len(jobs), concurrency):
        wave = jobs[offset:offset + concurrency]
        # Replay remains possible when the reserve would prohibit fresh work.
        fresh = any(not session.validate_call(job.namespace, "completion", request=job.identity)
                    for job in wave)
        if fresh:
            session.control.check(required_seconds=required_seconds)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            rows.extend(pool.map(one, wave))
        print(f"Durably completed {len(rows)}/{len(jobs)} attempts", flush=True)
    return rows


def publications(rows: list[dict], tasks: list[ArcTask], model: str) -> tuple[dict, list[dict]]:
    per = []
    for task in tasks:
        rs = [r for r in rows if r["problem_id"] == task.problem_id]
        ok = [r for r in rs if not r["call_failed"]]
        exact = sum(r["exact"] for r in rs)
        per.append({"source": "arc1", "problem_id": task.problem_id, "attempts": len(rs),
                    "failed": len(rs) - len(ok), "exact": exact, "solo_rate": round(exact / len(rs), 3),
                    "luna56_p_blind": None,
                    "mean_completion": round(sum(r["completion_tokens"] for r in ok) / len(ok)) if ok else None})
    arc1 = {"tasks": len(per), "mean_solo": round(sum(p["solo_rate"] for p in per) / len(per), 3),
            "never": sum(p["exact"] == 0 for p in per),
            "always": sum(p["exact"] == p["attempts"] for p in per),
            "in_between": sum(0 < p["exact"] < p["attempts"] for p in per)}
    summary = {"condition": "a16_cerberos_vllm_bf16_durable_v1", "model": model, "provider": None,
               "effort": "medium (local thinking enabled)", "max_tokens": 32768, "calls": len(rows),
               "temperature": 1.0, "top_p": 1.0, "arc1": arc1,
               "failed_after_retry": sum(r["call_failed"] and not r["length_out"] for r in rows),
               "length_outs": sum(r["length_out"] for r in rows),
               "other_failures": sorted({r["error"] for r in rows if r["call_failed"] and not r["length_out"]}),
               "transport_retries": 0, "rate_limit_events": 0, "cost_usd_incl_length_outs": 0,
               "prompt_tokens_all_calls": sum(r["prompt_tokens"] for r in rows),
               "completion_tokens_all_calls": sum(r["completion_tokens"] for r in rows)}
    return summary, per


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    manifest = json.loads(args.manifest.read_text())
    pool = json.loads((ROOT / "scripts/a16/screen_pool.json").read_text())
    by = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    tasks = [by[pid] for pid in pool["arc1"]]
    assert len(tasks) == 40 and len({t.problem_id for t in tasks}) == 40
    jobs = make_jobs(tasks, manifest["endpoints"], manifest["served_model"])
    identity = {"serving": manifest, "jobs": [j.identity for j in jobs]}
    fingerprint = content_hash(identity)
    if not args.execute:
        print(json.dumps({"attempts": len(jobs), "fingerprint": fingerprint, "serving": manifest}, indent=2))
        return 0
    start = time.monotonic()
    config = CheckpointConfig(**manifest.get("checkpoint", {}))
    timeout = manifest.get("request_timeout_seconds", 900)
    try:
        with CheckpointSession(args.out / "checkpoints", fingerprint=fingerprint,
                               phase="screen", seed=116001, config=config, resume=args.resume) as session:
            rows = run_jobs(session, jobs, lambda job: invoke_http(job, timeout=timeout),
                            concurrency=manifest.get("client_concurrency", 64),
                            required_seconds=timeout if timeout is not None else 0)
            summary, per = publications(rows, tasks, manifest["served_model"])
            summary["condition"] = manifest["condition"]
            summary["request_timeout_seconds"] = timeout
            summary["checkpoint_runtime"] = config.model_dump()
            summary["source_host"] = "cerberos"
            summary["artifact_root"] = str(args.out.resolve())
            elapsed = time.monotonic() - start
            summary["elapsed_seconds"] = elapsed
            summary["completion_tokens_per_second_overall"] = (
                summary["completion_tokens_all_calls"] / elapsed if not args.resume else None)
            session.save_value("final", "summaries", {"summary": summary, "per_task": per}, identity=identity)
            atomic_json(args.out / "summary.json", summary, replace=True)
            atomic_json(args.out / "per_task.json", per, replace=True)
            atomic_bytes(args.out / "calls.jsonl", b"".join((json.dumps(r) + "\n").encode() for r in rows), replace=True)
            atomic_json(args.out / f"timing_allocation_{session.allocation:06d}.json", {
                "elapsed_seconds": time.monotonic() - start,
                "completion_tokens": sum(r["completion_tokens"] for r in rows),
                "fresh_allocation": not args.resume,
                "note": "Throughput is valid for an uninterrupted first allocation only."})
            session.completed = True
    except PauseRequested as exc:
        print(f"Durable pause: {exc}. Resume with the same manifest/output and --resume.", flush=True)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
