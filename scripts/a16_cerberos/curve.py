"""Durable A12 curves with the frozen prompts/arms and elastic replica admission."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

from evo_blackboard.agents.schema_translation import build_response_format
from evo_blackboard.benchmarks.arc_agi import ArcTask, load_arc_tasks, plurality_vote
from evo_blackboard.experiments.board_rules import hand_written_board, render_round1_prompt, response_schema
from evo_blackboard.experiments.checkpoint import (
    CheckpointError, CheckpointSession, UnknownCallOutcome, atomic_bytes, atomic_json, content_hash, read_checkpoint,
)
from evo_blackboard.experiments.group_structure import (
    deliberator_schema, proposer_schema, render_deliberator_prompt, render_proposer_prompt, select_visible,
)
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a12.curve_n import arms_for
from scripts.a16_cerberos.screen import Job, invoke_http, score_job
from scripts.group_structure_evolution import stable_seed


@dataclass(frozen=True)
class Call:
    task: ArcTask
    source: str
    phase: str
    rep: int
    slot: int
    seed: int
    prompt: str
    schema: dict
    arm: str = ""

    @property
    def namespace(self) -> str:
        return f"{self.source}/{self.task.problem_id}/{self.rep}/{self.phase}/{self.arm or 'blind'}/{self.slot}"

    def payload(self, model: str) -> dict:
        response_format = build_response_format(self.schema)
        response_format.pop("_unenforced_server_side", None)
        return {"model": model, "messages": [{"role": "user", "content": self.prompt}],
                "temperature": 1.0, "top_p": 1.0, "seed": self.seed, "max_tokens": 32768,
                "response_format": response_format,
                "chat_template_kwargs": {"enable_thinking": True}, "stream": False}

    def identity(self, model: str) -> dict:
        return {"namespace": self.namespace, "payload": self.payload(model),
                "task_fingerprint": content_hash(self.task.model_dump())}


def audit_saved_calls(session: CheckpointSession) -> None:
    """Audit the entire prior dispatched set before allowing fresh inference."""
    for path in sorted((session.root / "requests").glob("*/*.json")):
        request = read_checkpoint(path)["request"]
        session.validate_call(request["namespace"], "completion", request=request)
    for path in (session.root / "responses").glob("*/*.json"):
        if not (session.root / "requests" / path.relative_to(session.root / "responses")).exists():
            raise CheckpointError("response checkpoint has no matching request")
    # Verify completed scored calls and pool summaries too.
    list(session.values("calls"))
    list(session.values("pools"))
    list(session.values("routes"))


def run_calls(session: CheckpointSession, jobs: list[Call], pool, model: str,
              *, concurrency: int = 64, invoke=invoke_http, context_guard=None,
              serving_origin: dict | None = None) -> list[dict]:
    for job in jobs:
        session.validate_call(job.namespace, "completion", request=job.identity(model))
        session.load_value(job.namespace, "calls", identity=job.identity(model))
    if context_guard is not None:
        context_guard.admit(session, jobs, model)

    def one(job: Call) -> dict:
        identity = job.identity(model)
        row = session.load_value(job.namespace, "calls", identity=identity)
        if row is not None:
            return row
        if session.validate_call(job.namespace, "completion", request=identity):
            saved = session.call(job.namespace, "completion", request=identity,
                invoke=lambda: (_ for _ in ()).throw(AssertionError("attempted to resend saved call")), required_seconds=0)
        else:
            # Lease before recording request intent, avoiding ambiguous queued work.
            with pool.lease() as replica:
                wire_job = Job(job.task, job.slot, replica.endpoint, job.payload(model))
                def request():
                    session.save_value(job.namespace, "routes", {
                        "uuid": replica.uuid, "endpoint": replica.endpoint, "port": replica.port,
                        "sent_unix": time.time()}, identity=identity)
                    return invoke(wire_job, timeout=None)
                try:
                    saved = session.call(job.namespace, "completion", request=identity,
                                         invoke=request, required_seconds=0)
                except UnknownCallOutcome:
                    session.control.request_stop("unknown_call_requires_audit")
                    raise
        if context_guard is not None:
            from scripts.a16_cerberos.recovery import context_rejection
            from dataclasses import asdict
            if context_rejection(asdict(saved.response)):
                session.control.request_stop("server_context_rejection_requires_review")
                from evo_blackboard.experiments.checkpoint import PauseRequested
                raise PauseRequested("server rejected context despite preflight; response saved, no scientific score recorded")
        row = score_job(Job(job.task, job.slot, "", job.payload(model)), saved)
        row.update(source=job.source, phase=job.phase if not job.arm else job.arm,
                   rep=job.rep, slot=job.slot)
        if serving_origin is not None:
            row["serving_origin"] = session.load_value(job.namespace, "origins", identity=identity) or serving_origin
        session.save_value(job.namespace, "calls", row, identity=identity)
        return row

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        return list(executor.map(one, jobs))


def proposer_jobs(tasks: list[ArcTask], *, source: str, agents: int, reps: int, seed: int) -> list[Call]:
    return [Call(t, source, "propose", rep, slot, stable_seed("a12cal", seed, agents, t.problem_id, rep, slot),
                 render_proposer_prompt(t), proposer_schema(t))
            for t in tasks for rep in range(reps) for slot in range(agents)]


def board_jobs(tasks: list[ArcTask], proposals: dict, *, source: str, agents: int, reps: int, seed: int) -> list[Call]:
    jobs = []
    for task in tasks:
        for rep in range(reps):
            for arm, structure in arms_for(agents).items():
                posted = [{"slot": slot, **{k: proposals[(task.problem_id, rep, slot)].get(k)
                                            for k in ("grid", "rationale", "confidence")}}
                          for slot in range(structure.n_proposers)]
                for slot in range(structure.n_deliberators):
                    visible = [] if arm == "no_peer" else select_visible(posted, structure,
                        random.Random(stable_seed("a12vis", seed, agents, arm, task.problem_id, rep, slot)))
                    jobs.append(Call(task, source, "deliberate", rep, slot,
                        stable_seed("a12del", seed, agents, arm, task.problem_id, rep, slot),
                        render_deliberator_prompt(task, visible, structure), deliberator_schema(task, structure), arm))
            board = hand_written_board()
            for slot in range(agents - math.ceil(agents / 2)):
                jobs.append(Call(task, source, "blind_grid", rep, slot,
                    stable_seed("a12bg", seed, agents, task.problem_id, rep, slot),
                    render_round1_prompt(task, board), response_schema(task, board)))
    return jobs


def curve_rows(tasks: list[ArcTask], proposals: dict, decisions: list[dict], *, agents: int, reps: int) -> list[dict]:
    by = {(r["problem_id"], r["rep"], r["phase"], r["slot"]): r for r in decisions}
    rows = []
    for task in tasks:
        for rep in range(reps):
            grids = [proposals[(task.problem_id, rep, slot)]["grid"] for slot in range(agents)]
            row = {"problem_id": task.problem_id, "rep": rep, "agents": agents,
                   "k_all": sum(g == task.test_output for g in grids),
                   "voting": plurality_vote(grids)[0] == task.test_output,
                   "solo_rate": sum(g == task.test_output for g in grids) / agents}
            for arm, structure in arms_for(agents).items():
                deliberations = [by[(task.problem_id, rep, arm, slot)]["grid"]
                                 for slot in range(structure.n_deliberators)]
                row[arm] = plurality_vote(deliberations)[0] == task.test_output
                if arm in ("half_all", "half_all_prc", "eighty_all"):
                    row[arm + "|everyone"] = plurality_vote(deliberations + grids[:structure.n_proposers])[0] == task.test_output
            blind = [by[(task.problem_id, rep, "blind_grid", slot)]["grid"]
                     for slot in range(agents - math.ceil(agents / 2))]
            row["blind_grid"] = plurality_vote(blind)[0] == task.test_output
            rows.append(row)
    return rows


def run_curve(session: CheckpointSession, tasks: list[ArcTask], spec: dict, pool, model: str,
              out: Path, *, concurrency: int = 64, invoke=invoke_http,
              context_guard=None, serving_origin: dict | None = None) -> dict:
    audit_saved_calls(session)
    agents, reps, seed, source = (spec[k] for k in ("agents", "reps", "seed", "source"))
    jobs = proposer_jobs(tasks, source=source, agents=agents, reps=reps, seed=seed)
    session.save_progress(stage="proposals", expected_proposals=len(jobs))
    props = run_calls(session, jobs, pool, model, concurrency=concurrency, invoke=invoke,
                      context_guard=context_guard, serving_origin=serving_origin)
    proposals = {(r["problem_id"], r["rep"], r["slot"]): r for r in props}
    decisions = board_jobs(tasks, proposals, source=source, agents=agents, reps=reps, seed=seed)
    session.save_progress(stage="boards_and_blind_controls", expected_decisions=len(decisions))
    ds = run_calls(session, decisions, pool, model, concurrency=concurrency, invoke=invoke,
                   context_guard=context_guard, serving_origin=serving_origin)
    rows = curve_rows(tasks, proposals, ds, agents=agents, reps=reps)
    calls = props + ds
    origin_counts = {}
    if serving_origin is not None:
        for call in calls:
            origin = call["serving_origin"]["condition"]
            origin_counts[origin] = origin_counts.get(origin, 0) + 1
        for row in rows:
            conditions = sorted({c["serving_origin"]["condition"] for c in calls
                                 if c["problem_id"] == row["problem_id"] and c["rep"] == row["rep"]})
            row["serving_conditions"] = conditions
            row["mixed_serving_origins"] = len(conditions) > 1
    for row in rows:
        session.save_value(f"{row['problem_id']}/{row['rep']}", "pools", row, identity=spec)
    summary = {"model": model, "condition": (serving_origin or {}).get("condition", "a16_cerberos_bf16_elastic_curve_v1"), **spec,
        "temperature": 1.0, "top_p": 1.0, "thinking": True, "max_tokens": 32768,
        "calls": len(calls), "expected_calls": len(jobs) + len(decisions), "pools": len(rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in calls),
        "completion_tokens": sum(r["completion_tokens"] for r in calls),
        "failed_after_retry": sum(r["call_failed"] for r in calls),
        "length_outs": sum(r["length_out"] for r in calls), "transport_retries": 0,
        "accuracy": {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]
                     if key not in ("problem_id", "rep", "agents", "k_all", "serving_conditions", "mixed_serving_origins")},
        "source_host": "cerberos", "artifact_root": str(out.resolve())}
    if serving_origin is not None:
        summary.update(sample_origin_counts=origin_counts, accuracy_scope="descriptive_recovery_composite",
                       homogeneous_serving_condition=len(origin_counts) == 1,
                       analysis_note="Keep serving origins separate in condition comparisons; mixed pools are explicitly labelled.")
    atomic_bytes(out / "rows.jsonl", b"".join((json.dumps(r) + "\n").encode() for r in rows), replace=True)
    atomic_bytes(out / "calls.jsonl", b"".join((json.dumps(r) + "\n").encode() for r in calls), replace=True)
    atomic_json(out / "summary.json", summary, replace=True)
    session.save_progress(stage="published", summary=summary)
    session.completed = True
    return summary


def run_registered_curves(root: Path, manifest: dict, pool, controller, *, resume: bool) -> None:
    from transformers import AutoTokenizer
    from scripts.a16_cerberos.context import ContextGuard
    from scripts.a16_cerberos.runtime import sha256
    guard = ContextGuard(AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True),
                         manifest["max_model_len"])
    origin = {"condition": manifest["condition"], "max_model_len": manifest["max_model_len"],
              "manifest_sha256": sha256(root / "manifest.json"), "artifact_root": str(root)}
    for spec in manifest["curves"]:
        out = root / "runs" / spec["name"]
        controller.current_phase = spec["name"]
        identity = {"registration": manifest["scientific_registration"], "curve": spec}
        by = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=root / "source" / spec["data_root"])}
        ids = json.loads((root / "source" / spec["split"]).read_text())["evolution_pool"]
        tasks = [by[pid] for pid in ids]
        config = CheckpointConfig(**manifest["checkpoint"])
        with CheckpointSession(out / "checkpoints", fingerprint=content_hash(identity), phase="curve",
            seed=spec["seed"], config=config, control=pool.control, resume=resume, handle_signals=False) as session:
            if session.progress.get("stage") == "published":
                audit_saved_calls(session)
                session.completed = True
                continue
            controller.event("curve_started", curve=spec["name"], tasks=len(tasks), seed=spec["seed"])
            result = run_curve(session, tasks, spec, pool, manifest["served_model"], out,
                               concurrency=manifest["client_concurrency"], context_guard=guard,
                               serving_origin=origin)
            controller.event("curve_completed", curve=spec["name"], summary=result)
