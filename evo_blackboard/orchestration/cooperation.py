"""Mechanical, budgeted cooperative episodes with public-only feedback."""
from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from evo_blackboard.agents.local_model import CompletionClient, CompletionResponse
from evo_blackboard.benchmarks.cooperation import (
    evaluate_proposal, graph_action_schema, parse_graph_action, parse_proposal, proposal_schema,
)
from evo_blackboard.blackboard.store import BlackboardStore
from evo_blackboard.experiments.cooperation_data import digest
from evo_blackboard.experiments.checkpoint import (
    CheckpointSession, CheckpointError, PauseRequested, content_hash, durable_directory, fsync_directory,
)
from evo_blackboard.genomes.contracts import BlackboardRecord, EvidenceStatus
from evo_blackboard.genomes.cooperation import CooperationConfig, EpisodeResult, Institution, PublicEvaluation, PublicProblem
from evo_blackboard.genomes.topology import make_genome
from evo_blackboard.metrics.cooperation import specialization_bits


@dataclass
class JsonlTrace:
    path: Path
    sequence: int = 0

    def append(self, event: str, **payload: Any) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"sequence": self.sequence, "event": event, **payload},
                                    sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.sequence += 1


@dataclass(frozen=True)
class PendingCall:
    slot: int
    seed: int
    prompt: str
    max_completion: int
    prompt_reservation: int
    visible: dict[str, BlackboardRecord]
    response_schema: dict[str, Any]


def prompt_template(family: str, protocol: str = "cooperation_v1.0.0") -> str:
    name = "graph" if family == "graph_coloring" else "arc"
    return (Path(__file__).resolve().parents[1] / "agents" / "prompts" /
            f"cooperation_{name}_{protocol.removeprefix('cooperation_')}.txt").read_text()


def compact_graph_payload(payload: dict[str, Any], problem: PublicProblem) -> dict[str, Any]:
    """Lossless display aliases only; stored graph IDs and scoring stay canonical.

    Apply the same exact-name substitution to public graph constraints and
    checker feedback. Do not rewrite free-text notes or interpret proposals.
    The ordered canonical nodes in episode_start make the mapping auditable.
    """
    aliases = {node: f"n{i}" for i, node in enumerate(problem.payload["nodes"])}

    def convert(value: Any) -> Any:
        if isinstance(value, str):
            return aliases.get(value, value)
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, tuple):
            return [convert(item) for item in value]
        if isinstance(value, dict):
            return {aliases.get(key, key): convert(item) for key, item in value.items()}
        return value

    board = []
    for record in payload["board"]:
        if record["artifact_type"] == "proposal":
            content = record["content"]
            evaluation = content["evaluation"]
            record = {**record, "content": {**content, "evaluation": {
                **evaluation, "feedback": convert(evaluation["feedback"])}}}
        board.append(record)
    return {**payload, "problem": convert(payload["problem"]), "board": board}


def institution_store(institution: Institution, *, seed: int, protocol: str = "cooperation_v1.0.0") -> BlackboardStore:
    ids = [f"worker_{i:03d}" for i in range(institution.workers)]
    genome = make_genome(genome_id=digest(institution.model_dump()), node_ids=ids,
        edges=[(ids[a], ids[b]) for a, b in institution.edges], seed=seed,
        node_count_bounds=(1, 8), fixed_node_count=True, system_prompt_version=protocol)
    genome.read_permissions = {node: ["proposal"] + (["coordination_intent"] if institution.read_notes else [])
                               for node in ids}
    genome.write_permissions = {node: ["proposal"] + (["coordination_intent"] if institution.write_notes else [])
                                for node in ids}
    genome.schedule.execution_order = ([[ids[i] for i in institution.order]] if institution.schedule == "synchronous"
                                       else [[ids[i]] for i in institution.order])
    genome.evidence_transition_policy = {"peer_gate": institution.peer_gate,
        "public_pass_scope": "graph_constraints_or_arc_demonstrations_only"}
    genome.aggregation_rules = {"selection": institution.aggregation,
        "history_per_worker": institution.history_per_worker,
        "peer_start_round": institution.peer_start_round,
        "visibility": "direct_edges_only"}
    # A direct edge is a directed path of length one. Multi-hop transfer requires
    # an intermediate worker to write a new artifact with explicit lineage.
    return BlackboardStore(genome, transitive_visibility=False)


def visible_board(
    store: BlackboardStore, institution: Institution, *, slot: int, round_index: int,
    mode: str,
) -> tuple[list[dict[str, Any]], dict[str, BlackboardRecord]]:
    if mode == "independent":
        return [], {}
    node = f"worker_{slot:03d}"
    records = store.worker_readable_records(node, read_policy="agent_organized_coordination")
    eligible: list[BlackboardRecord] = []
    for record in records:
        is_peer = record.creator_node_id != node
        if is_peer and (mode == "no_peer" or round_index < institution.peer_start_round):
            continue
        if is_peer and record.artifact_type == "proposal":
            evaluation = record.content["evaluation"]
            if institution.peer_gate == "valid" and not evaluation["valid"]:
                continue
            if institution.peer_gate == "public_pass" and not evaluation["public_pass"]:
                continue
        eligible.append(record)
    selected: list[BlackboardRecord] = []
    for creator in store.genome.node_ids:
        for artifact in ("proposal", "coordination_intent"):
            matching = [r for r in eligible if r.creator_node_id == creator and r.artifact_type == artifact]
            selected.extend(matching[-institution.history_per_worker:])
    selected.sort(key=lambda r: (r.timestamp, r.record_id))
    board = [{"record_id": r.record_id, "creator": r.creator_node_id,
              "evidence_status": r.evidence_status.value,
              "artifact_type": r.artifact_type, "content": r.content} for r in selected]
    return board, {r.record_id: r for r in selected}


def eligible_coloring_parents(visible: dict[str, BlackboardRecord]) -> list[str]:
    """Visible, syntax-valid graph proposals, independent of coloring score."""
    return sorted(record_id for record_id, record in visible.items()
        if record.artifact_type == "proposal"
        and record.evidence_status in {EvidenceStatus.FORMAT_VALID, EvidenceStatus.VALIDATED,
                                       EvidenceStatus.VERIFIED_CERTIFIED}
        and record.content["evaluation"]["valid"])


def select_record(records: list[BlackboardRecord], rule: str, *, independent: bool) -> BlackboardRecord | None:
    """Vote on whole answers, with deterministic first-record tie breaking."""
    valid = [r for r in records if r.artifact_type == "proposal" and r.content["evaluation"]["valid"]]
    if rule == "public_score_plurality" and any(r.content["evaluation"]["public_pass"] for r in valid):
        # Archive independently public-checked candidates before assigning
        # one vote per worker, so further budget use cannot erase a certificate.
        valid = [r for r in valid if r.content["evaluation"]["public_pass"]]
    if not independent:
        # Each worker has one current vote; repeated self-corrections cannot
        # manufacture a majority by retaining all previous votes.
        latest = {r.creator_node_id: r for r in valid}
        valid = sorted(latest.values(), key=lambda r: r.timestamp)
    if rule == "public_score_plurality" and valid:
        scores = [r.content["evaluation"]["score"] for r in valid]
        # Unknown direct-grid consistency is not evidence against the grid.
        # Prefer fully example-consistent programs only when one exists;
        # otherwise all syntactically valid ARC guesses remain eligible.
        if any(r.content["evaluation"]["public_pass"] for r in valid):
            valid = [r for r in valid if r.content["evaluation"]["public_pass"]]
        elif all(s is not None for s in scores):
            best = max(scores)
            valid = [r for r in valid if r.content["evaluation"]["score"] == best]
    counts: dict[str, int] = {}
    for record in valid:
        key = digest(record.content["evaluation"]["output"])
        counts[key] = counts.get(key, 0) + 1
    return max(valid, key=lambda r: counts[digest(r.content["evaluation"]["output"])]) if valid else None


def run_episode(
    problem: PublicProblem, institution: Institution, config: CooperationConfig, *,
    client: CompletionClient, seed: int, trace_path: Path,
    mode: str = "cooperative", token_budget: int | None = None, single_call: bool = False,
    checkpoint: CheckpointSession | None = None, checkpoint_key: str | None = None,
    prepare_client: Callable[[], None] | None = None,
) -> EpisodeResult:
    """Run with a supplied client. CLI authorizes live execution separately.

    All arms receive the same total prompt + completion (including reasoning)
    token allowance. Calls are never used as a proxy for token matching.
    """
    if mode not in {"cooperative", "independent", "solo", "no_peer"}:
        raise ValueError("unknown episode mode")
    if single_call and (institution.workers != 1 or mode != "independent"):
        raise ValueError("single-call calibration requires one independent worker")
    budget = config.token_budget if token_budget is None else token_budget
    if not 1 <= budget <= config.token_budget:
        raise ValueError("episode budget exceeds the frozen ceiling")
    identity = {"problem": problem.model_dump(), "institution": institution.model_dump(),
        "seed": seed, "mode": mode, "single_call": single_call, "token_budget": budget,
        "worker": config.worker.model_dump(), "template": prompt_template(problem.family, config.protocol)}
    namespace = checkpoint_key or digest(identity)
    if checkpoint is not None:
        saved = checkpoint.load_value(namespace, "episodes", identity=identity)
        if saved is not None:
            if not trace_path.is_file():
                raise CheckpointError("completed episode trace is missing")
            prefix = trace_path.read_bytes()[:saved["trace_bytes"]]
            if content_hash(prefix.hex()) != saved["trace_hash"]:
                raise CheckpointError("completed episode trace changed")
            return EpisodeResult.model_validate(saved["result"])
        checkpoint.preserve_partial_trace(trace_path)
    durable_directory(trace_path.parent)
    with trace_path.open("x"):
        pass
    fsync_directory(trace_path.parent)
    trace = JsonlTrace(trace_path)
    store = institution_store(institution, seed=seed, protocol=config.protocol)
    template = prompt_template(problem.family, config.protocol)
    schema = (graph_action_schema(problem, []) if config.protocol == "cooperation_v1.2.0"
              else proposal_schema(problem))
    trace.append("episode_start", protocol=config.protocol, seed=seed, mode=mode, single_call=single_call,
        problem=problem.model_dump(), institution=institution.model_dump(),
        genome=store.genome.model_dump(mode="json"), schema=schema,
        template=template, template_hash=digest(template), worker=config.worker.model_dump(),
        token_budget=budget)
    prompt_tokens = completion_tokens = calls = invalid = round_index = 0
    bb_offset = 0
    model_seconds = 0.0
    start = time.monotonic()
    metrics: dict[str, Any] = {"cross_worker_parent_uses": 0, "cross_worker_improvements": 0,
        "cross_worker_copies": 0, "novel_cross_worker_outputs": 0,
        "invalid_parent_references": 0, "first_valid_call": None,
        "first_public_pass_call": None, "first_public_pass_tokens": None,
        "first_public_pass_seconds": None, "public_pass_calls": 0, "program_calls": 0,
        "best_public_score": 0.0, "read_record_count": 0, "rejected_records_read": 0}
    ancestors: dict[str, set[str]] = {}
    outputs_seen: set[str] = set()
    action_histograms: dict[str, dict[str, int]] = {}
    replayed_calls = 0
    # The current API client has at most four transport attempts with 1/2/4 s
    # backoff. Reserve conservatively, independently of model token limits.
    request_seconds = config.worker.timeout * (4 if config.worker.backend == "api" else 1) + 14

    def flush_board() -> None:
        nonlocal bb_offset
        for event in store.events[bb_offset:]:
            trace.append("blackboard", transition=event.model_dump(mode="json"))
        bb_offset = len(store.events)

    def prepare(slot: int, allowance: int) -> PendingCall | None:
        board, visible = visible_board(store, institution, slot=slot,
            round_index=round_index, mode=mode)
        payload = {"problem": problem.payload, "worker": f"worker_{slot:03d}", "board": board}
        response_schema = schema
        if config.protocol == "cooperation_v1.2.0":
            parent_ids = eligible_coloring_parents(visible)
            response_schema = graph_action_schema(problem, parent_ids)
            payload["available_parent_ids"] = parent_ids
        if config.protocol in {"cooperation_v1.1.0", "cooperation_v1.2.0"}:
            payload = compact_graph_payload(payload, problem)
        prompt = template + "\n" + json.dumps(payload, sort_keys=True, separators=(",", ":"))
        # UTF-8 bytes + envelope reserve is a conservative bound, checked
        # against reported usage; no context is summarized or silently pruned.
        reservation = len(prompt.encode()) + 256
        if config.protocol == "cooperation_v1.2.0":
            # Account for the entire per-call schema as well as prompt text.
            reservation += len(json.dumps(response_schema, sort_keys=True).encode())
        context_left = ((config.worker.num_ctx - reservation) if config.worker.num_ctx else allowance)
        maximum = config.worker.num_predict
        # Keep the complete reasoning allowance frozen even at the budget tail.
        # An artificially shortened reasoning call is a different worker condition.
        if maximum > allowance - reservation or maximum > context_left:
            return None
        call_seed = int(digest([seed, round_index, slot]).split(":")[1][:8], 16) % (2**31)
        return PendingCall(slot, call_seed, prompt, maximum, reservation, visible, response_schema)

    def call_kwargs(pending: PendingCall) -> dict[str, Any]:
        kwargs = dict(model_tag=config.worker.model_tag, temperature=config.worker.temperature,
            top_p=config.worker.top_p, seed=pending.seed, num_predict=pending.max_completion,
            num_ctx=config.worker.num_ctx, response_format=pending.response_schema,
            reasoning_effort=config.worker.reasoning_effort)
        if config.worker.backend == "api":
            kwargs["require_parameters"] = True
        return kwargs

    def complete(pending: PendingCall) -> tuple[CompletionResponse | None, Exception | None, float, bool]:
        started = time.monotonic()
        kwargs = call_kwargs(pending)
        try:
            if checkpoint is not None:
                saved = checkpoint.call(namespace, f"round_{round_index}_slot_{pending.slot}",
                    request={"prompt": pending.prompt, "kwargs": kwargs},
                    invoke=lambda: client.complete_response(pending.prompt, **kwargs),
                    required_seconds=request_seconds, prepare=prepare_client)
                return saved.response, None, saved.seconds, saved.replayed
            if prepare_client is not None:
                prepare_client()
            response = client.complete_response(pending.prompt, **kwargs)
            return response, None, time.monotonic() - started, False
        except Exception as exc:
            # Provider exception strings may include sensitive endpoint/body data.
            return None, exc, time.monotonic() - started, False

    def commit(pending: PendingCall, response: CompletionResponse) -> None:
        nonlocal calls, invalid, prompt_tokens, completion_tokens
        calls += 1
        prompt_tokens += response.prompt_tokens
        completion_tokens += response.completion_tokens
        record_id = f"proposal_{calls:06d}"
        node = f"worker_{pending.slot:03d}"
        parents: list[str] = []
        action: dict[str, Any] | None = None
        note = ""
        try:
            proposal = (parse_graph_action(response.text, pending.response_schema)
                        if config.protocol == "cooperation_v1.2.0"
                        else parse_proposal(problem, response.text))
            action, note, parents = proposal["action"], proposal["note"], proposal["parents"]
            for parent in parents:
                record = pending.visible.get(parent)
                if (record is None or record.artifact_type != "proposal"
                        or record.evidence_status in {EvidenceStatus.REJECTED, EvidenceStatus.INCOMPLETE}):
                    metrics["invalid_parent_references"] += 1
                    raise ValueError("parent must be a visible, non-rejected proposal")
            if action["kind"] == "patch" and len(parents) != 1:
                raise ValueError("patch requires exactly one parent")
            parent_output = (pending.visible[parents[0]].content["evaluation"]["output"] if parents else None)
            evaluation = evaluate_proposal(problem, action, parent_output=parent_output, seed=pending.seed)
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            evaluation = PublicEvaluation(valid=False, errors=[str(exc)])
            parents = []
        if not evaluation.valid:
            invalid += 1
        elif metrics["first_valid_call"] is None:
            metrics["first_valid_call"] = calls
        if evaluation.public_pass:
            metrics["public_pass_calls"] += 1
            if metrics["first_public_pass_call"] is None:
                metrics["first_public_pass_call"] = calls
                metrics["first_public_pass_tokens"] = prompt_tokens + completion_tokens
                metrics["first_public_pass_seconds"] = time.monotonic() - start
        if evaluation.score is not None:
            metrics["best_public_score"] = max(metrics["best_public_score"], evaluation.score)
        metrics["read_record_count"] += len(pending.visible)
        metrics["rejected_records_read"] += sum(r.evidence_status == EvidenceStatus.REJECTED
                                                for r in pending.visible.values())
        metrics["program_calls"] += int(action is not None and action.get("kind") == "program")
        output_key = digest(evaluation.output)
        peer_parents = [pending.visible[p] for p in parents if pending.visible[p].creator_node_id != node]
        if evaluation.valid and peer_parents:
            metrics["cross_worker_parent_uses"] += 1
            copied = any(evaluation.output == p.content["evaluation"]["output"] for p in peer_parents)
            metrics["cross_worker_copies"] += int(copied)
            metrics["novel_cross_worker_outputs"] += int(output_key not in outputs_seen)
            parent_scores = [p.content["evaluation"]["score"] for p in peer_parents]
            if evaluation.score is not None and all(s is not None for s in parent_scores):
                metrics["cross_worker_improvements"] += int(evaluation.score > max(parent_scores))
        if evaluation.valid:
            outputs_seen.add(output_key)
            counts = action_histograms.setdefault(node, {})
            action_types = ([f"op:{op['op']}" for op in action["program"]] if action["kind"] == "program"
                            else [f"node:{move['node']}" for move in action["moves"]] if action["kind"] == "patch"
                            else [action["kind"]])
            for action_type in action_types:
                counts[action_type] = counts.get(action_type, 0) + 1
        ancestors[record_id] = {node}.union(*(ancestors[p] for p in parents))
        # Search lineage is not a proof dependency. Final verification rechecks
        # the complete output independently; no draft is promoted as its premise.
        record = BlackboardRecord(record_id=record_id, parent_ids=parents, creator_node_id=node,
            artifact_type="proposal", content={"action": action, "evaluation": evaluation.model_dump()},
            evidence_status=EvidenceStatus.DRAFT, dependencies=[], timestamp=float(calls),
            problem_family=problem.family, problem_id=problem.problem_id)
        store.add_record(record)
        store.transition(record_id, EvidenceStatus.FORMAT_VALID if evaluation.valid else EvidenceStatus.REJECTED)
        if note and institution.write_notes:
            note_id = f"note_{calls:06d}"
            store.add_record(BlackboardRecord(record_id=note_id, creator_node_id=node,
                artifact_type="coordination_intent", content={"note": note, "proposal_record_id": record_id},
                evidence_status=EvidenceStatus.DRAFT, timestamp=calls + 0.1,
                problem_family=problem.family, problem_id=problem.problem_id))
            store.transition(note_id, EvidenceStatus.PLAUSIBLE)
        trace.append("learning_record", record_id=record_id, attempt_successful=evaluation.public_pass,
            success_scope="public_constraints_only", errors=evaluation.errors,
            trace_log_path=str(trace_path), tokens_so_far=prompt_tokens + completion_tokens)
        flush_board()

    while True:
        made_call = False
        groups = ([institution.order] if institution.schedule == "synchronous"
                  else [[slot] for slot in institution.order])
        for group in groups:
            remaining = budget - prompt_tokens - completion_tokens
            # Divide the wave's remaining reserve equally; returned unused tokens
            # become available next wave. At the tail, a smaller feasible wave
            # can use the remainder without discarding records from its context.
            pending = [p for slot in group if (p := prepare(slot, remaining // len(group))) is not None]
            if not pending:
                for width in range(len(group) - 1, 0, -1):
                    pending = [p for slot in group[:width]
                               if (p := prepare(slot, remaining // width)) is not None]
                    if pending:
                        break
            flush_board()
            if not pending:
                continue
            if checkpoint is not None:
                cached = [checkpoint.validate_call(namespace, f"round_{round_index}_slot_{p.slot}",
                    request={"prompt": p.prompt, "kwargs": call_kwargs(p)}) for p in pending]
                if not all(cached):
                    checkpoint.control.check(required_seconds=request_seconds * math.ceil(
                        sum(not value for value in cached) / config.worker.concurrency_limit))
            for p in pending:
                trace.append("call_started", round_index=round_index, slot=p.slot, seed=p.seed,
                    prompt=p.prompt, max_completion=p.max_completion,
                    prompt_reservation=p.prompt_reservation, visible_ids=list(p.visible),
                    response_schema=p.response_schema)
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=min(config.worker.concurrency_limit, len(pending))) as pool:
                responses = list(pool.map(complete, pending))
            model_seconds += time.monotonic() - started
            failure = False
            interruption: CheckpointError | None = None
            for p, (response, error, elapsed, replayed) in zip(pending, responses):
                replayed_calls += int(replayed)
                trace.append("call_completed", round_index=round_index, slot=p.slot, seed=p.seed,
                    error_type=type(error).__name__ if error is not None else None, seconds=elapsed,
                    from_checkpoint=replayed,
                    response=(vars(response) if response is not None else None))
                if isinstance(error, CheckpointError):
                    if interruption is None or not isinstance(error, PauseRequested):
                        interruption = error
                    continue
                if response is None:
                    failure = True
                    trace.append("learning_record", attempt_successful=False, seed=p.seed, slot=p.slot,
                        success_scope="public_constraints_only", errors=["transport_failure"],
                        trace_log_path=str(trace_path))
                    continue
                valid_usage = (response.token_count_source == "provider"
                    and type(response.prompt_tokens) is int and type(response.completion_tokens) is int
                    and response.prompt_tokens >= 0 and response.completion_tokens >= 0
                    and response.prompt_tokens + response.completion_tokens > 0
                    and response.prompt_tokens <= p.prompt_reservation
                    and response.completion_tokens <= p.max_completion
                    and response.provider_token_usage.get("api_attempts", 1) == 1)
                if not valid_usage:
                    failure = True
                    trace.append("learning_record", attempt_successful=False, seed=p.seed, slot=p.slot,
                        success_scope="public_constraints_only", errors=["unaccounted_provider_usage"],
                        trace_log_path=str(trace_path))
                    continue
                commit(p, response)
            if interruption is not None:
                trace.append("episode_paused" if isinstance(interruption, PauseRequested) else "episode_blocked",
                             reason=type(interruption).__name__)
                raise interruption
            if failure:
                trace.append("episode_aborted", reason="transport_or_usage_not_fully_accounted")
                raise RuntimeError("episode incomplete; inspect retained trace before starting a new condition")
            if prompt_tokens + completion_tokens > budget:
                raise RuntimeError("provider exceeded frozen token budget")
            made_call = True
        round_index += 1
        if not made_call or single_call:
            break
    winner = select_record(store.query(), institution.aggregation, independent=mode == "independent")
    elapsed = time.monotonic() - start
    metrics.update(unique_outputs=len(outputs_seen),
        selected_lineage_workers=len(ancestors.get(winner.record_id, set())) if winner else 0,
        model_seconds=model_seconds, coordination_seconds=max(0.0, elapsed - model_seconds),
        coordination_fraction=max(0.0, elapsed - model_seconds) / elapsed if elapsed else 0.0,
        unused_tokens=budget - prompt_tokens - completion_tokens,
        stop_reason="single_call_calibration" if single_call else "no_affordable_full_completion",
        action_histograms=action_histograms,
        specialization_bits=specialization_bits(action_histograms),
        evidence_scope="no_test_correctness_feedback")
    metrics["replayed_calls"] = replayed_calls
    if replayed_calls:
        # Downtime and reconstruction must not masquerade as model speed.
        metrics.update(first_public_pass_seconds=None, model_seconds=None,
            coordination_seconds=None, coordination_fraction=None,
            timing_note="interrupted episode reconstructed; original per-call times remain in call checkpoints")
    result = EpisodeResult(problem_id=problem.problem_id,
        output=winner.content["evaluation"]["output"] if winner else None,
        selected_record_id=winner.record_id if winner else None,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        token_budget=budget, calls=calls, invalid_calls=invalid, exhausted=not single_call,
        metrics=metrics, trace_path=str(trace_path))
    trace.append("episode_committed", result=result.model_dump())
    if checkpoint is not None:
        data = trace_path.read_bytes()
        checkpoint.save_value(namespace, "episodes", {"result": result.model_dump(),
            "trace_bytes": len(data), "trace_hash": content_hash(data.hex())}, identity=identity)
    return result
