"""Budgeted board episodes reconstructed from durable per-call receipts."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import threading
from typing import Any, Literal

from evo_blackboard.agents.board_rules_client import BoardClient
from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.agents.schema_translation import build_response_format, validate_instance
from evo_blackboard.benchmarks.arc_agi import parse_arc_response, plurality_vote
from evo_blackboard.experiments.board_rules import BoardRules, board_source_round, planned_board_rounds
from evo_blackboard.experiments.checkpoint import (
    CheckpointError, CheckpointSession, UnknownCallOutcome, content_hash, read_checkpoint,
)
from evo_blackboard.genomes.board_rules_study import (
    COMPLETE_TRIAL_PROTOCOLS, BoardExecutionMetrics, BoardProposal, BoardStudyConfig, BoardTrialBudget,
    BoardUnitResult, PublicBoardProblem,
)
from evo_blackboard.genomes.contracts import EvidenceStatus


class BudgetError(CheckpointError):
    pass


def completion_text(response: CompletionResponse) -> str:
    if not response.provider_token_usage.get("wire_response_json"):
        return response.text
    try:
        payload = json.loads(response.text)
        content = payload["choices"][0]["message"]["content"]
    except (ValueError, KeyError, TypeError, IndexError):
        return ""
    return content if isinstance(content, str) else ""


def accounted_tokens(response: CompletionResponse, request: dict[str, Any]) -> int:
    """OpenRouter completion tokens already include reasoning tokens."""
    p, c = response.prompt_tokens, response.completion_tokens
    if (response.token_count_source != "provider" or type(p) is not int or type(c) is not int
            or p < 0 or c < 0 or p + c <= 0
            or response.provider_token_usage.get("api_attempts", 1) != 1):
        raise BudgetError("durable response has unknown usage or hidden retries; audit required")
    usage = response.provider_token_usage
    if "total_tokens" in usage and usage["total_tokens"] != p + c:
        raise BudgetError("provider usage categories do not reconcile")
    if not 0 <= usage.get("reasoning_tokens", 0) <= c:
        raise BudgetError("reasoning token accounting is inconsistent")
    if p > request["prompt_reserve"] or c > request["body"]["max_tokens"]:
        raise BudgetError("provider exceeded its durable reservation; audit required")
    return p + c


class StudyLedger:
    """Rebuild total cost from receipts, including partially completed units.

    Waves parallelize at most five workers. Episodes may also run concurrently
    (operational --episode-concurrency); every mutation is serialized by a lock,
    and each in-flight episode holds its admitted complete-trial reservation so
    concurrent admissions cannot jointly exceed the frozen study ceiling.
    """

    def __init__(self, session: CheckpointSession, limit: int):
        self.limit = limit
        self.used = 0
        self._lock = threading.RLock()
        self.held: dict[str, int] = {}
        self.saved: set[str] = set()
        requests = {p.stem: p for p in (session.root / "requests").glob("*/*.json")}
        responses = {p.stem: p for p in (session.root / "responses").glob("*/*.json")}
        if requests.keys() - responses.keys():
            raise UnknownCallOutcome("study contains requests without durable responses; audit required")
        if responses.keys() - requests.keys():
            raise CheckpointError("study contains orphan response receipts")
        for key, path in requests.items():
            req = read_checkpoint(path)
            res = read_checkpoint(responses[key])
            if req["request_hash"] != content_hash(req["request"]) or res["request_hash"] != req["request_hash"]:
                raise CheckpointError("request/response receipt identity changed")
            self.used += accounted_tokens(CompletionResponse(**res["response"]), req["request"])
            self.saved.add(key)
        if self.used > self.limit:
            raise BudgetError("saved study consumption exceeds its frozen budget")

    def reserve_wave(self, pending: list[tuple[str, dict[str, Any]]]) -> None:
        with self._lock:
            required = sum(r["prompt_reserve"] + r["body"]["max_tokens"]
                           for key, r in pending if key not in self.saved)
            if self.used + required > self.limit:
                raise BudgetError("study budget cannot admit this wave; saved work retained")

    def admit_trial(self, namespace: str, required: int) -> int:
        """Hold one complete-trial reservation per in-flight episode; return study use."""
        with self._lock:
            others = sum(v for k, v in self.held.items() if k != namespace)
            if self.used + others + required > self.limit:
                raise BudgetError("study budget cannot admit a complete trial; saved work retained")
            self.held[namespace] = required
            return self.used

    def hold(self, namespace: str, required: int) -> None:
        """Re-establish a resumed trial's hold; its durable admission already passed."""
        with self._lock:
            self.held[namespace] = required

    def release(self, namespace: str) -> None:
        with self._lock:
            self.held.pop(namespace, None)

    def any_saved(self, keys: set[str]) -> bool:
        with self._lock:
            return bool(keys & self.saved)

    def count_fresh(self, keys: list[str]) -> int:
        with self._lock:
            return sum(key not in self.saved for key in keys)

    def consume(self, key: str, request: dict[str, Any], response: CompletionResponse) -> int:
        amount = accounted_tokens(response, request)
        with self._lock:
            if key not in self.saved:
                self.saved.add(key)
                self.used += amount
        return amount


def prompt_bundle(protocol: str = "board_rules_v3.0.0") -> dict[str, Any]:
    if protocol not in {"board_rules_v3.0.0", "board_rules_v3.1.0", "board_rules_v3.2.0"}:
        raise ValueError("unsupported prompt protocol")
    path = Path(__file__).resolve().parents[1] / "agents/prompts" / (protocol + ".json")
    return json.loads(path.read_text())


def schema_for(rules: BoardRules, config: BoardStudyConfig | None = None) -> dict[str, Any]:
    props: dict[str, Any] = {"output": {"type": "array", "items": {
        "type": "array", "items": {"type": "integer", "enum": list(range(10))}}}}
    if rules.post_content != "proposal":
        props["rationale"] = {"type": "string"}
    if rules.post_content == "proposal_rationale_confidence":
        props["confidence"] = {"type": "string", "enum": ["low", "medium", "high"]}
    if config is not None and config.protocol in COMPLETE_TRIAL_PROTOCOLS:
        for array in (props["output"], props["output"]["items"]):
            array.update(minItems=1, maxItems=config.content.max_grid_side)
        if "rationale" in props:
            props["rationale"]["maxLength"] = config.content.max_rationale_chars
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def render(problem: PublicBoardProblem, rules: BoardRules, visible: list[BoardProposal], *,
           board_round: bool, config: BoardStudyConfig | None = None) -> str:
    bundle = prompt_bundle(config.protocol if config else "board_rules_v3.0.0")
    schema = schema_for(rules, config)
    parts = [bundle["task"].format(examples=json.dumps(problem.examples), input=json.dumps(problem.input))]
    if board_round:
        records = [{"record_id": r.record_id, "evidence_status": r.evidence_status.value,
                    "grid": r.grid, "rationale": r.rationale, "confidence": r.confidence} for r in visible]
        parts.append(bundle["board"].format(records=json.dumps(records), policy=bundle["policies"][rules.adopt_policy]))
    parts.append(bundle["reply"].format(schema=json.dumps(schema)))
    return "\n\n".join(parts)


def make_request(config: BoardStudyConfig, prompt: str, rules: BoardRules, *, seed: int,
                 maximum: int) -> dict[str, Any]:
    response_format = build_response_format(schema_for(rules, config))
    response_format.pop("_unenforced_server_side", None)
    body = {"model": config.worker.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": config.worker.temperature, "top_p": config.worker.top_p,
            "seed": seed, "max_tokens": maximum, "reasoning": {"effort": config.worker.effort},
            "response_format": response_format}
    wire_bytes = len(json.dumps(body, sort_keys=True).encode())
    # Integer arithmetic implements ceil(0.75 * bytes) exactly.
    # v3.0 and v3.2 reserve full wire bytes; only v3.1 used the 0.75 coefficient.
    reserve = ((3 * wire_bytes + 3) // 4 if config.protocol == "board_rules_v3.1.0" else wire_bytes)
    return {"endpoint": config.worker.endpoint, "body": body, "prompt_reserve": reserve + 512}


def trial_budget(problem: PublicBoardProblem, rules: BoardRules, config: BoardStudyConfig, *,
                 mode: Literal["board", "independent", "no_peer"], seed: int) -> BoardTrialBudget:
    """Bound reservation arithmetic, not the provider's unknown tokenizer.

    A supplementary Unicode character takes twelve ASCII bytes in the inner
    JSON string (and fourteen after wire escaping), the maximum per code point.
    Valid grids are at most 30x30 single digits. Invalid records publish null
    content, which is smaller. Runtime uses fixed-width SHA-256 record IDs.
    """
    if config.protocol not in COMPLETE_TRIAL_PROTOCOLS or type(seed) is not int:
        raise ValueError("complete-trial bounds require v3.1 and an explicit integer seed")
    peers = []
    rounds = 0 if mode == "independent" else int(rules.board_rounds)
    if mode == "board":
        count = {"all_peers": config.workers - 1, "random_2": 2, "random_1": 1}[rules.read_scope]
        peers = [BoardProposal(record_id="f" * 64, slot=i, cycle=0, round=0,
            grid=[[9] * config.content.max_grid_side for _ in range(config.content.max_grid_side)],
            rationale=("\U0010ffff" * config.content.max_rationale_chars if rules.post_content != "proposal" else None),
            confidence="medium" if rules.post_content == "proposal_rationale_confidence" else None,
            evidence_status=EvidenceStatus.FORMAT_VALID) for i in range(count)]
    def reserve(board_round: bool) -> int:
        prompt = render(problem, rules, peers if board_round else [], board_round=board_round, config=config)
        return make_request(config, prompt, rules, seed=2**32 - 1,
                            maximum=config.worker.max_completion_tokens)["prompt_reserve"]
    blind, board = reserve(False), reserve(True) if rounds else 0
    cap = config.worker.max_completion_tokens
    return BoardTrialBudget(blind_prompt_reserve_per_call=blind, board_prompt_reserve_per_call=board,
        board_rounds=rounds, completion_cap=cap,
        required_tokens=config.workers * (blind + cap + rounds * (board + cap)))


def finish_reason(response: CompletionResponse) -> str | None:
    if not response.provider_token_usage.get("wire_response_json"):
        return None
    try:
        choice = json.loads(response.text)["choices"][0]
        reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        return reason if isinstance(reason, str) else None
    except (ValueError, TypeError, KeyError, IndexError):
        return None


def run_board_unit(problem: PublicBoardProblem, rules: BoardRules, config: BoardStudyConfig, *,
                   seed: int, namespace: str, mode: Literal["board", "independent", "no_peer"],
                   session: CheckpointSession, ledger: StudyLedger, client: BoardClient) -> BoardUnitResult:
    identity = {"problem": problem.model_dump(), "rules": rules.as_dict(), "seed": seed,
                "mode": mode, "config": config.model_dump(exclude={"checkpoint"})}
    saved = session.load_value(namespace, "episodes", identity=identity)
    if saved is not None:
        return BoardUnitResult.model_validate(saved)
    records: list[BoardProposal] = []
    terminal: list[BoardProposal] = []
    tokens = invalid = cycle = 0
    bounded = config.protocol in COMPLETE_TRIAL_PROTOCOLS
    bound = trial_budget(problem, rules, config, mode=mode, seed=seed) if bounded else None
    if bound and bound.required_tokens > config.budget.episode_tokens:
        raise BudgetError(f"initial complete trial needs {bound.required_tokens} tokens; "
                          f"episode allowance is {config.budget.episode_tokens}")
    planned = executed = skipped = truncated = unknown_finish = reduced = prompt_tokens = completion_tokens = 0
    stop = False
    while not stop:
        if bound:
            if tokens + bound.required_tokens > config.budget.episode_tokens:
                break
            admission_namespace = f"{namespace}_trial_{cycle}"
            admission_identity = {"episode": identity, "cycle": cycle, "bound": bound.model_dump()}
            admission = session.load_value(admission_namespace, "trial_admissions", identity=admission_identity)
            if admission is None:
                call_keys = {content_hash([session.phase, namespace, f"c{cycle}_r{r}_s{slot}"])
                             for r in range(bound.board_rounds + 1) for slot in range(config.workers)}
                if ledger.any_saved(call_keys):
                    raise CheckpointError("saved trial calls have no durable admission; audit required")
                study_before = ledger.admit_trial(namespace, bound.required_tokens)
                admission = {"episode_tokens_before": tokens, "study_tokens_before": study_before,
                             "reserved_tokens": bound.required_tokens}
                session.save_value(admission_namespace, "trial_admissions", admission, identity=admission_identity)
            elif admission["episode_tokens_before"] != tokens or admission["reserved_tokens"] != bound.required_tokens:
                raise CheckpointError("complete-trial admission differs from replay")
            else:
                ledger.hold(namespace, bound.required_tokens)
            # On resume the ledger already includes saved calls from this trial.
            # Its original durable admission must not reserve those costs twice.
        history: list[list[BoardProposal]] = []
        rounds = int(rules.board_rounds) if mode != "independent" else 0
        planned += rounds
        for round_index in range(rounds + 1):
            if round_index and rules.revise_when == "only_if_disagreement" and not planned_board_rounds(rules, [r.grid for r in history[0]]):
                skipped += rounds - round_index + 1
                break
            visible_lists = []
            pending: list[tuple[str, dict[str, Any]]] = []
            for slot in range(config.workers):
                peers = []
                if round_index and mode == "board":
                    source = history[board_source_round(rules, round_index + 1) - 1]
                    peers = [r for r in source if r.slot != slot]
                    if rules.read_scope != "all_peers":
                        k = 2 if rules.read_scope == "random_2" else 1
                        peers = random.Random(seed + cycle * 100_003 + round_index * 7919 + slot).sample(peers, k)
                visible_lists.append(peers)
                prompt = render(problem, rules, peers, board_round=bool(round_index), config=config)
                call_seed = int(content_hash([seed, cycle, round_index, slot])[:8], 16)
                request = make_request(config, prompt, rules, seed=call_seed, maximum=config.worker.max_completion_tokens)
                pending.append((f"c{cycle}_r{round_index}_s{slot}", request))
            available = config.budget.episode_tokens - tokens
            if bound:
                prompt_bound = bound.board_prompt_reserve_per_call if round_index else bound.blind_prompt_reserve_per_call
                if any(r["prompt_reserve"] > prompt_bound for _, r in pending):
                    raise BudgetError("actual request exceeded the complete-trial prompt bound; audit required")
                maximum = config.worker.max_completion_tokens
                if sum(r["prompt_reserve"] + maximum for _, r in pending) > available:
                    raise BudgetError("admitted trial cannot fit its next full wave; audit required")
            else:
                maximum = min(config.worker.max_completion_tokens,
                              (available - sum(r["prompt_reserve"] for _, r in pending)) // config.workers)
            if maximum < config.budget.min_completion_tokens:
                stop = True
                break
            for _, request in pending:
                # Keep the conservative reservation calculated with the maximum
                # configured token field; the exact final wire body is journaled.
                request["body"]["max_tokens"] = maximum
            keys = [content_hash([session.phase, namespace, key]) for key, _ in pending]
            for key, request in pending:
                session.validate_call(namespace, key, request=request)
            ledger.reserve_wave(list(zip(keys, [r for _, r in pending])))
            fresh = ledger.count_fresh(keys)
            if fresh:
                batches = (fresh + config.worker.concurrency - 1) // config.worker.concurrency
                session.control.check(required_seconds=batches * config.worker.timeout)

            def invoke(item: tuple[str, dict[str, Any]]):
                key, request = item
                return session.call(namespace, key, request=request,
                    invoke=lambda: client.send(request["body"]), required_seconds=config.worker.timeout,
                    prepare=client.prepare)

            with ThreadPoolExecutor(max_workers=config.worker.concurrency) as pool:
                futures = [pool.submit(invoke, item) for item in pending]
                results = []
                errors = []
                for future in futures:
                    try:
                        results.append(future.result())
                    except BaseException as exc:
                        results.append(None)
                        errors.append(exc)
            wave = []
            for slot, result in enumerate(results):
                if result is None:
                    continue
                key, request = pending[slot]
                tokens += ledger.consume(keys[slot], request, result.response)
                prompt_tokens += result.response.prompt_tokens
                completion_tokens += result.response.completion_tokens
                reason = finish_reason(result.response)
                truncated += int(reason == "length")
                unknown_finish += int(reason is None)
                reduced += int(request["body"]["max_tokens"] < config.worker.max_completion_tokens)
                text = completion_text(result.response)
                grid, _, parse_errors = parse_arc_response(text)
                payload: dict[str, Any] = {}
                try:
                    payload = json.loads(text)
                    validate_instance(payload, schema_for(rules, config))
                except (ValueError, TypeError, RecursionError):
                    parse_errors = [*parse_errors, "schema validation failed"]
                if bounded and reason == "length":
                    parse_errors = [*parse_errors, "provider completion truncated"]
                if parse_errors:
                    grid = None
                    invalid += 1
                record = BoardProposal(record_id=keys[slot] if bounded else key, slot=slot, cycle=cycle, round=round_index,
                    grid=grid, rationale=payload.get("rationale") if grid is not None else None,
                    confidence=payload.get("confidence") if grid is not None else None,
                    evidence_status=EvidenceStatus.REJECTED if parse_errors else EvidenceStatus.FORMAT_VALID,
                    read_record_ids=[r.record_id for r in visible_lists[slot]], errors=parse_errors)
                wave.append(record)
            if errors:
                # All futures have drained and persisted any received responses.
                uncertain = [error for error in errors if isinstance(error, UnknownCallOutcome)]
                raise (uncertain or errors)[0]
            records.extend(wave)
            history.append(wave)
            executed += int(round_index > 0)
        if bound and (not history or planned != executed + skipped):
            raise BudgetError("incomplete admitted trial cannot supply votes; audit required")
        if history:
            terminal.extend(history[-1])
        cycle += 1
    grid, _ = plurality_vote([r.grid for r in terminal])
    result = BoardUnitResult(problem_id=problem.problem_id, seed=seed, rules=rules.as_dict(), mode=mode,
        allowance=config.budget.episode_tokens, tokens=tokens, calls=len(records), invalid_calls=invalid,
        output=grid, records=records, vote_record_ids=[r.record_id for r in terminal],
        stop_reason=("insufficient_next_trial" if bounded else
                     "budget_reservation" if records else "no_affordable_initial_wave"),
        execution=BoardExecutionMetrics(trials_started=cycle, trials_completed=cycle,
            board_rounds_planned=planned, board_rounds_executed=executed,
            board_rounds_skipped_by_rule=skipped, board_rounds_omitted_for_budget=0,
            truncated_calls=truncated, finish_reason_unknown_calls=unknown_finish,
            reduced_completion_cap_calls=reduced, prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens, remaining_tokens=config.budget.episode_tokens - tokens,
            trial_reservation=bound.required_tokens) if bound else None)
    session.save_value(namespace, "episodes", result.model_dump(mode="json"), identity=identity)
    return result
