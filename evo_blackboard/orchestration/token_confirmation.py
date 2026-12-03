"""Complete 25-call groups under equal ceilings; no task answers enter this module."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evo_blackboard.agents.board_rules_client import BoardClient
from evo_blackboard.agents.schema_translation import build_response_format, validate_instance
from evo_blackboard.benchmarks.arc_agi import parse_arc_response, plurality_vote
from evo_blackboard.experiments.checkpoint import CheckpointSession, content_hash
from evo_blackboard.genomes.board_rules_study import BoardProposal, PublicBoardProblem
from evo_blackboard.genomes.contracts import EvidenceStatus
from evo_blackboard.genomes.token_confirmation import ConfirmationConfig, ConfirmationEpisode, TrialReservation
from evo_blackboard.orchestration.board_rules import BudgetError, StudyLedger, completion_text, finish_reason


def derived_seed(seed: int, *parts: Any) -> int:
    return int(content_hash([seed, *parts])[:8], 16)


def prompt_bundle() -> dict[str, str]:
    return json.loads((Path(__file__).resolve().parents[1] /
        "agents/prompts/arc_token_confirmation_v1.0.0.json").read_text())


def response_schema(config: ConfirmationConfig) -> dict[str, Any]:
    return {"type": "object", "properties": {
        "output": {"type": "array", "minItems": 1, "maxItems": 30, "items": {
            "type": "array", "minItems": 1, "maxItems": 30,
            "items": {"type": "integer", "enum": list(range(10))}}},
        "rationale": {"type": "string", "maxLength": config.max_rationale_chars},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
        "required": ["output", "rationale", "confidence"], "additionalProperties": False}


def request_for(problem: PublicBoardProblem, visible: list[BoardProposal], config: ConfirmationConfig,
                *, seed: int) -> dict[str, Any]:
    bundle = prompt_bundle()
    # Exact structured records, without correctness, scores or paraphrases.
    records = [r.model_dump(mode="json", include={"record_id", "evidence_status", "grid", "rationale", "confidence"})
               for r in visible]
    schema = response_schema(config)
    prompt = "\n\n".join([bundle["task"].format(examples=json.dumps(problem.examples), input=json.dumps(problem.input)),
        bundle["board"].format(records=json.dumps(records)), bundle["reply"].format(schema=json.dumps(schema))])
    response_format = build_response_format(schema)
    response_format.pop("_unenforced_server_side", None)
    w = config.worker
    body = {"model": w.model, "messages": [{"role": "user", "content": prompt}],
        "temperature": w.temperature, "top_p": w.top_p, "seed": seed,
        "max_tokens": w.max_completion_tokens, "reasoning": {"effort": w.effort},
        "provider": {"order": [w.provider], "allow_fallbacks": False, "require_parameters": True},
        "response_format": response_format}
    # Conservative reservation, NOT an exact tokenizer. Every receipt is checked
    # against it; an upstream overrun invalidates execution and remains durable.
    return {"endpoint": w.endpoint, "body": body,
            "prompt_reserve": len(json.dumps(body, sort_keys=True).encode()) + 512}


def trial_reservation(problem: PublicBoardProblem, arm: str, config: ConfirmationConfig,
                      *, seed: int) -> TrialReservation:
    if type(seed) is not int or arm not in {"voting", "blackboard", "no_peer", "solo"}:
        raise ValueError("explicit seed and supported arm required")
    count = config.proposers if arm == "blackboard" else 1 if arm == "solo" else 0
    largest = [BoardProposal(record_id="f" * 64, slot=i, cycle=0, round=0,
        grid=[[9] * 30 for _ in range(30)], rationale="\U0010ffff" * config.max_rationale_chars,
        confidence="medium", evidence_status=EvidenceStatus.FORMAT_VALID) for i in range(count)]
    blind = request_for(problem, [], config, seed=2**32 - 1)["prompt_reserve"]
    board = request_for(problem, largest, config, seed=2**32 - 1)["prompt_reserve"]
    initial, final = ((0, 1) if arm == "solo" else (config.proposers, config.agents - config.proposers)
                      if arm in {"blackboard", "no_peer"} else (config.agents, 0))
    cap = config.worker.max_completion_tokens
    return TrialReservation(initial_calls=initial, final_calls=final, initial_prompt=blind,
        final_prompt=board, completion_cap=cap, total=initial * (blind + cap) + final * (board + cap))


def run_episode(problem: PublicBoardProblem, arm: str, allowance: int, config: ConfirmationConfig,
                *, seed: int, namespace: str, session: CheckpointSession,
                ledger: StudyLedger, client: BoardClient) -> ConfirmationEpisode:
    identity = {"fingerprint": session.fingerprint, "problem": problem.model_dump(),
                "arm": arm, "allowance": allowance, "seed": seed}
    bound = trial_reservation(problem, arm, config, seed=seed)
    if allowance < bound.total:
        raise BudgetError("allowance cannot admit one complete trial")
    # Replay even completed episodes to check exact request/state consistency.
    # All responses are local receipts on resume; no saved request is reissued.
    records: list[BoardProposal] = []
    terminal: list[BoardProposal] = []
    p = c = reasoning = reasoning_calls = invalid = truncated = cycle = 0
    while p + c + bound.total <= allowance:
        session.control.check()
        admission_id = {**identity, "cycle": cycle, "bound": bound.model_dump()}
        admission = {"episode_tokens_before": p + c, "reserved_tokens": bound.total}
        session.save_value(f"{namespace}/trial/{cycle}", "trial_admissions", admission, identity=admission_id)
        history: list[BoardProposal] = []
        wave: list[BoardProposal] = []
        for stage, count in enumerate((bound.initial_calls, bound.final_calls)):
            wave = []
            for slot in range(count):
                if arm == "solo":
                    visible = terminal[-1:]
                else:
                    visible = history if arm == "blackboard" and stage == 1 else []
                key = f"trial{cycle}/stage{stage}/slot{slot}"
                call_id = content_hash([session.phase, namespace, key])
                req = request_for(problem, visible, config, seed=derived_seed(seed, cycle, stage, slot))
                maximum = bound.initial_prompt if stage == 0 else bound.final_prompt
                if req["prompt_reserve"] > maximum or p + c + req["prompt_reserve"] + bound.completion_cap > allowance:
                    raise BudgetError("actual request exceeds complete-trial reservation")
                session.validate_call(namespace, key, request=req)
                ledger.reserve_wave([(call_id, req)])
                saved = session.call(namespace, key, request=req, invoke=lambda: client.send(req["body"]),
                    required_seconds=config.worker.timeout, prepare=client.prepare)
                ledger.consume(call_id, req, saved.response)
                p += saved.response.prompt_tokens
                c += saved.response.completion_tokens
                if "reasoning_tokens" in saved.response.provider_token_usage:
                    reasoning += saved.response.provider_token_usage["reasoning_tokens"]
                    reasoning_calls += 1
                reason = finish_reason(saved.response)
                text = completion_text(saved.response)
                grid, _, errors = parse_arc_response(text)
                payload: dict[str, Any] = {}
                try:
                    payload = json.loads(text)
                    validate_instance(payload, response_schema(config))
                except (ValueError, TypeError, RecursionError):
                    errors = [*errors, "response schema failed"]
                if reason != "stop":
                    errors = [*errors, "non-stop or missing finish reason"]
                truncated += int(reason == "length")
                invalid += int(bool(errors))
                record = BoardProposal(record_id=call_id, slot=slot, cycle=cycle, round=stage,
                    grid=None if errors else grid,
                    rationale=None if errors else payload["rationale"],
                    confidence=None if errors else payload["confidence"],
                    evidence_status=EvidenceStatus.REJECTED if errors else EvidenceStatus.FORMAT_VALID,
                    read_record_ids=[v.record_id for v in visible], errors=errors)
                # Reading a rejected proposal is visible negative evidence, not a
                # certified dependency. Exact scoring happens only outside here.
                records.append(record)
                wave.append(record)
                session.save_value(f"{namespace}/{key}", "records", record.model_dump(mode="json"),
                                   identity={"request": req, "episode": identity})
            if stage == 0:
                history = wave
        completed = history if arm == "voting" else wave
        terminal.extend(completed)
        cycle += 1
    output = (next((r.grid for r in reversed(terminal) if r.grid is not None), None) if arm == "solo"
              else plurality_vote([r.grid for r in terminal])[0])
    result = ConfirmationEpisode(arm=arm, problem_id=problem.problem_id, seed=seed, allowance=allowance,
        prompt_tokens=p, completion_tokens=c, reasoning_tokens=reasoning if reasoning_calls == len(records) else None,
        reasoning_usage_calls=reasoning_calls, total_tokens=p + c, remaining_tokens=allowance - p - c,
        calls=len(records), invalid_calls=invalid, truncated_calls=truncated, trials=cycle,
        trial_reservation=bound.total, records=records, vote_record_ids=[r.record_id for r in terminal], output=output)
    session.save_value(namespace, "episodes", result.model_dump(mode="json"), identity=identity)
    return result
