from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from evo_blackboard.agents.local_model import load_prompt_template
from evo_blackboard.benchmarks.prompting import (
    TYPE2_TASK_PROMPT_VERSION,
    validate_explicit_task_prompt,
)
from evo_blackboard.genomes.contracts import (
    BlackboardRecord,
    EvidenceStatus,
    Type2Problem,
    Type2ProvisionalAnswer,
    Type2SourceReference,
    ValidationReport,
)

TYPE2_PROMPT_VERSION = TYPE2_TASK_PROMPT_VERSION
TYPE2_PARSER_VERSION = "type2_parser_v2"
TYPE2_VERIFIER_VERSION = "external_adjudication_only_v2"
PROOF_CLAIM_TERMS = {
    "proved",
    "verified",
    "certified",
    "validated",
    "solved",
}
NON_ASSERTIVE_CERTIFICATION_CONTEXT = {
    "awaiting",
    "future",
    "must",
    "need",
    "needed",
    "needs",
    "never",
    "no",
    "not",
    "pending",
    "require",
    "required",
    "requires",
    "should",
    "uncertified",
    "unproved",
    "unvalidated",
    "unverified",
    "without",
}


@dataclass(frozen=True)
class Type2ParseResult:
    answer: Type2ProvisionalAnswer | None
    validation_report: ValidationReport
    payload: dict[str, Any]


def load_smoke_type2_problems() -> list[Type2Problem]:
    return [_type2_problem_bank()[0]]


def load_type2_problem_bank() -> list[Type2Problem]:
    return _type2_problem_bank()


def deterministic_type2_split(
    *,
    seed: int,
    evolution_count: int,
    held_out_count: int,
) -> tuple[list[Type2Problem], list[Type2Problem]]:
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    for name, count in (
        ("evolution_count", evolution_count),
        ("held_out_count", held_out_count),
    ):
        if type(count) is not int:
            raise TypeError(f"{name} must be an integer")
        if count < 1:
            raise ValueError(f"{name} must be at least 1")
    bank = _type2_problem_bank()
    requested = evolution_count + held_out_count
    if requested > len(bank):
        raise ValueError(f"requested {requested} Type 2 problems but only {len(bank)} are available")
    rng = random.Random(seed)
    ordered = bank[:]
    rng.shuffle(ordered)
    evolution = [problem.model_copy(update={"split_label": "evolution"}) for problem in ordered[:evolution_count]]
    held_out = [problem.model_copy(update={"split_label": "held_out"}) for problem in ordered[evolution_count:requested]]
    return evolution, held_out


def _type2_problem_bank() -> list[Type2Problem]:
    return [
        Type2Problem(
            problem_id="type2_smoke_001",
            statement=(
                "Suggest a provisional research strategy for comparing two deterministic graph-coloring "
                "solvers when only small smoke fixtures are currently available."
            ),
            domain_context="The output is a provisional planning artifact, not a correctness certificate.",
            source_documents=[
                Type2SourceReference(
                    source_id="src_smoke_protocol",
                    title="Smoke protocol notes",
                    excerpt="Prefer deterministic fixtures, traceable metrics, and delayed external adjudication.",
                )
            ],
            token_budget=1536,
            max_steps=3,
            split_label="bank",
        ),
        Type2Problem(
            problem_id="type2_proxy_002",
            statement=(
                "Propose a provisional rubric for ranking Type 2 resolution packages when no answer key "
                "or deterministic verifier is available at run time."
            ),
            domain_context="Proxy metrics must not be treated as benchmark correctness.",
            source_documents=[
                Type2SourceReference(
                    source_id="src_type2_proxy_metrics",
                    title="Type 2 proxy metric memo",
                    excerpt="Use consensus, dissent, source coverage, counterarguments, suggested checks, and cost as provisional quality signals.",
                )
            ],
            token_budget=1536,
            max_steps=3,
            split_label="bank",
        ),
        Type2Problem(
            problem_id="type2_adjudication_003",
            statement=(
                "Recommend a provisional plan for adding delayed human adjudication to Type 2 runs under "
                "a limited reviewer budget."
            ),
            domain_context="Adjudication must be linked after the original provisional trace instead of rewriting it.",
            source_documents=[
                Type2SourceReference(
                    source_id="src_adjudication_protocol",
                    title="Delayed adjudication protocol",
                    excerpt="Preserve provisional outputs, then append human review, empirical tests, formal checks, or external verifier records.",
                )
            ],
            token_budget=1536,
            max_steps=3,
            split_label="bank",
        ),
        Type2Problem(
            problem_id="type2_read_policy_004",
            statement=(
                "Draft a provisional evaluation plan for comparing two Type 2 blackboard read policies "
                "without letting workers treat provisional claims as ground truth."
            ),
            domain_context="Visible provisional records must be labeled as not ground truth in worker prompts.",
            source_documents=[
                Type2SourceReference(
                    source_id="src_read_policy",
                    title="Type 2 read policy notes",
                    excerpt="Workers may critique visible PLAUSIBLE or FORMAT_VALID records only when those records are explicitly labeled provisional.",
                )
            ],
            token_budget=1536,
            max_steps=3,
            split_label="bank",
        ),
        Type2Problem(
            problem_id="type2_dashboard_005",
            statement=(
                "Choose provisional instrumentation priorities for a Type 2 run dashboard before external "
                "adjudication labels exist."
            ),
            domain_context="The dashboard should separate provisional-resolution quality from verified correctness.",
            source_documents=[
                Type2SourceReference(
                    source_id="src_dashboard_requirements",
                    title="Dashboard requirements",
                    excerpt="Show evidence ledgers, dissent, uncertainties, suggested checks, token cost, and adjudication state without reporting accuracy.",
                )
            ],
            token_budget=1536,
            max_steps=3,
            split_label="bank",
        ),
        Type2Problem(
            problem_id="type2_risk_006",
            statement=(
                "Prepare a provisional risk assessment for using multi-agent consensus as an operational "
                "signal on open-ended questions with no verifier."
            ),
            domain_context="Consensus is useful for triage but can amplify shared model errors.",
            source_documents=[
                Type2SourceReference(
                    source_id="src_consensus_risk",
                    title="Consensus risk note",
                    excerpt="Consensus should be paired with dissent capture, uncertainty tracking, source coverage, and external review paths.",
                )
            ],
            token_budget=1536,
            max_steps=3,
            split_label="bank",
        ),
    ]


def render_type2_prompt(
    problem: Type2Problem,
    visible_records: list[dict[str, Any]] | None = None,
    *,
    node_id: str,
    phase: str,
    step: int,
    prompt_version: str = TYPE2_PROMPT_VERSION,
) -> str:
    template = load_prompt_template(prompt_version)
    source_documents = [source.model_dump(mode="json") for source in problem.source_documents]
    prompt = (
        f"Node ID: {node_id}\n"
        f"Step: {step}\n"
        f"Phase: {phase}\n"
        + template.format(
            prompt_version=prompt_version,
            problem_id=problem.problem_id,
            statement=problem.statement,
            domain_context=problem.domain_context or "none",
            source_documents=json.dumps(source_documents, sort_keys=True),
            visible_records=json.dumps(visible_records or [], sort_keys=True),
        )
    )
    validate_explicit_task_prompt(prompt)
    return prompt


def parse_type2_completion(
    raw_response: str,
    *,
    problem: Type2Problem | None = None,
) -> Type2ParseResult:
    """Parse a provisional answer, optionally resolving citations for one problem.

    Passing ``problem`` enables strict source-registry validation. The optional
    argument preserves the historical parser API for callers that only perform
    structural validation; experiment orchestration should always pass it.
    """

    payload, parse_errors = _load_json_payload(raw_response)
    if parse_errors:
        return Type2ParseResult(
            answer=None,
            validation_report=ValidationReport(is_syntactically_valid=False, errors=parse_errors),
            payload={"raw_response": raw_response},
        )
    errors = _structural_errors(payload)
    try:
        answer = Type2ProvisionalAnswer.model_validate(payload)
    except ValidationError as exc:
        answer = None
        errors.extend(_pydantic_errors(exc))
    if answer is not None:
        errors.extend(_unsupported_certification_errors(answer))
        if problem is not None:
            errors.extend(_source_reference_errors(answer, problem))
    if errors:
        return Type2ParseResult(
            answer=None,
            validation_report=ValidationReport(is_syntactically_valid=False, errors=sorted(set(errors))),
            payload=payload,
        )
    return Type2ParseResult(
        answer=answer,
        validation_report=ValidationReport(is_syntactically_valid=True, errors=[]),
        payload=payload,
    )


def format_type2_visible_record(record: BlackboardRecord) -> dict[str, Any]:
    if record.evidence_status == EvidenceStatus.REJECTED:
        label = "NEGATIVE_REJECTED_RECORD_NOT_GROUND_TRUTH"
    else:
        label = "PROVISIONAL_CLAIM_NOT_GROUND_TRUTH"
    # Preserve the complete typed artifact content. Metadata and the explicit
    # epistemic label are applied last so worker-authored fields cannot spoof
    # system provenance or evidence status.
    return {
        **record.content,
        "record_id": record.record_id,
        "creator_node_id": record.creator_node_id,
        "artifact_type": record.artifact_type,
        "evidence_status": record.evidence_status.value,
        "label": label,
        "confidence": record.confidence,
    }


def _load_json_payload(raw_response: str) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(raw_response, str):
        return {}, ["Type 2 completion must be text"]
    text = raw_response.strip()
    try:
        payload = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if not match:
            return {}, ["malformed JSON Type 2 answer"]
        try:
            payload = json.loads(match.group(1))
        except (ValueError, TypeError, RecursionError):
            return {}, ["malformed JSON Type 2 answer"]
    if not isinstance(payload, dict):
        return {}, ["Type 2 answer must be a JSON object"]
    return payload, []


def _structural_errors(payload: dict[str, Any]) -> list[str]:
    required = {
        "claim",
        "answer_type",
        "supporting_arguments",
        "assumptions",
        "counterarguments",
        "uncertainties",
        "suggested_checks",
        "source_ids",
        "confidence",
    }
    errors = [f"missing required field: {field}" for field in sorted(required - set(payload))]
    for field in sorted(required & set(payload)):
        value = payload[field]
        if field in {
            "supporting_arguments",
            "assumptions",
            "counterarguments",
            "uncertainties",
            "suggested_checks",
            "source_ids",
        } and not isinstance(value, list):
            errors.append(f"{field} must be a list")
    return errors


def _unsupported_certification_errors(answer: Type2ProvisionalAnswer) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", f"{answer.answer_type} {answer.claim}".lower())
    unsupported_assertion = False
    for index, token in enumerate(tokens):
        if token not in PROOF_CLAIM_TERMS:
            continue
        context = tokens[max(0, index - 3) : index] + tokens[index + 1 : index + 4]
        if not set(context).intersection(NON_ASSERTIVE_CERTIFICATION_CONTEXT):
            unsupported_assertion = True
            break
    if unsupported_assertion and not answer.source_ids:
        return [
            "certification, proof, empirical, or verification claims require source_ids; "
            "future suggested_checks are not supporting evidence"
        ]
    return []


def _source_reference_errors(
    answer: Type2ProvisionalAnswer,
    problem: Type2Problem,
) -> list[str]:
    allowed_source_ids = {source.source_id for source in problem.source_documents}
    unknown_source_ids = sorted(set(answer.source_ids) - allowed_source_ids)
    if not unknown_source_ids:
        return []
    return [
        f"unknown source_id for problem {problem.problem_id}: {source_id}"
        for source_id in unknown_source_ids
    ]


def _pydantic_errors(exc: ValidationError) -> list[str]:
    errors: list[str] = []
    for item in exc.errors():
        loc = ".".join(str(part) for part in item.get("loc", ()))
        message = item.get("msg", "invalid value")
        errors.append(f"{loc}: {message}" if loc else str(message))
    return errors
