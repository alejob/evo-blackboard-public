from __future__ import annotations

import re
from typing import Any

from evo_blackboard.blackboard.store import BlackboardStore
from evo_blackboard.genomes.contracts import (
    BlackboardRecord,
    CandidateSolution,
    EvidenceStatus,
    TraceEvent,
    Type2CounterargumentRecord,
    Type2EvidenceLedgerEntry,
    Type2ProvisionalAnswer,
    Type2RankedClaim,
    Type2ResolutionPackage,
    Type2SuggestedCheckRecord,
    Type2UncertaintyRecord,
)


def aggregate_first_verified(
    store: BlackboardStore,
    *,
    problem_id: str,
    artifact_type: str,
    run_id: str,
) -> tuple[CandidateSolution | None, TraceEvent]:
    candidates = store.query(
        artifact_type=artifact_type,
        problem_id=problem_id,
        evidence_status=EvidenceStatus.VERIFIED_CERTIFIED,
    )
    if not candidates:
        return None, TraceEvent(
            event_id=f"agg_{len(store.events):06d}",
            step=len(store.events),
            event_type="aggregation",
            payload={"candidate_ids_considered": [], "selected_candidate": None, "rejection_reasons": ["no verified records"]},
        )
    rejected_candidates: dict[str, str] = {}
    for record in candidates:
        try:
            provenance = store.certified_provenance_ids(record.record_id)
        except ValueError as exc:
            rejected_candidates[record.record_id] = str(exc)
            continue
        solution = CandidateSolution(
            solution_id=f"{run_id}_{problem_id}_{record.record_id}",
            problem_id=problem_id,
            final_output=record.content,
            provenance_records=provenance,
        )
        event = TraceEvent(
            event_id=f"agg_{len(store.events):06d}",
            step=len(store.events),
            event_type="aggregation",
            payload={
                "candidate_ids_considered": [item.record_id for item in candidates],
                "tie_break_keys": [(item.timestamp, item.record_id) for item in candidates],
                "selected_candidate": solution.solution_id,
                "selected_provenance_records": provenance,
                "rejected_candidates": rejected_candidates,
                "rejection_reasons": [],
            },
        )
        return solution, event
    return None, TraceEvent(
        event_id=f"agg_{len(store.events):06d}",
        step=len(store.events),
        event_type="aggregation",
        payload={
            "candidate_ids_considered": [record.record_id for record in candidates],
            "tie_break_keys": [(record.timestamp, record.record_id) for record in candidates],
            "selected_candidate": None,
            "rejected_candidates": rejected_candidates,
            "rejection_reasons": ["no candidate has a fully VERIFIED_CERTIFIED dependency closure"],
        },
    )


def aggregate_type2_resolution(
    store: BlackboardStore,
    *,
    problem_id: str,
    run_id: str,
    artifact_type: str = "type2_provisional_answer",
) -> tuple[Type2ResolutionPackage, TraceEvent]:
    answers = _type2_answers(store, artifact_type, problem_id)
    voting_answers = _latest_answer_per_creator(answers)
    clusters = _cluster_answers(voting_answers)
    ranked_claims = [
        _ranked_claim(rank=index + 1, cluster=cluster, total=len(voting_answers))
        for index, cluster in enumerate(clusters)
    ]
    primary = ranked_claims[0] if ranked_claims else None
    alternatives = ranked_claims[1:]
    package = Type2ResolutionPackage(
        resolution_id=f"{run_id}_{problem_id}_type2_resolution",
        problem_id=problem_id,
        primary_claim=primary,
        answer_type=primary.answer_type if primary else None,
        supporting_arguments=primary.supporting_arguments if primary else [],
        assumptions=primary.assumptions if primary else [],
        alternatives=alternatives,
        dissenting_claims=alternatives,
        evidence_ledger=_evidence_ledger(answers),
        counterarguments=_records_by_text(answers, "counterarguments", Type2CounterargumentRecord),
        unresolved_uncertainties=_records_by_text(answers, "uncertainties", Type2UncertaintyRecord),
        suggested_checks=_records_by_text(answers, "suggested_checks", Type2SuggestedCheckRecord),
        metrics=_package_metrics(ranked_claims, voting_answers),
        aggregation_rationale={
            "method": "polarity-aware deterministic lexical overlap clustering",
            "claim_normalization": "lowercase alphanumeric token set",
            "cluster_overlap_threshold": 0.6,
            "contradiction_guard": "claims with otherwise similar content but opposite explicit polarity remain separate",
            "tie_breaks": ["agreement_count desc", "mean_confidence desc", "source_count desc", "claim asc"],
            "verified_certification_assigned": False,
        },
        upgrade_path=[
            "Attach human review, empirical test, formal checker, external verifier, or answer-key adjudication.",
            "Preserve the original provisional trace and append adjudication as a linked event.",
            "Use unresolved_uncertainties and suggested_checks to decide whether to refine, reject, split, or upgrade.",
        ],
        provenance_records=sorted(record.record_id for record, _answer in answers),
        coordination_metadata={
            "vote_unit": "latest_record_per_creator_node",
            "eligible_record_count": len(answers),
            "independent_vote_count": len(voting_answers),
        },
    )
    event = TraceEvent(
        event_id=f"type2_agg_{len(store.events):06d}",
        step=len(store.events),
        event_type="type2_aggregation",
        payload={
            "resolution_id": package.resolution_id,
            "candidate_ids_considered": package.provenance_records,
            "voting_record_ids": sorted(record.record_id for record, _answer in voting_answers),
            "superseded_record_ids": sorted(
                {record.record_id for record, _answer in answers}
                - {record.record_id for record, _answer in voting_answers}
            ),
            "vote_unit": "latest_record_per_creator_node",
            "primary_claim": package.primary_claim.model_dump(mode="json") if package.primary_claim else None,
            "alternative_count": len(package.alternatives),
            "assigned_verified_certified": False,
        },
    )
    return package, event


def _type2_answers(
    store: BlackboardStore,
    artifact_type: str,
    problem_id: str,
) -> list[tuple[BlackboardRecord, Type2ProvisionalAnswer]]:
    records = store.query(artifact_type=artifact_type, problem_id=problem_id)
    answers: list[tuple[BlackboardRecord, Type2ProvisionalAnswer]] = []
    for record in records:
        if record.evidence_status not in {
            EvidenceStatus.PLAUSIBLE,
            EvidenceStatus.FORMAT_VALID,
            EvidenceStatus.VALIDATED,
        }:
            continue
        answers.append((record, Type2ProvisionalAnswer.model_validate(record.content)))
    return answers


def _latest_answer_per_creator(
    answers: list[tuple[BlackboardRecord, Type2ProvisionalAnswer]],
) -> list[tuple[BlackboardRecord, Type2ProvisionalAnswer]]:
    latest: dict[str, tuple[BlackboardRecord, Type2ProvisionalAnswer]] = {}
    for item in answers:
        record = item[0]
        current = latest.get(record.creator_node_id)
        if current is None or (record.timestamp, record.record_id) > (
            current[0].timestamp,
            current[0].record_id,
        ):
            latest[record.creator_node_id] = item
    return sorted(
        latest.values(),
        key=lambda item: (item[0].timestamp, item[0].record_id),
    )


def _cluster_answers(
    answers: list[tuple[Any, Type2ProvisionalAnswer]]
) -> list[list[tuple[Any, Type2ProvisionalAnswer]]]:
    remaining = sorted(answers, key=lambda item: (_claim_key(item[1].claim), item[0].record_id))
    clusters: list[list[tuple[Any, Type2ProvisionalAnswer]]] = []
    while remaining:
        seed = remaining.pop(0)
        seed_tokens = _claim_tokens(seed[1].claim)
        cluster = [seed]
        kept: list[tuple[Any, Type2ProvisionalAnswer]] = []
        for candidate in remaining:
            candidate_tokens = _claim_tokens(candidate[1].claim)
            if (
                _jaccard(seed_tokens, candidate_tokens) >= 0.6
                and not _claims_contradict(seed[1].claim, candidate[1].claim)
            ):
                cluster.append(candidate)
            else:
                kept.append(candidate)
        remaining = kept
        clusters.append(sorted(cluster, key=lambda item: item[0].record_id))
    return sorted(clusters, key=_cluster_sort_key)


def _ranked_claim(
    *,
    rank: int,
    cluster: list[tuple[Any, Type2ProvisionalAnswer]],
    total: int,
) -> Type2RankedClaim:
    source_ids = sorted({source_id for _record, answer in cluster for source_id in answer.source_ids})
    confidences = [answer.confidence for _record, answer in cluster]
    representative_answer = sorted(
        cluster,
        key=lambda item: (_claim_key(item[1].claim), item[0].record_id),
    )[0][1]
    return Type2RankedClaim(
        rank=rank,
        claim=representative_answer.claim,
        answer_type=representative_answer.answer_type,
        supporting_arguments=_unique_text_values(
            argument
            for _record, answer in cluster
            for argument in answer.supporting_arguments
        ),
        assumptions=_unique_text_values(
            assumption
            for _record, answer in cluster
            for assumption in answer.assumptions
        ),
        record_ids=sorted(record.record_id for record, _answer in cluster),
        source_ids=source_ids,
        agreement_count=len(cluster),
        dissent_count=max(0, total - len(cluster)),
        confidence_summary={
            "min": min(confidences) if confidences else 0.0,
            "max": max(confidences) if confidences else 0.0,
            "mean": sum(confidences) / len(confidences) if confidences else 0.0,
        },
    )


def _unique_text_values(values: Any) -> list[str]:
    by_normalized_text: dict[str, set[str]] = {}
    for value in values:
        by_normalized_text.setdefault(_normalize_text(value), set()).add(value)
    return [sorted(by_normalized_text[key])[0] for key in sorted(by_normalized_text)]


def _evidence_ledger(answers: list[tuple[Any, Type2ProvisionalAnswer]]) -> list[Type2EvidenceLedgerEntry]:
    return [
        Type2EvidenceLedgerEntry(
            record_id=record.record_id,
            creator_node_id=record.creator_node_id,
            evidence_status=record.evidence_status,
            claim=answer.claim,
            source_ids=sorted(answer.source_ids),
        )
        for record, answer in sorted(answers, key=lambda item: item[0].record_id)
    ]


def _records_by_text(
    answers: list[tuple[Any, Type2ProvisionalAnswer]],
    field_name: str,
    model_type: type[Type2CounterargumentRecord] | type[Type2UncertaintyRecord] | type[Type2SuggestedCheckRecord],
) -> list[Any]:
    grouped: dict[str, dict[str, set[str]]] = {}
    for record, answer in answers:
        for text in getattr(answer, field_name):
            key = _normalize_text(text)
            grouped.setdefault(key, {"texts": set(), "records": set(), "sources": set()})
            grouped[key]["texts"].add(text)
            grouped[key]["records"].add(record.record_id)
            grouped[key]["sources"].update(answer.source_ids)
    output = []
    for key in sorted(grouped):
        item = grouped[key]
        output.append(
            model_type(
                text=sorted(item["texts"])[0],
                record_ids=sorted(item["records"]),
                source_ids=sorted(item["sources"]),
            )
        )
    return output


def _package_metrics(
    ranked_claims: list[Type2RankedClaim],
    answers: list[tuple[Any, Type2ProvisionalAnswer]],
) -> dict[str, Any]:
    total = len(answers)
    primary = ranked_claims[0].agreement_count if ranked_claims else 0
    evidence_with_sources = sum(1 for _record, answer in answers if answer.source_ids)
    with_counterarguments = sum(1 for _record, answer in answers if answer.counterarguments)
    with_checks = sum(1 for _record, answer in answers if answer.suggested_checks)
    confidences = [answer.confidence for _record, answer in answers]
    return {
        "claim_cluster_count": len(ranked_claims),
        "dissent_count": max(0, total - primary),
        "provisional_consensus_stability": primary / total if total else 0.0,
        "source_coverage": evidence_with_sources / total if total else 0.0,
        "counterargument_coverage": with_counterarguments / total if total else 0.0,
        "suggested_check_coverage": with_checks / total if total else 0.0,
        "confidence_summary": {
            "min": min(confidences) if confidences else 0.0,
            "max": max(confidences) if confidences else 0.0,
            "mean": sum(confidences) / total if total else 0.0,
        },
    }


def _cluster_sort_key(cluster: list[tuple[Any, Type2ProvisionalAnswer]]) -> tuple[int, float, int, str]:
    confidences = [answer.confidence for _record, answer in cluster]
    sources = {source_id for _record, answer in cluster for source_id in answer.source_ids}
    claim = sorted((answer.claim for _record, answer in cluster), key=_claim_key)[0]
    return (-len(cluster), -(sum(confidences) / len(confidences)), -len(sources), _claim_key(claim))


def _claim_tokens(text: str) -> set[str]:
    normalized = text.lower()
    for contraction in ("can't", "cannot", "isn't", "doesn't", "won't", "shouldn't"):
        normalized = normalized.replace(contraction, " not ")
    return set(re.findall(r"[a-z0-9]+", normalized))


_NEGATION_TOKENS = {
    "cannot",
    "false",
    "fails",
    "incorrect",
    "never",
    "no",
    "not",
    "unsafe",
    "without",
}


def _claims_contradict(left: str, right: str) -> bool:
    """Keep near-identical claims with opposite explicit polarity out of one cluster.

    This is deliberately a conservative lexical guard rather than a semantic
    classifier: the communication pipe must remain deterministic and must not ask
    an LLM to judge claims. Claims without a substantial shared non-negation core
    are left to the normal overlap threshold.
    """

    left_tokens = _claim_tokens(left)
    right_tokens = _claim_tokens(right)
    left_negative = bool(left_tokens & _NEGATION_TOKENS)
    right_negative = bool(right_tokens & _NEGATION_TOKENS)
    if left_negative == right_negative:
        return False
    left_core = left_tokens - _NEGATION_TOKENS
    right_core = right_tokens - _NEGATION_TOKENS
    return _jaccard(left_core, right_core) >= 0.6


def _claim_key(text: str) -> str:
    return " ".join(sorted(_claim_tokens(text))) or _normalize_text(text)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0
