from __future__ import annotations

from evo_blackboard.genomes.contracts import (
    ExternalAdjudicationRecord,
    RunTrace,
    TraceEvent,
    Type2AdjudicationOutcome,
    Type2ResolutionPackage,
    Type2ResolutionStatus,
)


OUTCOME_TO_STATUS: dict[Type2AdjudicationOutcome, Type2ResolutionStatus] = {
    Type2AdjudicationOutcome.HUMAN_ADJUDICATED: Type2ResolutionStatus.HUMAN_ADJUDICATED,
    Type2AdjudicationOutcome.EMPIRICALLY_TESTED: Type2ResolutionStatus.EMPIRICALLY_TESTED,
    Type2AdjudicationOutcome.FORMALLY_CHECKED: Type2ResolutionStatus.FORMALLY_CHECKED,
    Type2AdjudicationOutcome.EXTERNALLY_VERIFIED: Type2ResolutionStatus.EXTERNALLY_VERIFIED,
    Type2AdjudicationOutcome.REJECTED: Type2ResolutionStatus.REJECTED,
    Type2AdjudicationOutcome.INCONCLUSIVE: Type2ResolutionStatus.INCONCLUSIVE,
    Type2AdjudicationOutcome.REQUEST_REFINEMENT: Type2ResolutionStatus.INCONCLUSIVE,
}


def apply_external_adjudication(
    package: Type2ResolutionPackage,
    adjudication: ExternalAdjudicationRecord,
    *,
    event_index: int = 0,
) -> tuple[Type2ResolutionPackage, TraceEvent]:
    # Revalidate at the trust boundary so instances created through
    # ``model_construct`` cannot bypass compatibility/evidence checks.
    adjudication = ExternalAdjudicationRecord.model_validate(
        adjudication.model_dump(mode="json")
    )
    if adjudication.target_resolution_id != package.resolution_id:
        raise ValueError("adjudication target_resolution_id does not match resolution package")
    if adjudication.adjudication_id in package.adjudication_records:
        raise ValueError("adjudication_id is already linked to this resolution package")
    status = OUTCOME_TO_STATUS[adjudication.outcome]
    updated = package.model_copy(
        update={
            "status": status,
            "adjudication_records": sorted(set(package.adjudication_records + [adjudication.adjudication_id])),
        }
    )
    event = TraceEvent(
        event_id=f"type2_adjudication_{event_index:06d}",
        step=event_index,
        event_type="type2_external_adjudication",
        payload={
            "resolution_id": package.resolution_id,
            "adjudication": adjudication.model_dump(mode="json"),
            "from_status": package.status.value,
            "to_status": status.value,
            "creates_candidate_solution": False,
            "assigns_verified_certified": False,
        },
    )
    return updated, event


def append_external_adjudication_to_trace(
    trace: RunTrace,
    adjudication: ExternalAdjudicationRecord,
) -> RunTrace:
    """Return a trace with one append-only Type 2 adjudication event.

    The original records and events are left unchanged. This operation updates
    only the separate resolution view and adjudication stream; it cannot create
    a benchmark ``CandidateSolution`` or assign ``VERIFIED_CERTIFIED`` status.
    """

    if trace.type2_resolution is None:
        raise ValueError("trace does not contain a Type 2 resolution package")
    if any(
        existing.adjudication_id == adjudication.adjudication_id
        for existing in trace.adjudication_records
    ):
        raise ValueError("adjudication_id is already present in the trace")

    existing_event_ids = {event.event_id for event in trace.events}
    event_index = max((event.step for event in trace.events), default=-1) + 1
    while f"type2_adjudication_{event_index:06d}" in existing_event_ids:
        event_index += 1
    updated_package, event = apply_external_adjudication(
        trace.type2_resolution,
        adjudication,
        event_index=event_index,
    )
    return trace.model_copy(
        update={
            "type2_resolution": updated_package,
            "adjudication_records": [*trace.adjudication_records, adjudication],
            "events": [*trace.events, event],
        }
    )
