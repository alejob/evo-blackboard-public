from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import Any, Literal

from evo_blackboard.genomes.contracts import BlackboardRecord, EvidenceStatus, Genome, TraceEvent


VALID_TRANSITIONS: dict[EvidenceStatus, set[EvidenceStatus]] = {
    EvidenceStatus.DRAFT: {EvidenceStatus.PLAUSIBLE, EvidenceStatus.FORMAT_VALID, EvidenceStatus.VALIDATED, EvidenceStatus.REJECTED, EvidenceStatus.INCOMPLETE},
    EvidenceStatus.PLAUSIBLE: {EvidenceStatus.FORMAT_VALID, EvidenceStatus.VALIDATED, EvidenceStatus.REJECTED, EvidenceStatus.INCOMPLETE},
    EvidenceStatus.FORMAT_VALID: {EvidenceStatus.VERIFIED_CERTIFIED, EvidenceStatus.REJECTED, EvidenceStatus.INCOMPLETE},
    # Legacy transition support is required to reconstruct pre-FORMAT_VALID traces.
    EvidenceStatus.VALIDATED: {EvidenceStatus.VERIFIED_CERTIFIED, EvidenceStatus.REJECTED, EvidenceStatus.INCOMPLETE},
    EvidenceStatus.VERIFIED_CERTIFIED: {EvidenceStatus.REJECTED, EvidenceStatus.INCOMPLETE},
    EvidenceStatus.REJECTED: set(),
    EvidenceStatus.INCOMPLETE: {EvidenceStatus.REJECTED, EvidenceStatus.FORMAT_VALID, EvidenceStatus.VALIDATED},
}


ReadPolicy = Literal[
    "verified_only",
    "verified_and_labeled_proposals",
    "agent_organized_coordination",
    "type2_provisional",
]


# Infrastructure writers are deterministic system components, not worker nodes. Their
# capabilities are intentionally narrow and explicit so an unknown creator never gains
# write access merely because it is absent from the genome permission map.
DEFAULT_INFRASTRUCTURE_WRITE_PERMISSIONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "system_source_loader": frozenset({"type2_source"}),
        "system_type2_aggregator": frozenset({"type2_resolution_package"}),
    }
)


_READABLE_STATUSES: dict[ReadPolicy, frozenset[EvidenceStatus]] = {
    "verified_only": frozenset({EvidenceStatus.VERIFIED_CERTIFIED}),
    "verified_and_labeled_proposals": frozenset(
        {
            EvidenceStatus.VERIFIED_CERTIFIED,
            EvidenceStatus.FORMAT_VALID,
            EvidenceStatus.VALIDATED,
            EvidenceStatus.REJECTED,
        }
    ),
    "agent_organized_coordination": frozenset(
        {
            EvidenceStatus.PLAUSIBLE,
            EvidenceStatus.FORMAT_VALID,
            EvidenceStatus.VALIDATED,
            EvidenceStatus.VERIFIED_CERTIFIED,
            EvidenceStatus.REJECTED,
        }
    ),
    "type2_provisional": frozenset(
        {
            EvidenceStatus.PLAUSIBLE,
            EvidenceStatus.FORMAT_VALID,
            EvidenceStatus.VALIDATED,
            EvidenceStatus.REJECTED,
        }
    ),
}


_READ_STATUS_LABELS: dict[ReadPolicy, dict[EvidenceStatus, str]] = {
    "verified_only": {
        EvidenceStatus.VERIFIED_CERTIFIED: "VERIFIED_GROUND_TRUTH",
    },
    "verified_and_labeled_proposals": {
        EvidenceStatus.VERIFIED_CERTIFIED: "VERIFIED_GROUND_TRUTH",
        EvidenceStatus.FORMAT_VALID: "UNVERIFIED_PROPOSAL_NOT_GROUND_TRUTH",
        EvidenceStatus.VALIDATED: "UNVERIFIED_PROPOSAL_NOT_GROUND_TRUTH",
        EvidenceStatus.REJECTED: "NEGATIVE_REJECTED_RECORD",
    },
    "agent_organized_coordination": {
        EvidenceStatus.PLAUSIBLE: "COORDINATION_INTENT_NOT_GROUND_TRUTH",
        EvidenceStatus.FORMAT_VALID: "UNVERIFIED_PROPOSAL_NOT_GROUND_TRUTH",
        EvidenceStatus.VALIDATED: "UNVERIFIED_PROPOSAL_NOT_GROUND_TRUTH",
        EvidenceStatus.VERIFIED_CERTIFIED: "VERIFIED_GROUND_TRUTH",
        EvidenceStatus.REJECTED: "NEGATIVE_REJECTED_RECORD_NOT_GROUND_TRUTH",
    },
    "type2_provisional": {
        EvidenceStatus.PLAUSIBLE: "PROVISIONAL_CLAIM_NOT_GROUND_TRUTH",
        EvidenceStatus.FORMAT_VALID: "PROVISIONAL_CLAIM_NOT_GROUND_TRUTH",
        EvidenceStatus.VALIDATED: "PROVISIONAL_CLAIM_NOT_GROUND_TRUTH",
        EvidenceStatus.REJECTED: "NEGATIVE_REJECTED_RECORD_NOT_GROUND_TRUTH",
    },
}


class BlackboardStore:
    def __init__(
        self,
        genome: Genome,
        *,
        transitive_visibility: bool = False,
        infrastructure_write_permissions: Mapping[str, Collection[str]] = (
            DEFAULT_INFRASTRUCTURE_WRITE_PERMISSIONS
        ),
    ) -> None:
        self.genome = genome.model_copy(deep=True)
        self.transitive_visibility = transitive_visibility
        self._records: dict[str, BlackboardRecord] = {}
        self.events: list[TraceEvent] = []
        self._dependents: dict[str, set[str]] = defaultdict(set)
        self._infrastructure_write_permissions = {
            creator_node_id: frozenset(artifact_types)
            for creator_node_id, artifact_types in infrastructure_write_permissions.items()
        }

    @property
    def records(self) -> Mapping[str, BlackboardRecord]:
        """Return a read-only snapshot whose values cannot mutate store state."""

        return MappingProxyType(
            {
                record_id: self._copy_record(record)
                for record_id, record in self._records.items()
            }
        )

    def get_record(self, record_id: str) -> BlackboardRecord:
        """Return an isolated copy of one record."""

        return self._copy_record(self._records[record_id])

    def add_record(self, record: BlackboardRecord) -> None:
        if record.record_id in self._records:
            raise ValueError(f"duplicate record_id: {record.record_id}")
        allowed = self._write_permissions(record.creator_node_id)
        if record.artifact_type not in allowed:
            raise PermissionError(f"{record.creator_node_id} cannot write {record.artifact_type}")
        self._validate_new_dependencies(record)
        stored = self._copy_record(record)
        self._records[stored.record_id] = stored
        for dep in stored.dependencies:
            self._dependents[dep].add(record.record_id)
        self._event(
            "record_added",
            {
                "record_id": stored.record_id,
                "status": stored.evidence_status.value,
                "record": stored.model_dump(mode="json"),
            },
        )

    def query(self, **filters: Any) -> list[BlackboardRecord]:
        items = list(self._records.values())
        for key, value in filters.items():
            if key == "dependency":
                items = [record for record in items if value in record.dependencies]
            elif key == "parent_id":
                items = [record for record in items if value in record.parent_ids]
            elif key == "evidence_status":
                status = value if isinstance(value, EvidenceStatus) else EvidenceStatus(value)
                items = [record for record in items if record.evidence_status == status]
            elif key == "creator_node":
                items = [record for record in items if record.creator_node_id == value]
            else:
                items = [record for record in items if getattr(record, key) == value]
        return [
            self._copy_record(record)
            for record in sorted(items, key=lambda record: (record.timestamp, record.record_id))
        ]

    def worker_readable_records(
        self,
        node_id: str,
        *,
        read_policy: ReadPolicy = "verified_only",
    ) -> list[BlackboardRecord]:
        if node_id not in self.genome.node_ids:
            raise PermissionError(f"unknown worker node: {node_id}")
        allowed = frozenset(self.genome.read_permissions.get(node_id, []))
        readable: list[BlackboardRecord] = []
        try:
            readable_statuses = _READABLE_STATUSES[read_policy]
            status_labels = _READ_STATUS_LABELS[read_policy]
        except KeyError:
            raise ValueError(f"unknown read policy: {read_policy}")
        excluded_invalid_certified: list[str] = []
        for record in self._records.values():
            if record.evidence_status not in readable_statuses:
                continue
            if record.artifact_type not in allowed:
                continue
            if record.evidence_status == EvidenceStatus.VERIFIED_CERTIFIED:
                try:
                    self.certified_provenance_ids(record.record_id)
                except ValueError:
                    excluded_invalid_certified.append(record.record_id)
                    continue
            if record.creator_node_id == node_id or self._visible(record.creator_node_id, node_id):
                readable.append(record)
        readable = sorted(readable, key=lambda record: (record.timestamp, record.record_id))
        self._event(
            "worker_read",
            {
                "node_id": node_id,
                "read_policy": read_policy,
                "record_ids": [r.record_id for r in readable],
                "record_labels": {
                    r.record_id: status_labels[r.evidence_status]
                    for r in readable
                },
                "excluded_invalid_certified_record_ids": excluded_invalid_certified,
            },
        )
        return [self._copy_record(record) for record in readable]

    def transition(self, record_id: str, new_status: EvidenceStatus) -> None:
        record = self._records[record_id]
        old_status = record.evidence_status
        if new_status == old_status:
            return
        if new_status not in VALID_TRANSITIONS[old_status]:
            raise ValueError(f"invalid evidence transition {old_status.value}->{new_status.value}")
        if new_status in {
            EvidenceStatus.PLAUSIBLE,
            EvidenceStatus.FORMAT_VALID,
            EvidenceStatus.VALIDATED,
            EvidenceStatus.VERIFIED_CERTIFIED,
        }:
            self._assert_dependency_closure(
                record.dependencies,
                require_certified=new_status == EvidenceStatus.VERIFIED_CERTIFIED,
            )
        self._records[record_id] = record.model_copy(
            update={"evidence_status": new_status},
            deep=True,
        )
        self._event(
            "evidence_transition",
            {"record_id": record_id, "from": old_status.value, "to": new_status.value},
        )
        if new_status == EvidenceStatus.REJECTED:
            self._propagate_rejection(record_id)

    def final_candidate_records(
        self,
        artifact_type: str | None = None,
        *,
        problem_id: str | None = None,
    ) -> list[BlackboardRecord]:
        records: list[BlackboardRecord] = []
        for record in self._records.values():
            if record.evidence_status != EvidenceStatus.VERIFIED_CERTIFIED:
                continue
            if artifact_type is not None and record.artifact_type != artifact_type:
                continue
            if problem_id is not None and record.problem_id != problem_id:
                continue
            try:
                self.certified_provenance_ids(record.record_id)
            except ValueError:
                continue
            records.append(record)
        return [
            self._copy_record(record)
            for record in sorted(records, key=lambda record: (record.timestamp, record.record_id))
        ]

    def certified_provenance_ids(self, record_id: str) -> list[str]:
        """Return root-first recursive provenance, requiring a fully certified closure."""

        if record_id not in self._records:
            raise ValueError(f"missing record: {record_id}")
        ordered: list[str] = []
        visited: set[str] = set()
        active: set[str] = set()

        def visit(current_id: str) -> None:
            if current_id in active:
                raise ValueError(f"cyclic dependency involving {current_id}")
            if current_id in visited:
                return
            record = self._records.get(current_id)
            if record is None:
                raise ValueError(f"dangling dependency: {current_id}")
            if record.evidence_status != EvidenceStatus.VERIFIED_CERTIFIED:
                raise ValueError(
                    f"record {current_id} is {record.evidence_status.value}, not VERIFIED_CERTIFIED"
                )
            active.add(current_id)
            visited.add(current_id)
            ordered.append(current_id)
            for dependency_id in sorted(record.dependencies):
                visit(dependency_id)
            active.remove(current_id)

        visit(record_id)
        return ordered

    def _propagate_rejection(self, root_id: str) -> None:
        queue: deque[str] = deque(sorted(self._dependents[root_id]))
        seen: set[str] = set()
        while queue:
            record_id = queue.popleft()
            if record_id in seen:
                continue
            seen.add(record_id)
            record = self._records[record_id]
            if record.evidence_status != EvidenceStatus.REJECTED:
                self._records[record_id] = record.model_copy(
                    update={"evidence_status": EvidenceStatus.INCOMPLETE},
                    deep=True,
                )
                self._event("invalidation", {"root_record_id": root_id, "record_id": record_id, "to": "INCOMPLETE"})
            queue.extend(sorted(self._dependents[record_id]))

    def _visible(self, source: str, target: str) -> bool:
        if not self.transitive_visibility:
            return target in self.genome.visibility_graph.adjacency.get(source, {})
        queue: deque[str] = deque(sorted(self.genome.visibility_graph.adjacency.get(source, {})))
        seen: set[str] = set()
        while queue:
            node_id = queue.popleft()
            if node_id == target:
                return True
            if node_id in seen:
                continue
            seen.add(node_id)
            queue.extend(sorted(self.genome.visibility_graph.adjacency.get(node_id, {})))
        return False

    def _write_permissions(self, creator_node_id: str) -> frozenset[str]:
        if creator_node_id in self.genome.node_ids:
            return frozenset(self.genome.write_permissions.get(creator_node_id, []))
        if creator_node_id in self._infrastructure_write_permissions:
            return self._infrastructure_write_permissions[creator_node_id]
        raise PermissionError(f"unknown record creator: {creator_node_id}")

    def _validate_new_dependencies(self, record: BlackboardRecord) -> None:
        if len(set(record.dependencies)) != len(record.dependencies):
            raise ValueError("record dependencies must be unique")
        if record.record_id in record.dependencies:
            raise ValueError("record cannot depend on itself")
        dangling = sorted(
            dependency_id
            for dependency_id in record.dependencies
            if dependency_id not in self._records
        )
        if dangling:
            raise ValueError(f"record has dangling dependencies: {dangling}")
        self._assert_dependency_closure(
            record.dependencies,
            require_certified=record.evidence_status == EvidenceStatus.VERIFIED_CERTIFIED,
        )

    def _assert_dependency_closure(
        self,
        dependency_ids: Collection[str],
        *,
        require_certified: bool,
    ) -> None:
        visited: set[str] = set()
        active: set[str] = set()

        def visit(record_id: str) -> None:
            if record_id in active:
                raise ValueError(f"cyclic dependency involving {record_id}")
            if record_id in visited:
                return
            record = self._records.get(record_id)
            if record is None:
                raise ValueError(f"dangling dependency: {record_id}")
            if record.evidence_status == EvidenceStatus.REJECTED:
                raise ValueError(f"record depends on rejected record: {record_id}")
            if record.evidence_status == EvidenceStatus.INCOMPLETE:
                raise ValueError(f"record depends on incomplete record: {record_id}")
            if require_certified and record.evidence_status != EvidenceStatus.VERIFIED_CERTIFIED:
                raise ValueError(
                    f"record depends on uncertified record {record_id}: "
                    f"{record.evidence_status.value}"
                )
            active.add(record_id)
            for nested_id in sorted(record.dependencies):
                visit(nested_id)
            active.remove(record_id)
            visited.add(record_id)

        for dependency_id in sorted(dependency_ids):
            visit(dependency_id)

    @staticmethod
    def _copy_record(record: BlackboardRecord) -> BlackboardRecord:
        return record.model_copy(deep=True)

    def _event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append(
            TraceEvent(
                event_id=f"bb_{len(self.events):06d}",
                step=len(self.events),
                event_type=event_type,
                payload=payload,
            )
        )
