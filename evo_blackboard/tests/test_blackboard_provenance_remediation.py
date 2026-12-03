from __future__ import annotations

from types import MappingProxyType

import pytest

from evo_blackboard.blackboard.store import BlackboardStore
from evo_blackboard.genomes.contracts import BlackboardRecord, EvidenceStatus
from evo_blackboard.genomes.topology import TYPE2_ARTIFACTS, static_topology, with_artifact_permissions
from evo_blackboard.orchestration.aggregation import aggregate_first_verified, aggregate_type2_resolution


def _record(
    record_id: str,
    *,
    creator: str = "worker_001",
    artifact_type: str = "gpqa_answer",
    status: EvidenceStatus = EvidenceStatus.DRAFT,
    dependencies: list[str] | None = None,
    problem_id: str = "problem_a",
    timestamp: float = 0.0,
    content: dict | None = None,
) -> BlackboardRecord:
    return BlackboardRecord(
        record_id=record_id,
        creator_node_id=creator,
        artifact_type=artifact_type,
        content=content or {"answer": "A"},
        evidence_status=status,
        dependencies=dependencies or [],
        confidence=0.5,
        timestamp=timestamp,
        problem_family="gpqa",
        problem_id=problem_id,
    )


def _type2_content(
    *,
    supporting_argument: str,
    claim: str = "Use deterministic fixtures before external review.",
) -> dict:
    return {
        "claim": claim,
        "answer_type": "provisional_strategy",
        "supporting_arguments": [supporting_argument],
        "assumptions": ["No deterministic verifier is available."],
        "counterarguments": ["Small fixtures may not transfer."],
        "uncertainties": ["External validity remains unknown."],
        "suggested_checks": ["Append an external review."],
        "source_ids": ["source_a"],
        "confidence": 0.7,
    }


def test_permissions_default_deny_and_infrastructure_is_explicit() -> None:
    base = static_topology("chain", node_count=2, seed=1)
    restricted = base.model_copy(
        update={
            "write_permissions": {"worker_001": [], "worker_002": []},
            "read_permissions": {"worker_001": [], "worker_002": []},
        },
        deep=True,
    )
    store = BlackboardStore(restricted)

    with pytest.raises(PermissionError, match="cannot write"):
        store.add_record(_record("denied"))
    with pytest.raises(PermissionError, match="unknown record creator"):
        store.add_record(_record("unknown", creator="unregistered_worker"))
    with pytest.raises(PermissionError, match="unknown worker node"):
        store.worker_readable_records("unregistered_worker")

    source = _record(
        "source",
        creator="system_source_loader",
        artifact_type="type2_source",
        status=EvidenceStatus.VALIDATED,
        content={"source_id": "source_a"},
    )
    store.add_record(source)
    with pytest.raises(PermissionError, match="cannot write"):
        store.add_record(
            _record(
                "bad_system_write",
                creator="system_source_loader",
                artifact_type="gpqa_answer",
            )
        )
    with pytest.raises(PermissionError, match="unknown record creator"):
        BlackboardStore(restricted, infrastructure_write_permissions={}).add_record(source)


def test_record_snapshots_cannot_mutate_store_and_duplicate_ids_are_rejected() -> None:
    store = BlackboardStore(static_topology("fully_connected", node_count=1, seed=2))
    original = _record("r", content={"nested": {"value": 1}})
    store.add_record(original)

    original.content["nested"]["value"] = 2
    exposed = store.records
    assert isinstance(exposed, MappingProxyType)
    with pytest.raises(TypeError):
        exposed["another"] = _record("another")  # type: ignore[index]
    exposed["r"].content["nested"]["value"] = 3
    queried = store.query(record_id="r")[0]
    queried.content["nested"]["value"] = 4
    assert store.get_record("r").content == {"nested": {"value": 1}}

    with pytest.raises(ValueError, match="duplicate record_id"):
        store.add_record(_record("r"))


def test_dependency_integrity_certified_closure_and_invalidation() -> None:
    store = BlackboardStore(static_topology("fully_connected", node_count=2, seed=3))

    with pytest.raises(ValueError, match="dangling dependencies"):
        store.add_record(_record("dangling", dependencies=["missing"]))
    with pytest.raises(ValueError, match="depend on itself"):
        store.add_record(_record("self", dependencies=["self"]))

    leaf = _record("leaf", status=EvidenceStatus.VERIFIED_CERTIFIED, timestamp=1.0)
    store.add_record(leaf)
    middle = _record("middle", dependencies=["leaf"], timestamp=2.0)
    store.add_record(middle)
    store.transition("middle", EvidenceStatus.VALIDATED)
    store.transition("middle", EvidenceStatus.VERIFIED_CERTIFIED)
    candidate = _record(
        "candidate",
        status=EvidenceStatus.VERIFIED_CERTIFIED,
        dependencies=["middle"],
        timestamp=3.0,
    )
    store.add_record(candidate)
    assert store.certified_provenance_ids("candidate") == ["candidate", "middle", "leaf"]

    proposal = _record("proposal", status=EvidenceStatus.VALIDATED, timestamp=4.0)
    store.add_record(proposal)
    with pytest.raises(ValueError, match="uncertified record proposal"):
        store.add_record(
            _record(
                "unsupported_certification",
                status=EvidenceStatus.VERIFIED_CERTIFIED,
                dependencies=["proposal"],
                timestamp=5.0,
            )
        )

    store.transition("leaf", EvidenceStatus.REJECTED)
    assert store.get_record("middle").evidence_status == EvidenceStatus.INCOMPLETE
    assert store.get_record("candidate").evidence_status == EvidenceStatus.INCOMPLETE
    with pytest.raises(ValueError, match="rejected record: leaf"):
        store.transition("middle", EvidenceStatus.VALIDATED)


def test_dependency_cycle_is_detected_in_a_corrupt_imported_closure() -> None:
    store = BlackboardStore(static_topology("fully_connected", node_count=1, seed=4))
    store.add_record(_record("a", status=EvidenceStatus.VERIFIED_CERTIFIED))
    store.add_record(_record("b", status=EvidenceStatus.VERIFIED_CERTIFIED))

    # Simulate a corrupt imported snapshot. Public APIs cannot create this cycle because
    # they require every dependency to exist and reject self-dependencies.
    store._records["a"] = store._records["a"].model_copy(update={"dependencies": ["b"]})
    store._records["b"] = store._records["b"].model_copy(update={"dependencies": ["a"]})
    with pytest.raises(ValueError, match="cyclic dependency"):
        store.certified_provenance_ids("a")


def test_read_policies_apply_permissions_visibility_statuses_and_labels() -> None:
    genome = static_topology("chain", node_count=3, seed=5)
    records = [
        _record("verified", status=EvidenceStatus.VERIFIED_CERTIFIED, timestamp=1.0),
        _record("proposal", status=EvidenceStatus.VALIDATED, timestamp=2.0),
        _record("rejected", status=EvidenceStatus.REJECTED, timestamp=3.0),
    ]
    direct = BlackboardStore(genome)
    for record in records:
        direct.add_record(record)

    assert [r.record_id for r in direct.worker_readable_records("worker_002")] == ["verified"]
    labeled = direct.worker_readable_records(
        "worker_002",
        read_policy="verified_and_labeled_proposals",
    )
    assert [record.record_id for record in labeled] == ["verified", "proposal", "rejected"]
    assert direct.events[-1].payload["record_labels"] == {
        "verified": "VERIFIED_GROUND_TRUTH",
        "proposal": "UNVERIFIED_PROPOSAL_NOT_GROUND_TRUTH",
        "rejected": "NEGATIVE_REJECTED_RECORD",
    }
    assert direct.worker_readable_records("worker_003") == []

    transitive = BlackboardStore(genome, transitive_visibility=True)
    for record in records:
        transitive.add_record(record)
    assert [r.record_id for r in transitive.worker_readable_records("worker_003")] == ["verified"]

    no_read_permissions = genome.model_copy(
        update={
            "read_permissions": {
                **genome.read_permissions,
                "worker_002": [],
            }
        },
        deep=True,
    )
    denied_reader = BlackboardStore(no_read_permissions)
    denied_reader.add_record(records[0])
    assert denied_reader.worker_readable_records("worker_002") == []


def test_verified_aggregation_is_problem_scoped_skips_bad_candidate_and_keeps_closure() -> None:
    genome = static_topology("fully_connected", node_count=2, seed=6)
    genome = genome.model_copy(
        update={
            "read_permissions": {
                node_id: permissions + ["supporting_evidence"]
                for node_id, permissions in genome.read_permissions.items()
            },
            "write_permissions": {
                node_id: permissions + ["supporting_evidence"]
                for node_id, permissions in genome.write_permissions.items()
            },
        },
        deep=True,
    )
    store = BlackboardStore(genome)
    store.add_record(
        _record(
            "wrong_problem",
            status=EvidenceStatus.VERIFIED_CERTIFIED,
            problem_id="problem_b",
            timestamp=0.0,
        )
    )
    store.add_record(
        _record(
            "leaf",
            artifact_type="supporting_evidence",
            status=EvidenceStatus.VERIFIED_CERTIFIED,
            timestamp=1.0,
        )
    )
    store.add_record(
        _record(
            "middle",
            artifact_type="supporting_evidence",
            status=EvidenceStatus.VERIFIED_CERTIFIED,
            dependencies=["leaf"],
            timestamp=2.0,
        )
    )
    store.add_record(_record("bad", status=EvidenceStatus.VERIFIED_CERTIFIED, timestamp=3.0))
    store.add_record(
        _record(
            "good",
            status=EvidenceStatus.VERIFIED_CERTIFIED,
            dependencies=["middle"],
            timestamp=4.0,
        )
    )
    # Defense in depth: aggregation must skip, rather than abort on, a malformed imported
    # candidate even though the public store API cannot create one.
    store._records["bad"] = store._records["bad"].model_copy(update={"dependencies": ["missing"]})

    solution, event = aggregate_first_verified(
        store,
        problem_id="problem_a",
        artifact_type="gpqa_answer",
        run_id="run",
    )
    assert solution is not None
    assert solution.provenance_records == ["good", "middle", "leaf"]
    assert event.payload["selected_candidate"].endswith("_good")
    assert event.payload["candidate_ids_considered"] == ["bad", "good"]
    assert "wrong_problem" not in event.payload["candidate_ids_considered"]
    assert "bad" in event.payload["rejected_candidates"]


def test_type2_aggregation_counts_latest_answer_once_per_creator() -> None:
    genome = with_artifact_permissions(
        static_topology("fully_connected", node_count=2, seed=7),
        TYPE2_ARTIFACTS,
        policy_name="type2",
    )
    store = BlackboardStore(genome)
    records = [
        _record(
            "worker_1_old",
            creator="worker_001",
            artifact_type="type2_provisional_answer",
            status=EvidenceStatus.VALIDATED,
            timestamp=1.0,
            content=_type2_content(supporting_argument="Old supporting argument."),
        ),
        _record(
            "worker_2_vote",
            creator="worker_002",
            artifact_type="type2_provisional_answer",
            status=EvidenceStatus.VALIDATED,
            timestamp=2.0,
            content=_type2_content(supporting_argument="Independent supporting argument."),
        ),
        _record(
            "worker_1_latest",
            creator="worker_001",
            artifact_type="type2_provisional_answer",
            status=EvidenceStatus.VALIDATED,
            timestamp=3.0,
            content=_type2_content(supporting_argument="Refined supporting argument."),
        ),
        _record(
            "other_problem",
            creator="worker_002",
            artifact_type="type2_provisional_answer",
            status=EvidenceStatus.VALIDATED,
            problem_id="problem_b",
            timestamp=4.0,
            content=_type2_content(supporting_argument="Must be excluded."),
        ),
    ]
    for record in records:
        store.add_record(record)

    package, event = aggregate_type2_resolution(
        store,
        problem_id="problem_a",
        run_id="type2_run",
    )
    assert package.primary_claim is not None
    assert package.primary_claim.agreement_count == 2
    assert package.primary_claim.record_ids == ["worker_1_latest", "worker_2_vote"]
    assert set(package.provenance_records) == {
        "worker_1_old",
        "worker_1_latest",
        "worker_2_vote",
    }
    assert len(package.evidence_ledger) == 3
    assert package.answer_type == "provisional_strategy"
    assert package.supporting_arguments == [
        "Independent supporting argument.",
        "Refined supporting argument.",
    ]
    assert package.assumptions == ["No deterministic verifier is available."]
    assert package.coordination_metadata["independent_vote_count"] == 2
    assert event.payload["superseded_record_ids"] == ["worker_1_old"]
    assert "other_problem" not in event.payload["candidate_ids_considered"]


def test_type2_aggregation_does_not_merge_opposite_polarity_claims() -> None:
    genome = with_artifact_permissions(
        static_topology("fully_connected", node_count=2, seed=8),
        TYPE2_ARTIFACTS,
        policy_name="type2",
    )
    store = BlackboardStore(genome)
    for record in (
        _record(
            "positive",
            creator="worker_001",
            artifact_type="type2_provisional_answer",
            status=EvidenceStatus.VALIDATED,
            timestamp=1.0,
            content=_type2_content(
                supporting_argument="The deterministic checks passed.",
                claim="The proposed method is safe for deployment.",
            ),
        ),
        _record(
            "negative",
            creator="worker_002",
            artifact_type="type2_provisional_answer",
            status=EvidenceStatus.VALIDATED,
            timestamp=2.0,
            content=_type2_content(
                supporting_argument="A failure mode remains unresolved.",
                claim="The proposed method is not safe for deployment.",
            ),
        ),
    ):
        store.add_record(record)

    package, _event = aggregate_type2_resolution(
        store,
        problem_id="problem_a",
        run_id="polarity_run",
    )
    assert package.primary_claim is not None
    assert package.primary_claim.agreement_count == 1
    assert package.primary_claim.dissent_count == 1
    assert len(package.alternatives) == 1
    assert {package.primary_claim.claim, package.alternatives[0].claim} == {
        "The proposed method is safe for deployment.",
        "The proposed method is not safe for deployment.",
    }
