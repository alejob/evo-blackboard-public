from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from evo_blackboard.agents.local_model import (
    DEFAULT_PARSER_VERSION,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_VERIFIER_VERSION,
)
from evo_blackboard.baselines.solo import run_solo_baseline
from evo_blackboard.benchmarks.graph_coloring import (
    GraphColoringProblem,
    graph_coloring_agent_action_schema,
    parse_graph_coloring_agent_action,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION,
)
from evo_blackboard.blackboard.store import BlackboardStore
from evo_blackboard.experiments.two_agent_graph_coloring import (
    fixed_two_agent_genome,
    load_two_agent_config,
)
from evo_blackboard.genomes.contracts import (
    AgentConnectivityConfig,
    BlackboardRecord,
    EvidenceStatus,
    WorkerManifest,
)
from evo_blackboard.metrics.tracing import compute_trace_metrics
from evo_blackboard.orchestration.synchronous import run_synchronous_problem


POLICIES = {
    "v11a": (
        "causal_frontier_agent_organized_v11a_static_schema_v1",
        "graph_coloring_v11a_static_agent_action_v1",
    ),
    "v11b": (
        "causal_frontier_agent_organized_v11b_parent_choice_v1",
        "graph_coloring_v11b_agent_parent_action_v1",
    ),
    "v11c": (
        "causal_frontier_agent_organized_v11c_branching_v1",
        "graph_coloring_v11c_branching_action_v1",
    ),
    "v11d": (
        "causal_frontier_agent_organized_v11d_minimal_v1",
        "graph_coloring_v11d_minimal_action_v1",
    ),
}


def _problem(*, max_steps: int = 3) -> GraphColoringProblem:
    return GraphColoringProblem(
        problem_id="v11_triangle",
        nodes=["node_a", "node_b", "node_c"],
        edges=[
            ("node_a", "node_b"),
            ("node_a", "node_c"),
            ("node_b", "node_c"),
        ],
        color_count=3,
        max_steps=max_steps,
        generator_seed=211,
    )


def _coordination(
    *,
    parent_record_id: str | None,
    requested_action: str,
    branch_id: str = "main",
    dependencies: list[str] | None = None,
    negatives: list[str] | None = None,
) -> dict[str, object]:
    return {
        "branch_id": branch_id,
        "parent_record_id": parent_record_id,
        "focus_nodes": ["v1"],
        "avoid_moves": [],
        "negative_evidence_record_ids": negatives or [],
        "requested_action": requested_action,
        "branch_objective": "reduce_conflicts",
        "confidence": 0.6,
        "dependency_record_ids": dependencies or [],
    }


def _restart(
    colors: dict[str, int],
    *,
    parent_record_id: str | None,
    branch_id: str = "main",
    dependencies: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "coordination": _coordination(
                parent_record_id=parent_record_id,
                requested_action="restart",
                branch_id=branch_id,
                dependencies=dependencies,
            ),
            "action": {"kind": "restart", "colors": colors},
        }
    )


def _moves(
    moves: list[dict[str, object]],
    *,
    parent_record_id: str,
    requested_action: str = "repair",
    branch_id: str = "main",
) -> str:
    return json.dumps(
        {
            "coordination": _coordination(
                parent_record_id=parent_record_id,
                requested_action=requested_action,
                branch_id=branch_id,
            ),
            "action": {"kind": "moves", "moves": moves},
        }
    )


def _run(
    arm: str,
    completion,
    *,
    max_rounds: int = 3,
    run_id: str | None = None,
):
    context_policy, structured_policy = POLICIES[arm]
    genome = fixed_two_agent_genome(
        seed=211,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy=context_policy,
        worker_count=2,
        connectivity=AgentConnectivityConfig(topology="fully_connected"),
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag=f"fake:{arm}",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=2,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy=structured_policy,
        seed=211,
    )
    return run_synchronous_problem(
        genome=genome,
        problem=_problem(max_steps=max_rounds),
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id=run_id or f"{arm}_fake",
        max_rounds=max_rounds,
        max_tokens=100_000,
        execution_protocol="causal_frontier_rounds",
        transitive_visibility=True,
        worker_concurrency_limit=2,
        no_change_retry_limit=0,
        same_parent_stall_exhaustion_limit=0,
        terminate_on_stalled_parents=False,
        restart_equal_conflict_min_hamming_distance=0,
        temporary_regression_conflict_limit=2 if arm in {"v11c", "v11d"} else 0,
    )


def _step(prompt: str) -> int:
    match = re.search(r"^Step: (\d+)$", prompt, re.MULTILINE)
    assert match
    return int(match.group(1))


def test_v11_schema_is_static_and_parser_preserves_worker_choices() -> None:
    problem = _problem()
    schema = graph_coloring_agent_action_schema(problem, max_moves=3)
    schema_again = graph_coloring_agent_action_schema(problem, max_moves=3)

    assert schema == schema_again
    serialized = json.dumps(schema, sort_keys=True)
    assert "parent_record_id" in serialized
    assert "required_node" not in serialized
    assert "excluded_moves" not in serialized
    assert "minContains" not in serialized
    assert '"const": "moves"' in serialized
    assert '"const": "restart"' in serialized
    assert schema["properties"]["action"]["oneOf"][0]["properties"]["moves"][
        "maxItems"
    ] == 3

    raw = _moves(
        [{"node": "v3", "new_color": 2}, {"node": "v1", "new_color": 1}],
        parent_record_id="visible_parent",
    )
    action, validation = parse_graph_coloring_agent_action(
        raw,
        problem,
        max_moves=3,
    )
    assert validation.is_syntactically_valid
    assert action is not None
    assert action.coordination.parent_record_id == "visible_parent"
    assert [(move.node, move.new_color) for move in action.moves] == [
        ("node_c", 2),
        ("node_a", 1),
    ]


def test_v11_pilot_matrix_loads_without_running_and_is_not_pooled() -> None:
    config_dir = Path(__file__).parents[1] / "configs" / "diagnostics"
    paths = sorted(config_dir.glob("graph_coloring_5_agent_pilot_v11*.toml"))
    assert len(paths) == 5
    bundles = [load_two_agent_config(path) for path in paths]

    assert {bundle.config.seed for bundle in bundles} == {2026091101}
    assert all(bundle.config.benchmark.problem_count == 2 for bundle in bundles)
    assert len({bundle.config.output_dir for bundle in bundles}) == 5
    v11 = [
        bundle
        for bundle in bundles
        if bundle.config.context_policy.startswith(
            "causal_frontier_agent_organized_v11"
        )
    ]
    assert len(v11) == 4
    assert len({bundle.config.context_policy for bundle in v11}) == 4
    assert len({bundle.config.worker.structured_output_policy for bundle in v11}) == 4
    assert all(bundle.config.no_change_retry_limit == 0 for bundle in v11)
    assert all(bundle.config.same_parent_stall_exhaustion_limit == 0 for bundle in v11)


def test_v11_solo_baseline_uses_same_envelope_and_scores_restart() -> None:
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v11-solo",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=2,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy="graph_coloring_v11a_static_agent_action_v1",
        seed=211,
    )

    def completion(prompt: str) -> str:
        assert "graph_coloring_agent_organized_v11a_task_v1.0.0" in prompt
        assert "Visible typed records: []" in prompt
        return _restart(
            {"v1": 0, "v2": 1, "v3": 2},
            parent_record_id=None,
            branch_id="solo",
        )

    result = run_solo_baseline(
        problem=_problem(),
        manifest=manifest,
        token_budget=20_000,
        completion_fn=completion,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_AGENT_ORGANIZED_V11A_PROMPT_VERSION
        ),
        graph_coloring_agent_action_max_moves=3,
    )

    assert result.final_correct is True
    assert result.final_score == 1.0
    assert result.attempts == 1


def test_v11b_explicit_visible_parent_and_plausible_coordination() -> None:
    parent_id = "v11b_visible_r0_s0_worker_001"

    def completion(prompt: str) -> str:
        if _step(prompt) == 0:
            return _restart(
                {"v1": 0, "v2": 0, "v3": 1},
                parent_record_id=None,
            )
        return _moves(
            [{"node": "v1", "new_color": 2}],
            parent_record_id=parent_id,
            requested_action="continue_branch",
        )

    trace = _run("v11b", completion, max_rounds=2, run_id="v11b_visible")
    assert trace.final_candidate is not None
    candidate = next(
        record
        for record in trace.records
        if record.record_id.endswith("worker_002")
        and record.artifact_type == "color_assignment"
    )
    assert candidate.content["parent_record_id"] == parent_id
    assert candidate.parent_ids[0] == parent_id
    coordination = next(
        record
        for record in trace.records
        if record.artifact_type == "coordination_intent"
        and record.creator_node_id == "worker_002"
    )
    assert coordination.evidence_status == EvidenceStatus.PLAUSIBLE
    event = next(
        event.payload
        for event in trace.events
        if event.event_type == "v11_action_evaluated"
        and event.payload["node_id"] == "worker_002"
    )
    assert event["parent_selected_by"] == "worker"
    assert event["cross_worker_parent_adoption"] is True


def test_v11b_rejects_invisible_parent_without_substitution() -> None:
    def completion(prompt: str) -> str:
        if _step(prompt) == 0:
            return _restart(
                {"v1": 0, "v2": 0, "v3": 1},
                parent_record_id=None,
            )
        return _moves(
            [{"node": "v1", "new_color": 2}],
            parent_record_id="not_visible",
        )

    trace = _run("v11b", completion, max_rounds=2, run_id="v11b_invisible")
    rejected = [
        record
        for record in trace.records
        if record.creator_node_id == "worker_002"
    ]
    assert rejected
    assert all(record.evidence_status == EvidenceStatus.REJECTED for record in rejected)
    action = next(
        event.payload
        for event in trace.events
        if event.event_type == "v11_action_evaluated"
        and event.payload["node_id"] == "worker_002"
    )
    assert "INVALID_OR_INVISIBLE_PARENT" in action["rejection_codes"]
    assert action["parent_record_id"] is None


def test_v11c_accepts_bounded_regression_then_agent_selected_rollback() -> None:
    first = "v11c_branch_r0_s0_worker_001"

    def completion(prompt: str) -> str:
        step = _step(prompt)
        if step == 0:
            return _restart(
                {"v1": 0, "v2": 0, "v3": 1},
                parent_record_id=None,
            )
        if step == 1:
            return _moves(
                [{"node": "v3", "new_color": 0}],
                parent_record_id=first,
                requested_action="create_branch",
                branch_id="detour",
            )
        return _moves(
            [{"node": "v1", "new_color": 2}],
            parent_record_id=first,
            requested_action="rollback",
            branch_id="detour",
        )

    trace = _run("v11c", completion, run_id="v11c_branch")
    actions = [
        event.payload
        for event in trace.events
        if event.event_type == "v11_action_evaluated"
    ]
    regression = next(payload for payload in actions if payload["step"] == 1)
    rollback = next(payload for payload in actions if payload["step"] == 2)
    assert regression["accepted"] is True
    assert regression["conflict_delta"] == 2
    assert regression["temporary_regression"] is True
    assert regression["branch_created"] is True
    assert rollback["accepted"] is True
    assert rollback["rollback"] is True
    assert rollback["parent_record_id"] == first
    assert rollback["recovered_after_regression"] is True
    assert trace.final_candidate is not None
    metrics = compute_trace_metrics(trace)
    assert metrics["accepted_temporary_regression_count"] == 1
    assert metrics["rollback_count"] == 1
    assert metrics["recovery_after_regression_count"] == 1


@pytest.mark.parametrize(
    ("arm", "repeat_accepted"),
    [("v11c", False), ("v11d", True)],
)
def test_v11d_delegates_repetition_avoidance(
    arm: str,
    repeat_accepted: bool,
) -> None:
    first = f"{arm}_repeat_r0_s0_worker_001"
    second = f"{arm}_repeat_r1_s1_worker_002"

    def completion(prompt: str) -> str:
        step = _step(prompt)
        if step == 0:
            return _restart(
                {"v1": 0, "v2": 0, "v3": 1},
                parent_record_id=None,
            )
        if step == 1:
            return _moves(
                [{"node": "v3", "new_color": 0}],
                parent_record_id=first,
                requested_action="create_branch",
                branch_id="repeat_path",
            )
        return _restart(
            {"v1": 0, "v2": 0, "v3": 1},
            parent_record_id=second,
            branch_id="repeat_path",
        )

    trace = _run(arm, completion, run_id=f"{arm}_repeat")
    repeated = next(
        event.payload
        for event in trace.events
        if event.event_type == "v11_action_evaluated"
        and event.payload["step"] == 2
    )
    assert repeated["repeated_coloring"] is True
    assert repeated["accepted"] is repeat_accepted
    assert ("REPEATED_COLORING" in repeated["rejection_codes"]) is (
        not repeat_accepted
    )


def test_rejected_evidence_cannot_be_smuggled_in_as_dependency() -> None:
    rejected_id = "v11d_evidence_r0_s0_worker_001"

    def completion(prompt: str) -> str:
        if _step(prompt) == 0:
            return "not-json"
        return _restart(
            {"v1": 0, "v2": 1, "v3": 2},
            parent_record_id=None,
            dependencies=[rejected_id],
        )

    trace = _run("v11d", completion, max_rounds=2, run_id="v11d_evidence")
    assert trace.final_candidate is None
    second_records = [
        record
        for record in trace.records
        if record.creator_node_id == "worker_002"
    ]
    assert second_records
    assert all(
        record.evidence_status == EvidenceStatus.REJECTED
        for record in second_records
    )
    verification = next(
        event.payload["verification_result"]
        for event in trace.events
        if event.event_type == "verification_completed"
        and event.payload["record_id"].endswith("worker_002")
    )
    assert verification["is_semantically_correct"] is True
    action = next(
        event.payload
        for event in trace.events
        if event.event_type == "v11_action_evaluated"
        and event.payload["node_id"] == "worker_002"
    )
    assert "INVALID_COORDINATION_REFERENCES" in action["rejection_codes"]


def test_v10g_genome_contract_remains_without_v11_coordination_permission() -> None:
    genome = fixed_two_agent_genome(
        seed=211,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy="causal_frontier_minimal_hybrid_v10g_v1",
        worker_count=2,
        connectivity=AgentConnectivityConfig(topology="fully_connected"),
    )
    assert genome.aggregation_rules["worker_context_selection"] == (
        "causal_frontier_minimal_hybrid_v10g_v1"
    )
    assert genome.aggregation_rules["agent_organized_ablation_arm"] == (
        "not_applicable"
    )
    assert all(
        "coordination_intent" not in genome.read_permissions[node_id]
        for node_id in genome.node_ids
    )
    store = BlackboardStore(genome)
    with pytest.raises(PermissionError, match="coordination_intent"):
        store.add_record(
            BlackboardRecord(
                record_id="forbidden_coordination",
                creator_node_id="worker_001",
                artifact_type="coordination_intent",
                content={},
                evidence_status=EvidenceStatus.DRAFT,
                timestamp=0.0,
            )
        )


def test_v11_coordination_dependency_invalidation_propagates() -> None:
    context_policy, _structured_policy = POLICIES["v11c"]
    genome = fixed_two_agent_genome(
        seed=211,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy=context_policy,
        worker_count=2,
        connectivity=AgentConnectivityConfig(topology="fully_connected"),
    )
    store = BlackboardStore(genome)
    root = BlackboardRecord(
        record_id="color_root",
        creator_node_id="worker_001",
        artifact_type="color_assignment",
        content={"colors": {"node_a": 0, "node_b": 0, "node_c": 1}},
        evidence_status=EvidenceStatus.DRAFT,
        timestamp=0.0,
        problem_family="graph_coloring",
        problem_id="v11_triangle",
        validation_state={"is_syntactically_valid": True, "errors": []},
    )
    store.add_record(root)
    store.transition(root.record_id, EvidenceStatus.FORMAT_VALID)
    coordination = BlackboardRecord(
        record_id="coordination_child",
        parent_ids=[root.record_id],
        creator_node_id="worker_002",
        artifact_type="coordination_intent",
        content=_coordination(
            parent_record_id=root.record_id,
            requested_action="continue_branch",
        ),
        evidence_status=EvidenceStatus.DRAFT,
        dependencies=[root.record_id],
        timestamp=1.0,
        problem_family="graph_coloring",
        problem_id="v11_triangle",
        validation_state={"is_syntactically_valid": True, "errors": []},
    )
    store.add_record(coordination)
    store.transition(coordination.record_id, EvidenceStatus.PLAUSIBLE)

    store.transition(root.record_id, EvidenceStatus.REJECTED)

    assert store.get_record(coordination.record_id).evidence_status == (
        EvidenceStatus.INCOMPLETE
    )
    assert any(
        event.event_type == "invalidation"
        and event.payload["record_id"] == coordination.record_id
        for event in store.events
    )
