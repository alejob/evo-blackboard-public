from __future__ import annotations

import json
import re
from pathlib import Path

from evo_blackboard.agents.local_model import (
    DEFAULT_PARSER_VERSION,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_VERIFIER_VERSION,
)
from evo_blackboard.benchmarks.graph_coloring import (
    GraphColoringProblem,
    graph_coloring_structured_output_schema,
    render_graph_coloring_prompt,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
)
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
from evo_blackboard.orchestration.synchronous import (
    _select_v10g_causal_context,
    _v10g_move_space_exhausted,
    _v10g_search_contract,
    run_synchronous_problem,
)


def _problem(*, max_steps: int = 4) -> GraphColoringProblem:
    return GraphColoringProblem(
        problem_id="v10g_contract",
        nodes=["node_a", "node_b", "node_c", "node_d"],
        edges=[
            ("node_a", "node_b"),
            ("node_b", "node_c"),
            ("node_c", "node_d"),
        ],
        color_count=3,
        max_steps=max_steps,
        generator_seed=113,
    )


def _record(
    record_id: str,
    *,
    timestamp: float,
    colors: dict[str, int],
) -> BlackboardRecord:
    return BlackboardRecord(
        record_id=record_id,
        creator_node_id=f"worker_{int(timestamp):03d}",
        artifact_type="color_assignment",
        content={"colors": colors},
        evidence_status=EvidenceStatus.FORMAT_VALID,
        timestamp=timestamp,
        problem_family="graph_coloring",
        problem_id="v10g_contract",
        validation_state={"is_syntactically_valid": True, "errors": []},
    )


def test_v10g_search_contract_and_exact_move_exclusion() -> None:
    assert _v10g_search_contract(
        has_parent=False,
        exhaustion_count=0,
    ) == ("initial", "full_colors", 1, None)
    assert _v10g_search_contract(
        has_parent=True,
        exhaustion_count=0,
    ) == ("single_action_primary", "moves", 1, 1)
    assert _v10g_search_contract(
        has_parent=True,
        exhaustion_count=1,
    ) == ("alternate_conflict_endpoint", "moves", 1, 1)
    assert _v10g_search_contract(
        has_parent=True,
        exhaustion_count=2,
    ) == ("expanded_sparse", "moves", 2, 4)
    assert _v10g_search_contract(
        has_parent=True,
        exhaustion_count=3,
    ) == ("full_restart", "full_colors", 1, None)

    problem = _problem()
    parent = {node_id: 0 for node_id in problem.nodes}
    schema = graph_coloring_structured_output_schema(
        problem,
        mode="moves",
        parent_colors=parent,
        parent_aware=True,
        min_moves=1,
        max_moves=1,
        required_node="node_a",
        excluded_moves={("node_a", 1)},
        minimal_output=True,
        single_action_output=True,
    )
    assert set(schema["properties"]) == {"move"}
    alternatives = schema["properties"]["move"]["oneOf"]
    assert len(alternatives) == 1
    assert alternatives[0]["properties"]["node"]["const"] == "v1"
    assert alternatives[0]["properties"]["new_color"]["enum"] == [2]

    expanded = graph_coloring_structured_output_schema(
        problem,
        mode="moves",
        parent_colors=parent,
        parent_aware=True,
        min_moves=2,
        max_moves=4,
        excluded_moves={("node_a", 1), ("node_b", 2)},
        minimal_output=True,
    )
    assert set(expanded["properties"]) == {"moves"}
    assert expanded["properties"]["moves"]["minItems"] == 2
    assert expanded["properties"]["moves"]["maxItems"] == 4
    choices = expanded["properties"]["moves"]["items"]["oneOf"]
    choices_by_alias = {
        choice["properties"]["node"]["const"]: choice
        for choice in choices
    }
    assert choices_by_alias["v1"]["properties"]["new_color"]["enum"] == [2]
    assert choices_by_alias["v2"]["properties"]["new_color"]["enum"] == [1]

    assert not _v10g_move_space_exhausted(
        parent,
        {("node_a", 1), ("node_a", 2)},
        color_count=problem.color_count,
    )
    assert _v10g_move_space_exhausted(
        parent,
        {
            (node_id, color)
            for node_id in problem.nodes
            for color in (1, 2)
        },
        color_count=problem.color_count,
    )


def test_v10g_context_is_best_parent_plus_most_diverse_alternative() -> None:
    primary = _record(
        "primary",
        timestamp=1.0,
        colors={"node_a": 0, "node_b": 1, "node_c": 0, "node_d": 1},
    )
    close = _record(
        "close",
        timestamp=2.0,
        colors={"node_a": 0, "node_b": 1, "node_c": 0, "node_d": 2},
    )
    diverse = _record(
        "diverse",
        timestamp=3.0,
        colors={"node_a": 2, "node_b": 0, "node_c": 2, "node_d": 1},
    )
    verification = {
        "primary": {"feedback_details": {"conflicts": []}},
        "close": {"feedback_details": {"conflicts": [["node_a", "node_b"]]}},
        "diverse": {
            "feedback_details": {
                "conflicts": [["node_a", "node_b"], ["node_b", "node_c"]]
            }
        },
    }
    selected = _select_v10g_causal_context(
        [close, diverse, primary],
        verification,
    )
    assert [record.record_id for record in selected] == ["primary", "diverse"]


def test_v10g_staged_config_and_prompt_load_without_running() -> None:
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "diagnostics"
        / (
            "graph_coloring_5_agent_audit_ollama_zopi_v10g_minimal_"
            "causal_frontier_fully_connected_staged.toml"
        )
    )
    bundle = load_two_agent_config(config_path)
    config = bundle.config
    assert config.worker_count == 5
    assert config.connectivity.topology == "fully_connected"
    assert config.context_policy == "causal_frontier_minimal_hybrid_v10g_v1"
    assert config.worker.structured_output_policy == (
        "graph_coloring_v10g_minimal_hybrid_v1"
    )
    assert config.worker.concurrency_limit == 5
    assert config.execution.worker_concurrency_limit == 5
    assert config.execution.genome_concurrency_limit == 5
    assert config.execution.protocol == "causal_frontier_rounds"
    assert config.execution.transitive_visibility is True
    assert "work_log" not in bundle.input_prompt

    prompt = render_graph_coloring_prompt(
        _problem(),
        [],
        prompt_version=GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION,
        proposal_mode="moves",
        search_stage="expanded_sparse",
        move_min=2,
        move_max=4,
        institutional_strategy={"strategy_id": "explore_bounded_v1"},
    )
    assert "Current proposal mode: PARENTED_MOVES" in prompt
    assert "exactly one top-level key: moves" in prompt
    assert "work_log must" not in prompt


def test_v10g_fake_frontier_caps_context_and_uses_minimal_json() -> None:
    worker_count = 5
    problem = _problem(max_steps=3)
    genome = fixed_two_agent_genome(
        seed=113,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy="causal_frontier_minimal_hybrid_v10g_v1",
        worker_count=worker_count,
        connectivity=AgentConnectivityConfig(topology="fully_connected"),
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10g-fully-connected",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=worker_count,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy="graph_coloring_v10g_minimal_hybrid_v1",
        seed=113,
    )
    move_by_worker = {
        "worker_002": ("v1", 1),
        "worker_003": ("v2", 1),
        "worker_004": ("v3", 1),
        "worker_005": ("v4", 1),
    }

    def completion(prompt: str) -> str:
        node_match = re.search(r"^Node ID: (.+)$", prompt, re.MULTILINE)
        step_match = re.search(r"^Step: (\d+)$", prompt, re.MULTILINE)
        assert node_match and step_match
        node_id = node_match.group(1)
        step = int(step_match.group(1))
        if step == 0:
            assert "Current proposal mode: INITIAL_COMPLETE_COLORING" in prompt
            return json.dumps(
                {"colors": {"v1": 0, "v2": 0, "v3": 0, "v4": 0}}
            )
        if step < worker_count:
            assert "Current proposal mode: SINGLE_MOVE" in prompt
            node, new_color = move_by_worker[node_id]
            return json.dumps({"move": {"node": node, "new_color": new_color}})
        return "not-json"

    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id="v10g_fully_connected_fake",
        max_rounds=3,
        execution_protocol="causal_frontier_rounds",
        transitive_visibility=True,
        continue_after_verified=True,
        no_change_retry_limit=1,
        same_parent_stall_exhaustion_limit=4,
        terminate_on_stalled_parents=False,
        restart_equal_conflict_min_hamming_distance=1,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION
        ),
        worker_concurrency_limit=worker_count,
    )
    accepted_wave_one = [
        record
        for record in trace.records
        if record.creator_node_id != "worker_001"
        and isinstance(record.content.get("moves"), list)
    ]
    assert accepted_wave_one
    assert all("work_log" not in record.content for record in accepted_wave_one)
    assert all(
        "message_to_agents" not in record.content
        for record in accepted_wave_one
    )

    merge_contexts = [
        event.payload
        for event in trace.events
        if event.event_type == "causal_frontier_context_selected"
        and event.payload["wave"] == 2
    ]
    assert merge_contexts
    assert all(
        len(context["selected_alternative_record_ids"]) <= 1
        for context in merge_contexts
    )
    assert any(
        len(context["selected_alternative_record_ids"]) == 1
        for context in merge_contexts
    )
    assert all(context["selected_record_limit"] == 2 for context in merge_contexts)


def test_v10g_exhausted_retry_space_promotes_to_full_restart() -> None:
    problem = GraphColoringProblem(
        problem_id="v10g_move_space_exhaustion",
        nodes=["node_a", "node_b", "node_c"],
        edges=[
            ("node_a", "node_b"),
            ("node_a", "node_c"),
            ("node_b", "node_c"),
        ],
        color_count=3,
        max_steps=5,
        generator_seed=117,
    )
    genome = fixed_two_agent_genome(
        seed=117,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy="causal_frontier_minimal_hybrid_v10g_v1",
        worker_count=2,
        connectivity=AgentConnectivityConfig(topology="fully_connected"),
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10g-move-space-exhaustion",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=2,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy="graph_coloring_v10g_minimal_hybrid_v1",
        seed=117,
    )
    legal_moves = [
        ("v1", 1),
        ("v1", 2),
        ("v2", 0),
        ("v2", 2),
        ("v3", 0),
        ("v3", 1),
    ]
    move_index_by_worker: dict[str, int] = {}

    def completion(prompt: str) -> str:
        node_match = re.search(r"^Node ID: (.+)$", prompt, re.MULTILINE)
        assert node_match
        node_id = node_match.group(1)
        if "Current proposal mode: INITIAL_COMPLETE_COLORING" in prompt:
            return json.dumps(
                {"colors": {"v1": 0, "v2": 1, "v3": 2}}
            )
        if "Current proposal mode: FULL_RESTART" in prompt:
            return json.dumps(
                {"colors": {"v1": 1, "v2": 2, "v3": 0}}
            )
        index = move_index_by_worker.get(node_id, 0)
        alias, color = legal_moves[index % len(legal_moves)]
        move_index_by_worker[node_id] = index + 1
        return json.dumps({"move": {"node": alias, "new_color": color}})

    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id="v10g_move_space_exhaustion_fake",
        max_rounds=5,
        execution_protocol="causal_frontier_rounds",
        transitive_visibility=True,
        continue_after_verified=True,
        no_change_retry_limit=len(legal_moves),
        same_parent_stall_exhaustion_limit=4,
        terminate_on_stalled_parents=False,
        restart_equal_conflict_min_hamming_distance=1,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_13_VERSION
        ),
        worker_concurrency_limit=2,
    )

    exhausted_events = [
        event
        for event in trace.events
        if event.event_type == "v10g_move_space_exhausted"
    ]
    assert exhausted_events
    assert all(
        event.payload["next_search_stage"] == "full_restart"
        for event in exhausted_events
    )
    assert any(
        event.event_type == "search_stage_selected"
        and event.payload["search_stage"] == "full_restart"
        for event in trace.events
    )
