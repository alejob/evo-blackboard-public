from __future__ import annotations

import json
import re
from pathlib import Path

from evo_blackboard.agents.local_model import (
    DEFAULT_PARSER_VERSION,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_VERIFIER_VERSION,
)
from evo_blackboard.baselines.solo import run_solo_baseline
from evo_blackboard.benchmarks.graph_coloring import (
    GraphColoringProblem,
    graph_coloring_structured_output_schema,
    parse_graph_coloring_candidate,
    render_graph_coloring_prompt,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION,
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
    _format_verified_visible_record,
    _global_best_coloring_proposal,
    _v10c_search_contract,
    _v10e_search_contract,
    run_synchronous_problem,
)


def _problem() -> GraphColoringProblem:
    return GraphColoringProblem(
        problem_id="v10_contract",
        nodes=["node_a", "node_b", "node_c"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        max_steps=4,
        generator_seed=101,
    )


def _record(
    record_id: str,
    *,
    creator: str,
    timestamp: float,
    colors: dict[str, int],
) -> BlackboardRecord:
    return BlackboardRecord(
        record_id=record_id,
        creator_node_id=creator,
        artifact_type="color_assignment",
        content={
            "work_log": "trace-only verbose work",
            "message_to_agents": "Inspect the remaining conflicts.",
            "colors": colors,
            "moves": [{"node": "node_a", "new_color": 1}],
        },
        evidence_status=EvidenceStatus.FORMAT_VALID,
        timestamp=timestamp,
        problem_family="graph_coloring",
        problem_id="v10_contract",
        validation_state={"is_syntactically_valid": True, "errors": []},
    )


def test_v10_parent_aware_schema_excludes_parent_colors_and_bounds_moves() -> None:
    problem = _problem()
    parent = {"node_a": 0, "node_b": 1, "node_c": 2}
    schema = graph_coloring_structured_output_schema(
        problem,
        mode="moves",
        parent_colors=parent,
        parent_aware=True,
        min_moves=2,
        max_moves=4,
        required_node="node_b",
    )
    moves = schema["properties"]["moves"]
    assert moves["minItems"] == 2
    assert moves["maxItems"] == 4
    assert moves["contains"]["properties"]["node"]["const"] == "v2"
    alternatives = moves["items"]["oneOf"]
    assert len(alternatives) == 3
    for index, alternative in enumerate(alternatives):
        assert alternative["properties"]["node"]["const"] == f"v{index + 1}"
        assert parent[problem.nodes[index]] not in (
            alternative["properties"]["new_color"]["enum"]
        )


def test_v10_global_best_is_conflict_ranked_not_latest_or_other_only() -> None:
    older_own_best = _record(
        "older_own_best",
        creator="worker_001",
        timestamp=1.0,
        colors={"node_a": 0, "node_b": 1, "node_c": 0},
    )
    latest_other_worse = _record(
        "latest_other_worse",
        creator="worker_002",
        timestamp=9.0,
        colors={"node_a": 0, "node_b": 0, "node_c": 0},
    )
    selected = _global_best_coloring_proposal(
        [latest_other_worse, older_own_best],
        {
            "older_own_best": {
                "feedback_details": {"conflicts": []},
            },
            "latest_other_worse": {
                "feedback_details": {
                    "conflicts": [
                        ["node_a", "node_b"],
                        ["node_b", "node_c"],
                    ]
                },
            },
        },
    )
    assert [record.record_id for record in selected] == ["older_own_best"]


def test_v10c_compact_context_and_escalation_contract() -> None:
    record = _record(
        "parent",
        creator="worker_002",
        timestamp=1.0,
        colors={"node_a": 0, "node_b": 0, "node_c": 0},
    )
    compact = _format_verified_visible_record(
        record,
        checker_result={
            "is_semantically_correct": False,
            "score": 0.0,
            "feedback_details": {
                "conflicts": [["node_a", "node_b"]],
                "edge_count": 2,
            },
        },
        typed_only=True,
        compact=True,
    )
    assert set(compact["content"]) == {"message_to_agents", "colors"}
    assert compact["checker_result"]["feedback_details"] == {
        "conflicts": [["node_a", "node_b"]]
    }
    assert _v10c_search_contract(
        node_id="worker_001",
        has_parent=True,
        exhaustion_count=0,
    ) == ("sparse_primary", "moves", 1, 2)
    assert _v10c_search_contract(
        node_id="worker_002",
        has_parent=True,
        exhaustion_count=0,
    ) == ("sparse_primary", "moves", 2, 4)
    assert _v10c_search_contract(
        node_id="worker_001",
        has_parent=True,
        exhaustion_count=3,
    ) == ("full_restart", "full_colors", 1, None)


def test_v10_prompts_end_with_fresh_json_rule() -> None:
    for version in (
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_9_VERSION,
        GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION,
    ):
        prompt = render_graph_coloring_prompt(
            _problem(),
            [],
            prompt_version=version,
            proposal_mode="full_colors",
            institutional_strategy={
                "strategy_id": "exploit_sparse_v1",
                "sparsity_bias": 1.0,
            },
            restart_min_hamming_distance=1,
        )
        assert prompt.endswith(
            "No copy text from the visible record. Generate a new JSON object."
        )


def test_v10_diagnostic_configs_load_without_running() -> None:
    config_dir = (
        Path(__file__).parents[1] / "configs" / "diagnostics"
    )
    expected = {
        "v10a_global_best_novel_moves": (
            "global_best_valid_proposal_v10a_novel_moves_v1",
            "graph_coloring_v10a_global_best_moves_v1",
            2,
            0,
        ),
        "v10b_parent_aware_schema": (
            "global_best_valid_proposal_v10b_parent_schema_v1",
            "graph_coloring_v10b_parent_aware_moves_v1",
            2,
            0,
        ),
        "v10c_hybrid_escalation": (
            "global_best_valid_proposal_v10c_hybrid_escalation_v1",
            "graph_coloring_v10c_hybrid_escalation_v1",
            4,
            5,
        ),
    }
    for stem, (
        context_policy,
        structured_policy,
        stall_limit,
        hamming_distance,
    ) in expected.items():
        bundle = load_two_agent_config(
            config_dir
            / (
                "graph_coloring_two_agent_audit_ollama_zopi_"
                f"{stem}_ctx131k.toml"
            )
        )
        assert bundle.config.context_policy == context_policy
        assert (
            bundle.config.worker.structured_output_policy
            == structured_policy
        )
        assert (
            bundle.config.same_parent_stall_exhaustion_limit
            == stall_limit
        )
        assert (
            bundle.config.restart_equal_conflict_min_hamming_distance
            == hamming_distance
        )
        assert bundle.config.terminate_on_stalled_parents is True


def test_v10_no_stall_100_round_configs_load_without_running() -> None:
    config_dir = Path(__file__).parents[1] / "configs" / "diagnostics"
    stems = (
        "v10a_global_best_novel_moves",
        "v10b_parent_aware_schema",
        "v10c_hybrid_escalation",
    )
    for stem in stems:
        bundle = load_two_agent_config(
            config_dir
            / (
                "graph_coloring_two_agent_audit_ollama_zopi_"
                f"{stem}_no_stall_100r_ctx131k.toml"
            )
        )
        assert bundle.config.execution.max_rounds == 100
        assert bundle.config.benchmark.graph_generator.problem_max_steps == 100
        assert bundle.config.terminate_on_stalled_parents is False


def test_v10d_two_and_three_agent_configs_load_without_running() -> None:
    config_dir = Path(__file__).parents[1] / "configs" / "diagnostics"
    for worker_label, worker_count in (("two", 2), ("three", 3)):
        bundle = load_two_agent_config(
            config_dir
            / (
                f"graph_coloring_{worker_label}_agent_audit_ollama_zopi_"
                "v10d_sequential_repair_no_stall_300r_ctx131k.toml"
            )
        )
        config = bundle.config
        assert config.context_policy == (
            "sequential_active_proposal_v10d_repair_v1"
        )
        assert config.worker.structured_output_policy == (
            "graph_coloring_v10d_sequential_repair_v1"
        )
        assert config.execution.protocol == "sequential_chain_rounds"
        assert config.worker_count == worker_count
        assert config.worker.concurrency_limit == 1
        assert config.execution.worker_concurrency_limit == 1
        assert config.execution.max_rounds == 300
        assert config.terminate_on_stalled_parents is False
        genome = fixed_two_agent_genome(
            seed=config.seed,
            prompt_version=DEFAULT_PROMPT_VERSION,
            context_policy=config.context_policy,
            worker_count=worker_count,
        )
        assert genome.schedule.execution_order == [
            [node_id] for node_id in genome.node_ids
        ]
        assert genome.aggregation_rules["execution_protocol"] == (
            "sequential_chain_rounds"
        )


def test_v10d_commits_each_agent_before_the_next_in_the_same_round() -> None:
    problem = GraphColoringProblem(
        problem_id="v10d_sequential_fake",
        nodes=["node_a", "node_b", "node_c", "node_d"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        max_steps=1,
        generator_seed=104,
    )
    genome = fixed_two_agent_genome(
        seed=104,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy="sequential_active_proposal_v10d_repair_v1",
        worker_count=3,
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10d",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=1,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy="graph_coloring_v10d_sequential_repair_v1",
        seed=104,
    )

    def completion(prompt: str) -> str:
        nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
        node_match = re.search(r"^Node ID: (.+)$", prompt, re.MULTILINE)
        assert nodes_match and node_match
        aliases = json.loads(nodes_match.group(1))
        node_id = node_match.group(1)
        if node_id == "worker_001":
            assert "Current proposal mode: INITIAL_COMPLETE_COLORING" in prompt
            return json.dumps(
                {
                    "work_log": "Created the initial chain state.",
                    "message_to_agents": "Move the current conflict.",
                    "colors": {
                        aliases[0]: 0,
                        aliases[1]: 0,
                        aliases[2]: 1,
                        aliases[3]: 0,
                    },
                }
            )
        assert "Current proposal mode: PARENTED_MOVES" in prompt
        if node_id == "worker_002":
            return json.dumps(
                {
                    "work_log": "Shifted the conflict without worsening it.",
                    "message_to_agents": "Repair the shifted conflict.",
                    "moves": [
                        {"node": aliases[1], "new_color": 1},
                        {"node": aliases[3], "new_color": 1},
                    ],
                }
            )
        return json.dumps(
            {
                "work_log": "Removed the final conflict.",
                "message_to_agents": "The checker should certify this.",
                "moves": [
                    {"node": aliases[2], "new_color": 2},
                    {"node": aliases[3], "new_color": 2},
                ],
            }
        )

    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id="v10d_sequential_fake",
        max_rounds=1,
        execution_protocol="sequential_chain_rounds",
        continue_after_verified=False,
        no_change_retry_limit=1,
        same_parent_stall_exhaustion_limit=4,
        terminate_on_stalled_parents=False,
        restart_equal_conflict_min_hamming_distance=2,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION
        ),
        worker_concurrency_limit=1,
    )
    records = sorted(trace.records, key=lambda record: record.timestamp)
    assert [record.creator_node_id for record in records] == [
        "worker_001",
        "worker_002",
        "worker_003",
    ]
    assert records[1].parent_ids == [records[0].record_id]
    assert records[2].parent_ids == [records[1].record_id]
    assert trace.final_candidate is not None
    assert trace.token_usage["calls_completed"] == 3
    completed_calls = [
        event
        for event in trace.events
        if event.event_type == "worker_call_completed"
    ]
    assert {event.payload["round"] for event in completed_calls} == {0}
    advances = [
        event
        for event in trace.events
        if event.event_type == "sequential_active_parent_advanced"
    ]
    assert len(advances) == 3
    assert advances[1].payload["equal_quality_transition"] is True
    assert advances[2].payload["previous_active_parent_record_id"] == (
        records[1].record_id
    )
    assert trace.concurrency.global_peak_in_flight == 1


def test_v10e_minimal_schema_parser_and_search_contract() -> None:
    problem = _problem()
    initial_schema = graph_coloring_structured_output_schema(
        problem,
        mode="full_colors",
        minimal_output=True,
    )
    assert set(initial_schema["properties"]) == {"colors"}
    assert initial_schema["required"] == ["colors"]

    parent = {"node_a": 0, "node_b": 0, "node_c": 1}
    move_schema = graph_coloring_structured_output_schema(
        problem,
        mode="moves",
        parent_colors=parent,
        parent_aware=False,
        min_moves=1,
        max_moves=1,
        minimal_output=True,
        single_action_output=True,
    )
    assert set(move_schema["properties"]) == {"move"}
    assert move_schema["required"] == ["move"]
    assert set(move_schema["properties"]["move"]["properties"]) == {
        "node",
        "new_color",
    }

    parsed = parse_graph_coloring_candidate(
        '{"move":{"node":"v2","new_color":2}}',
        problem,
        require_moves_output=True,
        minimal_output=True,
        single_action_output=True,
        strict_json_output=True,
    )
    assert parsed == {
        "moves": [{"node": "node_b", "new_color": 2}],
    }
    assert (
        parse_graph_coloring_candidate(
            '{"move":{"node":"v2","new_color":2},"work_log":"extra"}',
            problem,
            require_moves_output=True,
            minimal_output=True,
            single_action_output=True,
            strict_json_output=True,
        )
        is None
    )
    assert _v10e_search_contract(
        has_parent=False,
        exhaustion_count=0,
    ) == ("initial", "full_colors", 1, None)
    assert _v10e_search_contract(
        has_parent=True,
        exhaustion_count=0,
    ) == ("single_action_primary", "moves", 1, 1)
    assert _v10e_search_contract(
        has_parent=True,
        exhaustion_count=9,
    ) == ("alternate_conflict_endpoint", "moves", 1, 1)


def test_v10e_config_and_prompt_load_without_running() -> None:
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "diagnostics"
        / (
            "graph_coloring_two_agent_audit_ollama_zopi_"
            "v10e_sequential_single_action_no_stall_300r_ctx131k.toml"
        )
    )
    bundle = load_two_agent_config(config_path)
    config = bundle.config
    assert config.context_policy == (
        "sequential_active_proposal_v10e_single_action_v1"
    )
    assert config.worker.structured_output_policy == (
        "graph_coloring_v10e_sequential_single_action_v1"
    )
    assert config.worker_count == 2
    assert config.execution.protocol == "sequential_chain_rounds"
    assert config.execution.worker_concurrency_limit == 1
    assert config.terminate_on_stalled_parents is False
    assert config.restart_equal_conflict_min_hamming_distance == 0
    assert "work_log" not in bundle.input_prompt

    prompt = render_graph_coloring_prompt(
        _problem(),
        [],
        prompt_version=GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION,
        proposal_mode="full_colors",
        institutional_strategy={"strategy_id": "exploit_sparse_v1"},
    )
    assert "Current proposal mode: INITIAL_COMPLETE_COLORING" in prompt
    assert "exactly one top-level key: colors" in prompt


def test_v10e_commits_one_minimal_action_to_the_sequential_chain() -> None:
    problem = GraphColoringProblem(
        problem_id="v10e_sequential_fake",
        nodes=["node_a", "node_b", "node_c"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        max_steps=1,
        generator_seed=105,
    )
    context_policy = "sequential_active_proposal_v10e_single_action_v1"
    genome = fixed_two_agent_genome(
        seed=105,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy=context_policy,
        worker_count=2,
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10e",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=1,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy=(
            "graph_coloring_v10e_sequential_single_action_v1"
        ),
        seed=105,
    )

    def completion(prompt: str) -> str:
        nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
        node_match = re.search(r"^Node ID: (.+)$", prompt, re.MULTILINE)
        assert nodes_match and node_match
        aliases = json.loads(nodes_match.group(1))
        if node_match.group(1) == "worker_001":
            assert "Current proposal mode: INITIAL_COMPLETE_COLORING" in prompt
            assert "exactly one top-level key: colors" in prompt
            return json.dumps(
                {
                    "colors": {
                        aliases[0]: 0,
                        aliases[1]: 0,
                        aliases[2]: 1,
                    }
                }
            )
        assert "Current proposal mode: SINGLE_MOVE" in prompt
        assert '"checker_result"' in prompt
        assert '"conflicts"' in prompt
        assert "exactly one top-level key: move" in prompt
        return json.dumps(
            {"move": {"node": aliases[1], "new_color": 2}}
        )

    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id="v10e_sequential_fake",
        max_rounds=1,
        execution_protocol="sequential_chain_rounds",
        continue_after_verified=False,
        no_change_retry_limit=1,
        same_parent_stall_exhaustion_limit=4,
        terminate_on_stalled_parents=False,
        restart_equal_conflict_min_hamming_distance=0,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION
        ),
        worker_concurrency_limit=1,
    )
    records = sorted(trace.records, key=lambda record: record.timestamp)
    assert len(records) == 2
    assert records[1].parent_ids == [records[0].record_id]
    assert records[1].content["moves"] == [
        {"node": "node_b", "new_color": 2}
    ]
    assert "work_log" not in records[1].content
    assert "message_to_agents" not in records[1].content
    assert trace.final_candidate is not None
    assert trace.token_usage["calls_completed"] == 2


def test_v10f_declarative_topologies_cover_two_through_five_workers() -> None:
    context_policy = "causal_frontier_multiparent_v10f_v1"
    for worker_count in range(2, 6):
        node_ids = [f"worker_{index + 1:03d}" for index in range(worker_count)]
        for topology in ("chain", "cycle", "fully_connected"):
            genome = fixed_two_agent_genome(
                seed=107,
                prompt_version=DEFAULT_PROMPT_VERSION,
                context_policy=context_policy,
                worker_count=worker_count,
                connectivity=AgentConnectivityConfig(topology=topology),
            )
            edges = set(genome.visibility_graph.edges())
            expected = (
                set(zip(node_ids, node_ids[1:]))
                if topology == "chain"
                else set(zip(node_ids, node_ids[1:] + node_ids[:1]))
                if topology == "cycle"
                else {
                    (source, target)
                    for source in node_ids
                    for target in node_ids
                    if source != target
                }
            )
            assert edges == expected
            assert genome.aggregation_rules["execution_protocol"] == (
                "causal_frontier_rounds"
            )
            assert genome.schedule.execution_order == [node_ids]

    custom_edges = [
        ("worker_001", "worker_003"),
        ("worker_001", "worker_004"),
        ("worker_002", "worker_003"),
        ("worker_002", "worker_004"),
        ("worker_003", "worker_005"),
        ("worker_004", "worker_002"),
    ]
    custom = fixed_two_agent_genome(
        seed=107,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy=context_policy,
        worker_count=5,
        connectivity=AgentConnectivityConfig(
            topology="custom",
            edges=custom_edges,
        ),
    )
    assert set(custom.visibility_graph.edges()) == set(custom_edges)


def test_v10f_staged_matrix_has_three_replicas_per_arm() -> None:
    config_dir = Path(__file__).parents[1] / "configs" / "diagnostics"
    paths = sorted(config_dir.glob("*v10f_causal_frontier*.toml"))
    assert len(paths) == 36
    arms: dict[tuple[int, str], set[int]] = {}
    for path in paths:
        bundle = load_two_agent_config(path)
        config = bundle.config
        arm = (config.worker_count, config.connectivity.topology)
        arms.setdefault(arm, set()).add(config.seed)
        assert config.context_policy == "causal_frontier_multiparent_v10f_v1"
        assert config.execution.protocol == "causal_frontier_rounds"
        assert config.worker.structured_output_policy == (
            "graph_coloring_v10f_causal_frontier_merge_v1"
        )
        assert config.execution.transitive_visibility is True
        assert config.worker.concurrency_limit == config.worker_count
        assert config.execution.worker_concurrency_limit == config.worker_count
        assert config.execution.genome_concurrency_limit == config.worker_count
    assert set(arms) == {
        (worker_count, topology)
        for worker_count in range(2, 6)
        for topology in ("chain", "cycle", "fully_connected")
    }
    assert all(seeds == {20260724, 20260725, 20260726} for seeds in arms.values())


def test_v10f_chain_degenerates_to_v10d_order_with_pass_through() -> None:
    worker_count = 5
    problem = GraphColoringProblem(
        problem_id="v10f_chain_fake",
        nodes=["node_a", "node_b"],
        edges=[("node_a", "node_b")],
        color_count=3,
        max_steps=worker_count,
        generator_seed=108,
    )
    genome = fixed_two_agent_genome(
        seed=108,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy="causal_frontier_multiparent_v10f_v1",
        worker_count=worker_count,
        connectivity=AgentConnectivityConfig(topology="chain"),
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10f-chain",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=worker_count,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy=(
            "graph_coloring_v10f_causal_frontier_merge_v1"
        ),
        seed=108,
    )
    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=lambda _prompt: "not-json",
        completion_mode="fake",
        run_id="v10f_chain_fake",
        max_rounds=worker_count,
        execution_protocol="causal_frontier_rounds",
        transitive_visibility=True,
        continue_after_verified=True,
        no_change_retry_limit=1,
        same_parent_stall_exhaustion_limit=4,
        terminate_on_stalled_parents=False,
        restart_equal_conflict_min_hamming_distance=1,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION
        ),
        worker_concurrency_limit=worker_count,
    )
    started = [
        event.payload["node_id"]
        for event in trace.events
        if event.event_type == "worker_call_started"
        and "proposal_retry_index" not in event.payload
    ]
    assert started == [
        "worker_001",
        "worker_002",
        "worker_003",
        "worker_004",
        "worker_005",
    ]
    routed = [
        event.payload
        for event in trace.events
        if event.event_type == "causal_frontier_packet_routed"
    ]
    assert len(routed) == worker_count - 1
    assert all(packet["pass_through"] is True for packet in routed)
    assert all(packet["record_id"] is None for packet in routed)
    assert trace.termination_reason == "causal_frontier_exhausted"


def test_v10f_fully_connected_preserves_unread_branches_for_merge() -> None:
    worker_count = 5
    problem = GraphColoringProblem(
        problem_id="v10f_fully_connected_fake",
        nodes=["node_a", "node_b", "node_c", "node_d"],
        edges=[
            ("node_a", "node_b"),
            ("node_b", "node_c"),
            ("node_c", "node_d"),
        ],
        color_count=3,
        max_steps=3,
        generator_seed=109,
    )
    genome = fixed_two_agent_genome(
        seed=109,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy="causal_frontier_multiparent_v10f_v1",
        worker_count=worker_count,
        connectivity=AgentConnectivityConfig(topology="fully_connected"),
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10f-fully-connected",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=worker_count,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy=(
            "graph_coloring_v10f_causal_frontier_merge_v1"
        ),
        seed=109,
    )

    moves_by_worker = {
        "worker_002": [("v1", 1), ("v4", 1)],
        "worker_003": [("v2", 1), ("v4", 1)],
        "worker_004": [("v1", 1), ("v3", 1)],
        "worker_005": [("v1", 1), ("v3", 2)],
    }

    def completion(prompt: str) -> str:
        node_match = re.search(r"^Node ID: (.+)$", prompt, re.MULTILINE)
        step_match = re.search(r"^Step: (\d+)$", prompt, re.MULTILINE)
        assert node_match and step_match
        node_id = node_match.group(1)
        step = int(step_match.group(1))
        if step == 0:
            return json.dumps(
                {
                    "work_log": "Created the causal-frontier seed.",
                    "message_to_agents": "Explore distinct repairs.",
                    "colors": {"v1": 0, "v2": 0, "v3": 0, "v4": 0},
                }
            )
        if step < 5:
            return json.dumps(
                {
                    "work_log": f"Produced an independent branch from {node_id}.",
                    "message_to_agents": "Merge compatible branch changes.",
                    "moves": [
                        {"node": node, "new_color": color}
                        for node, color in moves_by_worker[node_id]
                    ],
                }
            )
        return "not-json"

    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id="v10f_fully_connected_fake",
        max_rounds=3,
        execution_protocol="causal_frontier_rounds",
        transitive_visibility=True,
        continue_after_verified=True,
        no_change_retry_limit=1,
        same_parent_stall_exhaustion_limit=4,
        terminate_on_stalled_parents=False,
        restart_equal_conflict_min_hamming_distance=1,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_12_VERSION
        ),
        worker_concurrency_limit=worker_count,
    )
    wave_starts = [
        event.payload
        for event in trace.events
        if event.event_type == "causal_frontier_wave_started"
    ]
    assert wave_starts[0]["active_node_ids"] == ["worker_001"]
    assert wave_starts[1]["active_node_ids"] == [
        "worker_002",
        "worker_003",
        "worker_004",
        "worker_005",
    ]
    assert wave_starts[2]["active_node_ids"] == genome.node_ids

    node_five_context = next(
        event.payload
        for event in trace.events
        if event.event_type == "causal_frontier_context_selected"
        and event.payload["wave"] == 2
        and event.payload["node_id"] == "worker_005"
    )
    selected_ids = {
        node_five_context["selected_primary_record_id"],
        *node_five_context["selected_alternative_record_ids"],
    }
    records_by_id = {record.record_id: record for record in trace.records}
    assert {
        records_by_id[record_id].creator_node_id
        for record_id in selected_ids
        if record_id is not None
    } == {
        "worker_002",
        "worker_003",
        "worker_004",
        "worker_005",
    }
    assert len(selected_ids) == 4


def test_v10e_solo_baseline_uses_minimal_complete_coloring_contract() -> None:
    problem = GraphColoringProblem(
        problem_id="v10e_solo_fake",
        nodes=["node_a", "node_b"],
        edges=[("node_a", "node_b")],
        color_count=3,
        max_steps=1,
        generator_seed=106,
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10e-solo",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=1,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy=(
            "graph_coloring_v10e_sequential_single_action_v1"
        ),
        seed=106,
    )

    def completion(prompt: str) -> str:
        assert "Current proposal mode: INITIAL_COMPLETE_COLORING" in prompt
        assert "exactly one top-level key: colors" in prompt
        nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
        assert nodes_match
        aliases = json.loads(nodes_match.group(1))
        return json.dumps({"colors": {aliases[0]: 0, aliases[1]: 1}})

    result = run_solo_baseline(
        problem=problem,
        manifest=manifest,
        token_budget=20_000,
        completion_fn=completion,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_11_VERSION
        ),
    )
    assert result.final_correct is True
    assert result.attempts == 1


def test_v10a_fake_run_uses_global_best_and_rejects_seen_coloring() -> None:
    problem = GraphColoringProblem(
        problem_id="v10_fake",
        nodes=["node_a", "node_b"],
        edges=[("node_a", "node_b")],
        color_count=3,
        max_steps=2,
        generator_seed=102,
    )
    genome = fixed_two_agent_genome(
        seed=102,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy="global_best_valid_proposal_v10a_novel_moves_v1",
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=2,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy="graph_coloring_v10a_global_best_moves_v1",
        seed=102,
    )

    def completion(prompt: str) -> str:
        nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
        assert nodes_match
        aliases = json.loads(nodes_match.group(1))
        if "Current proposal mode: PARENTED_MOVES" in prompt:
            return json.dumps(
                {
                    "work_log": "Changed v2 and checked its edge.",
                    "message_to_agents": "Inspect the edge incident to v2.",
                    "moves": [{"node": aliases[1], "new_color": 1}],
                }
            )
        return json.dumps(
            {
                "work_log": "Built a complete initial assignment.",
                "message_to_agents": "Inspect the initial conflict.",
                "colors": {alias: 0 for alias in aliases},
            }
        )

    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id="v10_fake",
        max_rounds=2,
        continue_after_verified=True,
        no_change_retry_limit=1,
        same_parent_stall_exhaustion_limit=2,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_8_VERSION
        ),
        worker_concurrency_limit=2,
    )
    selected = [
        event
        for event in trace.events
        if event.event_type == "global_best_parent_selected"
        and event.payload["round"] == 1
    ]
    assert len(selected) == 2
    assert len({event.payload["selected_record_id"] for event in selected}) == 1
    assert any(
        event.event_type == "proposal_rejected_before_publish"
        and event.payload["status"] == "REJECTED_ALREADY_SEEN"
        for event in trace.events
    )


def test_v10c_fake_run_reaches_full_restart_then_suppresses_stall() -> None:
    problem = GraphColoringProblem(
        problem_id="v10c_fake",
        nodes=["node_a", "node_b", "node_c"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        max_steps=6,
        generator_seed=103,
    )
    genome = fixed_two_agent_genome(
        seed=103,
        prompt_version=DEFAULT_PROMPT_VERSION,
        context_policy="global_best_valid_proposal_v10c_hybrid_escalation_v1",
    )
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="fake:v10c",
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=2,
        prompt_version=DEFAULT_PROMPT_VERSION,
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        structured_output_policy="graph_coloring_v10c_hybrid_escalation_v1",
        seed=103,
    )

    def completion(prompt: str) -> str:
        nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
        node_match = re.search(r"^Node ID: (.+)$", prompt, re.MULTILINE)
        assert nodes_match and node_match
        aliases = json.loads(nodes_match.group(1))
        if "Current proposal mode: PARENTED_MOVES" in prompt:
            moves = [
                {"node": aliases[1], "new_color": 0},
                {"node": aliases[0], "new_color": 2},
            ]
            if node_match.group(1) == "worker_001" and (
                "Search stage: expanded_sparse" not in prompt
            ):
                moves = moves[:1]
            return json.dumps(
                {
                    "work_log": "Applied a bounded but worsening move set.",
                    "message_to_agents": "Inspect the deterministic rejection.",
                    "moves": moves,
                }
            )
        colors = {
            aliases[0]: 0,
            aliases[1]: 1,
            aliases[2]: 0,
        }
        if "Search stage: full_restart" in prompt:
            colors[aliases[0]] = 2
        return json.dumps(
            {
                "work_log": "Returned a complete coloring for this stage.",
                "message_to_agents": "Inspect the complete assignment.",
                "colors": colors,
            }
        )

    trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id="v10c_fake",
        max_rounds=6,
        continue_after_verified=True,
        no_change_retry_limit=1,
        same_parent_stall_exhaustion_limit=4,
        restart_equal_conflict_min_hamming_distance=2,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION
        ),
        worker_concurrency_limit=2,
    )
    stages = {
        event.payload["search_stage"]
        for event in trace.events
        if event.event_type == "search_stage_selected"
    }
    assert {
        "sparse_primary",
        "alternate_conflict_endpoint",
        "expanded_sparse",
        "full_restart",
    }.issubset(stages)
    assert any(
        event.event_type == "proposal_rejected_before_publish"
        and event.payload["status"]
        == "REJECTED_RESTART_INSUFFICIENT_DISTANCE"
        for event in trace.events
    )
    assert trace.termination_reason == "stalled_parents"
    assert sum(
        event.event_type == "worker_call_suppressed_stall"
        for event in trace.events
    ) == 2

    no_stall_trace = run_synchronous_problem(
        genome=genome,
        problem=problem,
        manifest=manifest,
        completion_fn=completion,
        completion_mode="fake",
        run_id="v10c_fake_no_stall",
        max_rounds=6,
        continue_after_verified=True,
        no_change_retry_limit=1,
        same_parent_stall_exhaustion_limit=4,
        terminate_on_stalled_parents=False,
        restart_equal_conflict_min_hamming_distance=2,
        graph_coloring_task_prompt_version=(
            GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_10_VERSION
        ),
        worker_concurrency_limit=2,
    )
    assert (
        no_stall_trace.termination_reason
        == "max_rounds_exhausted_after_verified"
    )
    assert not any(
        event.event_type == "worker_call_suppressed_stall"
        for event in no_stall_trace.events
    )
    configured = next(
        event
        for event in no_stall_trace.events
        if event.event_type == "context_selection_configured"
    )
    assert configured.payload["terminate_on_stalled_parents"] is False
