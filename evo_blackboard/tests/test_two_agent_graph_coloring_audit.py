from __future__ import annotations

import json
import re
from pathlib import Path

from evo_blackboard.experiments.two_agent_graph_coloring import (
    fixed_two_agent_genome,
    load_two_agent_config,
    run_two_agent_graph_coloring,
)
from evo_blackboard.benchmarks.graph_coloring import (
    apply_color_moves,
    derive_color_changes,
    GraphColoringProblem,
    graph_coloring_structured_output_schema,
    parse_graph_coloring_candidate,
    render_graph_coloring_prompt,
    validate_color_changes,
)
from evo_blackboard.benchmarks.prompting import (
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
    GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION,
)
from evo_blackboard.genomes.contracts import BlackboardRecord, EvidenceStatus
from evo_blackboard.metrics.tracing import read_trace, reconstruct_records
from evo_blackboard.orchestration.synchronous import (
    _format_verified_visible_record,
    _is_syntax_valid_coloring_record,
    _latest_other_proposal,
)


def _write_config(tmp_path: Path) -> Path:
    prompt_path = tmp_path / "input.txt"
    prompt_path.write_text(
        "Audit every conflict and revise the other worker's proposal.",
        encoding="utf-8",
    )
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        """
experiment_type = "graph_coloring_two_agent_audit"
seed = 42
output_dir = "unused"
input_prompt_file = "input.txt"
continue_after_verified = false
context_policy = "latest_other_proposal_with_checker_v1"

[benchmark]
family = "graph_coloring"
split_seed = 42
problem_count = 1
partition = "held_out"

[benchmark.graph_generator]
version = "test_two_agent_v1"
min_nodes = 6
max_nodes = 6
color_count = 3
cross_color_edge_probability = 0.4
ensure_chromatic_clique = true
problem_token_budget = 20000
problem_max_steps = 4

[worker]
backend = "ollama"
model_tag = "fake:test"
temperature = 0.0
top_p = 1.0
concurrency_limit = 2
endpoint = "http://localhost:11434/api/generate"
timeout = 30
num_predict = 2048
num_ctx = 8192
seed = 42

[execution]
protocol = "synchronous_rounds"
max_rounds = 4
max_tokens = 20000
transitive_visibility = false
budget_prompt_estimator = "legacy_whitespace"
genome_concurrency_limit = 1
worker_concurrency_limit = 2
seed = 42

[baseline]
baseline_type = "solo_token_matched"
token_budget = 20000
comparable = true
matching_strategy = "concrete_consumed_target"
seed = 42
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return config_path


def _solve_prompt(prompt: str) -> dict[str, int]:
    nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
    edges_match = re.search(r"^Edges: (.+)$", prompt, re.MULTILINE)
    assert nodes_match and edges_match
    nodes = json.loads(nodes_match.group(1))
    edges = [tuple(edge) for edge in json.loads(edges_match.group(1))]
    neighbors = {node: set() for node in nodes}
    for left, right in edges:
        neighbors[left].add(right)
        neighbors[right].add(left)
    order = sorted(nodes, key=lambda node: (-len(neighbors[node]), node))
    colors: dict[str, int] = {}

    def search(index: int) -> bool:
        if index == len(order):
            return True
        node = order[index]
        for color in range(3):
            if all(colors.get(neighbor) != color for neighbor in neighbors[node]):
                colors[node] = color
                if search(index + 1):
                    return True
                del colors[node]
        return False

    assert search(0)
    return {node: colors[node] for node in nodes}


def _write_noop_retry_config(tmp_path: Path) -> Path:
    config_path = _write_config(tmp_path)
    text = config_path.read_text(encoding="utf-8")
    text = text.replace(
        'context_policy = "latest_other_proposal_with_checker_v1"',
        (
            'context_policy = '
            '"latest_other_proposal_with_checker_noop_retry_v1"\n'
            "no_change_retry_limit = 2"
        ),
    )
    text = text.replace("problem_max_steps = 4", "problem_max_steps = 2")
    text = text.replace("max_rounds = 4", "max_rounds = 2")
    config_path.write_text(text, encoding="utf-8")
    return config_path


def _write_python_delta_retry_config(tmp_path: Path) -> Path:
    config_path = _write_config(tmp_path)
    text = config_path.read_text(encoding="utf-8")
    text = text.replace(
        'context_policy = "latest_other_proposal_with_checker_v1"',
        (
            'context_policy = '
            '"latest_other_proposal_with_checker_python_delta_retry_v1"\n'
            "no_change_retry_limit = 2"
        ),
    )
    text = text.replace("problem_max_steps = 4", "problem_max_steps = 2")
    text = text.replace("max_rounds = 4", "max_rounds = 2")
    config_path.write_text(text, encoding="utf-8")
    return config_path


def _write_nonworsening_retry_config(tmp_path: Path) -> Path:
    config_path = _write_config(tmp_path)
    text = config_path.read_text(encoding="utf-8")
    text = text.replace(
        'context_policy = "latest_other_proposal_with_checker_v1"',
        (
            'context_policy = '
            '"latest_other_valid_proposal_python_delta_'
            'nonworsening_retry_v1"\n'
            "no_change_retry_limit = 2"
        ),
    )
    text = text.replace("problem_max_steps = 4", "problem_max_steps = 2")
    text = text.replace("max_rounds = 4", "max_rounds = 2")
    config_path.write_text(text, encoding="utf-8")
    return config_path


def _write_v9_config(
    tmp_path: Path,
    *,
    variant: str,
    max_rounds: int,
) -> Path:
    config_path = _write_config(tmp_path)
    text = config_path.read_text(encoding="utf-8")
    if variant == "v9a":
        context_policy = (
            "latest_other_valid_proposal_"
            "v9a_typed_nonworsening_retry_v1"
        )
        structured_output_policy = "graph_coloring_v9a_full_colors_v1"
    elif variant == "v9b":
        context_policy = (
            "latest_other_valid_proposal_"
            "v9b_moves_nonworsening_retry_v1"
        )
        structured_output_policy = (
            "graph_coloring_v9b_conditional_moves_v1"
        )
    else:  # pragma: no cover - test helper contract
        raise ValueError(f"unsupported V9 variant: {variant}")
    text = text.replace(
        'context_policy = "latest_other_proposal_with_checker_v1"',
        (
            f'context_policy = "{context_policy}"\n'
            "no_change_retry_limit = 2\n"
            "same_parent_stall_exhaustion_limit = 2"
        ),
    )
    text = text.replace(
        "num_ctx = 8192",
        (
            "num_ctx = 8192\n"
            f'structured_output_policy = "{structured_output_policy}"'
        ),
    )
    text = text.replace(
        "problem_max_steps = 4",
        f"problem_max_steps = {max_rounds}",
    )
    text = text.replace(
        "max_rounds = 4",
        f"max_rounds = {max_rounds}",
    )
    config_path.write_text(text, encoding="utf-8")
    return config_path


def _fake_completion(prompt: str) -> str:
    step_match = re.search(r"^Step: (\d+)$", prompt, re.MULTILINE)
    assert step_match
    step = int(step_match.group(1))
    nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
    assert nodes_match
    nodes = json.loads(nodes_match.group(1))
    if step < 2:
        colors = {node: 0 for node in nodes}
        work_log = "Initial deliberately weak assignment; inspect its conflicts."
        message = "Please inspect this initial assignment and identify concrete conflicts."
    else:
        colors = _solve_prompt(prompt)
        work_log = "Repaired the visible proposal with deterministic degree-first backtracking."
        message = "I repaired the visible proposal; independently recheck every edge."
    return json.dumps(
        {
            "work_log": work_log,
            "message_to_agents": message,
            "colors": colors,
        }
    )


def _noop_then_change_completion(prompt: str) -> str:
    nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
    assert nodes_match
    nodes = json.loads(nodes_match.group(1))
    parent = {node: 0 for node in nodes}
    if "Deterministic proposal rejection" not in prompt:
        colors = parent
        changes: list[dict[str, int | str]] = []
        work_log = "Submitted the initial assignment or repeated the visible parent."
    else:
        colors = _solve_prompt(prompt)
        changes = [
            {
                "node": node,
                "old_color": parent[node],
                "new_color": colors[node],
            }
            for node in nodes
            if colors[node] != parent[node]
        ]
        work_log = "Changed every listed node and rechecked the resulting coloring."
    return json.dumps(
        {
            "work_log": work_log,
            "message_to_agents": "Recheck the declared changes.",
            "changes": changes,
            "colors": colors,
        }
    )


def _python_delta_noop_then_change_completion(prompt: str) -> str:
    nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
    assert nodes_match
    nodes = json.loads(nodes_match.group(1))
    colors = (
        _solve_prompt(prompt)
        if "Deterministic proposal rejection" in prompt
        else {node: 0 for node in nodes}
    )
    return json.dumps(
        {
            "work_log": (
                "Changed the conflicting nodes listed here and rechecked them."
                if "Deterministic proposal rejection" in prompt
                else "Submitted the initial assignment or repeated the parent."
            ),
            "message_to_agents": "Recheck the submitted three-key assignment.",
            "colors": colors,
        }
    )


def _worse_then_solve_completion(prompt: str) -> str:
    step_match = re.search(r"^Step: (\d+)$", prompt, re.MULTILINE)
    nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
    assert step_match and nodes_match
    step = int(step_match.group(1))
    nodes = json.loads(nodes_match.group(1))
    if "Deterministic proposal rejection" in prompt:
        colors = _solve_prompt(prompt)
        work_log = "Repaired the rejected candidate without increasing conflicts."
    elif step < 2:
        colors = {node: 0 for node in nodes}
        colors[nodes[0]] = 1
        work_log = "Initial assignment with one vertex separated from its neighbors."
    else:
        colors = {node: 0 for node in nodes}
        work_log = "Deliberately worse assignment for deterministic gate testing."
    return json.dumps(
        {
            "work_log": work_log,
            "message_to_agents": "Compare this assignment with the valid parent.",
            "colors": colors,
        }
    )


def _all_zero_v9a_completion(prompt: str) -> str:
    nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
    assert nodes_match
    nodes = json.loads(nodes_match.group(1))
    return json.dumps(
        {
            "work_log": "Submitted the same complete coloring for gate testing.",
            "message_to_agents": "Inspect the visible conflict endpoints.",
            "colors": {node: 0 for node in nodes},
        }
    )


def _v9b_move_completion(prompt: str) -> str:
    nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
    assert nodes_match
    nodes = json.loads(nodes_match.group(1))
    if "Current proposal mode: PARENTED_MOVES" in prompt:
        return json.dumps(
            {
                "work_log": f"Changed {nodes[0]} to color 1 and checked its edges.",
                "message_to_agents": f"Inspect edges incident to {nodes[0]}.",
                "moves": [{"node": nodes[0], "new_color": 1}],
            }
        )
    return json.dumps(
        {
            "work_log": "Created a complete initial coloring.",
            "message_to_agents": "Inspect the initial conflict list.",
            "colors": {node: 0 for node in nodes},
        }
    )


def _v9a_malformed_then_recover_completion(prompt: str) -> str:
    node_match = re.search(r"^Node ID: (.+)$", prompt, re.MULTILINE)
    step_match = re.search(r"^Step: (\d+)$", prompt, re.MULTILINE)
    nodes_match = re.search(r"^Nodes: (.+)$", prompt, re.MULTILINE)
    assert node_match and step_match and nodes_match
    node_id = node_match.group(1)
    step = int(step_match.group(1))
    nodes = json.loads(nodes_match.group(1))
    if node_id == "worker_001" and step == 0:
        return "MALFORMED_RAW_MUST_REMAIN_TRACE_ONLY {"
    colors = {node: 0 for node in nodes}
    if '"error_code":"MALFORMED_JSON"' in prompt:
        colors[nodes[0]] = 1
    return json.dumps(
        {
            "work_log": "Generated a fresh complete coloring after typed feedback.",
            "message_to_agents": "Inspect the changed node and its incident edges.",
            "colors": colors,
        }
    )


def test_fixed_genome_has_exactly_two_bidirectional_workers() -> None:
    genome = fixed_two_agent_genome(
        seed=7,
        prompt_version="worker_prompt_v2",
        context_policy="latest_other_proposal_with_checker_v1",
    )
    assert genome.node_ids == ["worker_001", "worker_002"]
    assert genome.fixed_node_count
    assert genome.node_count_bounds == (2, 2)
    assert genome.visibility_graph.edges() == [
        ("worker_001", "worker_002"),
        ("worker_002", "worker_001"),
    ]
    assert genome.mutation_metadata["operator"] == "none"
    assert (
        genome.aggregation_rules["worker_context_selection"]
        == "latest_other_proposal_with_checker_v1"
    )
    assert (
        genome.aggregation_rules["checker_feedback"]
        == "exact_deterministic_result_for_selected_record"
    )


def test_collaboration_prompt_requires_auditable_blackboard_message() -> None:
    problem = GraphColoringProblem(
        problem_id="message_contract",
        nodes=["node_a", "node_b", "node_c"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        generator_seed=9,
    )
    prompt = render_graph_coloring_prompt(
        problem,
        prompt_version=GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_VERSION,
        additional_instructions="Coordinate carefully.",
    )

    assert "auditable conversation with another fixed worker" in prompt
    assert "exactly three top-level keys" in prompt
    assert "`message_to_agents`, and `colors`" in prompt
    complete = json.dumps(
        {
            "work_log": "Checked both edges.",
            "message_to_agents": "Please recheck v2.",
            "colors": {"v1": 0, "v2": 1, "v3": 0},
        }
    )
    missing_message = json.dumps(
        {
            "work_log": "Checked both edges.",
            "colors": {"v1": 0, "v2": 1, "v3": 0},
        }
    )
    assert parse_graph_coloring_candidate(
        complete,
        problem,
        require_collaboration_output=True,
    ) is not None
    assert parse_graph_coloring_candidate(
        missing_message,
        problem,
        require_collaboration_output=True,
    ) is None


def test_v13_prompt_and_parser_require_structured_changes() -> None:
    problem = GraphColoringProblem(
        problem_id="change_contract",
        nodes=["node_a", "node_b", "node_c"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        generator_seed=10,
    )
    prompt = render_graph_coloring_prompt(
        problem,
        prompt_version=GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION,
        additional_instructions="Repair the parent.",
    )
    assert "must differ from the visible parent assignment" in prompt
    assert "exactly four top-level keys" in prompt
    raw = json.dumps(
        {
            "work_log": "Changed v2.",
            "message_to_agents": "Check v2.",
            "changes": [{"node": "v2", "old_color": 0, "new_color": 1}],
            "colors": {"v1": 0, "v2": 1, "v3": 0},
        }
    )
    candidate = parse_graph_coloring_candidate(
        raw,
        problem,
        require_collaboration_output=True,
        require_changes_output=True,
    )
    assert candidate is not None
    assert candidate["changes"] == [
        {"node": "node_b", "old_color": 0, "new_color": 1}
    ]
    assert validate_color_changes(
        {"node_a": 0, "node_b": 0, "node_c": 0},
        candidate["colors"],
        candidate["changes"],
    ).is_syntactically_valid


def test_change_validator_rejects_noop_and_inconsistent_delta() -> None:
    parent = {"node_a": 0, "node_b": 1}
    noop = validate_color_changes(parent, dict(parent), [])
    assert not noop.is_syntactically_valid
    inconsistent = validate_color_changes(
        parent,
        {"node_a": 2, "node_b": 1},
        [{"node": "node_a", "old_color": 1, "new_color": 2}],
    )
    assert not inconsistent.is_syntactically_valid
    assert any("old_color" in error for error in inconsistent.errors)


def test_v14_prompt_keeps_three_model_fields_and_python_derives_delta() -> None:
    problem = GraphColoringProblem(
        problem_id="python_change_contract",
        nodes=["node_c", "node_a", "node_b"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        generator_seed=11,
    )
    prompt = render_graph_coloring_prompt(
        problem,
        prompt_version=GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION,
        additional_instructions="Repair the parent.",
    )
    assert "must differ from the visible parent assignment" in prompt
    assert "exactly three top-level keys" in prompt
    assert "Python code compares `colors` with the parent" in prompt
    assert "Do not include `changes`" in prompt

    raw = json.dumps(
        {
            "work_log": "Changed v2 from 0 to 1.",
            "message_to_agents": "Check v2.",
            "colors": {"v1": 0, "v2": 1, "v3": 0},
        }
    )
    candidate = parse_graph_coloring_candidate(
        raw,
        problem,
        require_collaboration_output=True,
    )
    assert candidate is not None
    assert "changes" not in candidate
    changes = derive_color_changes(
        {"node_c": 0, "node_a": 0, "node_b": 0},
        candidate["colors"],
    )
    assert changes == [
        {"node": "node_a", "old_color": 0, "new_color": 1}
    ]
    assert validate_color_changes(
        {"node_c": 0, "node_a": 0, "node_b": 0},
        candidate["colors"],
        changes,
    ).is_syntactically_valid

    with_model_generated_changes = json.dumps(
        {
            **json.loads(raw),
            "changes": [{"node": "v2", "old_color": 0, "new_color": 1}],
        }
    )
    assert parse_graph_coloring_candidate(
        with_model_generated_changes,
        problem,
        require_collaboration_output=True,
    ) is None


def test_v15_prompt_requires_nonworsening_three_field_proposal() -> None:
    problem = GraphColoringProblem(
        problem_id="nonworsening_contract",
        nodes=["node_a", "node_b", "node_c"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        generator_seed=12,
    )
    prompt = render_graph_coloring_prompt(
        problem,
        prompt_version=GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION,
        additional_instructions="Repair without regression.",
    )
    assert "latest format-valid" in prompt
    assert "coloring proposal" in prompt
    assert "must not have more checker conflicts" in prompt
    assert "strictly worse coloring is rejected" in prompt
    assert "exactly three top-level keys" in prompt
    assert "Do not include `changes`" in prompt


def test_valid_parent_filter_skips_newer_invalid_coloring_record() -> None:
    def record(
        record_id: str,
        *,
        creator: str,
        timestamp: float,
        colors: dict[str, int] | None,
        valid: bool,
    ) -> BlackboardRecord:
        return BlackboardRecord(
            record_id=record_id,
            creator_node_id=creator,
            artifact_type="color_assignment",
            content={"colors": colors} if colors is not None else {"raw": "bad"},
            evidence_status=(
                EvidenceStatus.FORMAT_VALID if valid else EvidenceStatus.REJECTED
            ),
            timestamp=timestamp,
            problem_family="graph_coloring",
            problem_id="parent_filter",
            validation_state={
                "is_syntactically_valid": valid,
                "errors": [] if valid else ["invalid"],
            },
        )

    older_valid = record(
        "older_valid",
        creator="worker_002",
        timestamp=1.0,
        colors={"node_a": 0},
        valid=True,
    )
    newer_invalid = record(
        "newer_invalid",
        creator="worker_002",
        timestamp=2.0,
        colors=None,
        valid=False,
    )
    own_valid = record(
        "own_valid",
        creator="worker_001",
        timestamp=3.0,
        colors={"node_a": 1},
        valid=True,
    )
    records = [older_valid, newer_invalid, own_valid]
    eligible = [
        item for item in records if _is_syntax_valid_coloring_record(item)
    ]
    selected = _latest_other_proposal(eligible, node_id="worker_001")
    assert selected == [older_valid]


def test_two_agent_run_preserves_work_logs_and_closeness_audit(
    tmp_path: Path,
) -> None:
    bundle = load_two_agent_config(_write_config(tmp_path))
    output_dir = tmp_path / "run"
    summary = run_two_agent_graph_coloring(
        bundle,
        completion_mode="fake",
        completion_fn=_fake_completion,
        output_dir=output_dir,
    )

    assert summary["no_evolution"] is True
    assert summary["fixed_worker_count"] == 2
    assert summary["collective_exact_success_count"] == 1
    assert summary["input_prompt"]["exact_text"].startswith("Audit every conflict")
    audit = json.loads((output_dir / "audit.json").read_text(encoding="utf-8"))
    attempts = audit["problems"][0]["attempts"]
    assert len(attempts) == 4
    assert {attempt["node_id"] for attempt in attempts} == {
        "worker_001",
        "worker_002",
    }
    assert all(attempt["work_log"] for attempt in attempts)
    assert all(attempt["message_to_agents"] for attempt in attempts)
    assert any(attempt["conflict_count"] > 0 for attempt in attempts[:2])
    assert all(attempt["parent_record_ids"] for attempt in attempts[2:])
    assert attempts[-1]["semantic_score"] == 1.0

    trace = read_trace(summary["trace_paths"][0])
    assert trace.problem.raw_input["additional_task_instructions"] == bundle.input_prompt
    assert trace.problem.task_prompt_content_hash is not None
    assert reconstruct_records(trace) == sorted(
        trace.records,
        key=lambda record: (record.timestamp, record.record_id),
    )
    worker_records = [
        record
        for record in trace.records
        if record.creator_node_id in trace.genome.node_ids
    ]
    assert all(
        record.evidence_status == EvidenceStatus.FORMAT_VALID
        for record in worker_records[:2]
    )
    assert worker_records[-1].evidence_status == EvidenceStatus.VERIFIED_CERTIFIED
    assert worker_records[-1].content["work_log"].startswith("Repaired")
    assert worker_records[-1].content["message_to_agents"].startswith("I repaired")
    second_round_starts = [
        event
        for event in trace.events
        if event.event_type == "worker_call_started"
        and int(event.payload.get("round", -1)) == 1
    ]
    assert len(second_round_starts) == 2
    assert all(
        len(event.payload["visible_record_ids"]) == 1
        for event in second_round_starts
    )
    records_by_id = {record.record_id: record for record in worker_records}
    assert all(
        records_by_id[event.payload["visible_record_ids"][0]].creator_node_id
        != event.payload["node_id"]
        for event in second_round_starts
    )
    second_round_prompts = [
        str(event.payload["rendered_prompt"])
        for event in second_round_starts
    ]
    assert all('"message_to_agents":' in prompt for prompt in second_round_prompts)
    assert all(
        "Please inspect this initial assignment" in prompt
        for prompt in second_round_prompts
    )
    assert all("FORMAT_VALID" in prompt for prompt in second_round_prompts)
    assert all("checker_result" in prompt for prompt in second_round_prompts)
    assert all("is_semantically_correct" in prompt for prompt in second_round_prompts)
    assert all("conflicts" in prompt for prompt in second_round_prompts)
    context_events = [
        event
        for event in trace.events
        if event.event_type == "worker_context_selected"
        and int(event.payload.get("round", -1)) == 1
    ]
    assert len(context_events) == 2
    assert all(len(event.payload["selected_record_ids"]) == 1 for event in context_events)
    assert all(
        next(iter(event.payload["checker_results"].values()))[
            "is_semantically_correct"
        ]
        is False
        for event in context_events
    )
    assert all(len(record.parent_ids) <= 1 for record in worker_records)
    assert summary["baseline_results"][0]["condition_comparison"]["comparable"]


def test_noop_proposals_retry_without_publish_or_round_advance(
    tmp_path: Path,
) -> None:
    bundle = load_two_agent_config(_write_noop_retry_config(tmp_path))
    output_dir = tmp_path / "noop_run"
    summary = run_two_agent_graph_coloring(
        bundle,
        completion_mode="fake",
        completion_fn=_noop_then_change_completion,
        output_dir=output_dir,
    )

    assert (
        summary["task_prompt_version"]
        == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_3_VERSION
    )
    trace = read_trace(summary["trace_paths"][0])
    rejected = [
        event
        for event in trace.events
        if event.event_type == "proposal_rejected_before_publish"
    ]
    assert len(rejected) == 2
    assert all(event.payload["status"] == "REJECTED_NO_CHANGE" for event in rejected)
    assert all(event.payload["round"] == 1 for event in rejected)
    assert all(event.payload["published_to_blackboard"] is False for event in rejected)

    worker_records = [
        record
        for record in trace.records
        if record.creator_node_id in trace.genome.node_ids
    ]
    assert len(worker_records) == 4
    assert all(record.content["changes"] == [] for record in worker_records[:2])
    assert all(record.content["changes"] for record in worker_records[2:])
    for record in worker_records[2:]:
        parent = next(
            item for item in worker_records if item.record_id == record.parent_ids[0]
        )
        assert record.content["colors"] != parent.content["colors"]

    metrics = summary["proposal_change_metrics"][0]
    assert metrics["parented_proposal_count"] == 4
    assert metrics["rejected_no_change_count"] == 2
    assert metrics["accepted_changed_proposal_count"] == 2
    assert metrics["average_changed_node_count"] > 0
    assert trace.token_usage["calls_completed"] == 6


def test_python_delta_policy_rejects_noop_and_stores_generated_changes(
    tmp_path: Path,
) -> None:
    bundle = load_two_agent_config(_write_python_delta_retry_config(tmp_path))
    output_dir = tmp_path / "python_delta_run"
    summary = run_two_agent_graph_coloring(
        bundle,
        completion_mode="fake",
        completion_fn=_python_delta_noop_then_change_completion,
        output_dir=output_dir,
    )

    assert (
        summary["task_prompt_version"]
        == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_4_VERSION
    )
    trace = read_trace(summary["trace_paths"][0])
    configured = next(
        event
        for event in trace.events
        if event.event_type == "context_selection_configured"
    )
    assert (
        configured.payload["change_derivation"]
        == "python_parent_candidate_diff_v1"
    )
    rejected = [
        event
        for event in trace.events
        if event.event_type == "proposal_rejected_before_publish"
    ]
    assert len(rejected) == 2
    assert all(event.payload["status"] == "REJECTED_NO_CHANGE" for event in rejected)
    assert all(event.payload["round"] == 1 for event in rejected)
    assert all(event.payload["changes"] == [] for event in rejected)
    assert all(event.payload["published_to_blackboard"] is False for event in rejected)

    worker_records = [
        record
        for record in trace.records
        if record.creator_node_id in trace.genome.node_ids
    ]
    assert len(worker_records) == 4
    assert all(record.content["changes"] == [] for record in worker_records[:2])
    records_by_id = {record.record_id: record for record in worker_records}
    for record in worker_records[2:]:
        parent = records_by_id[record.parent_ids[0]]
        expected = derive_color_changes(
            parent.content["colors"],
            record.content["colors"],
        )
        assert expected
        assert record.content["changes"] == expected

    completed = [
        event
        for event in trace.events
        if event.event_type == "worker_call_completed"
    ]
    assert all(
        "changes" not in json.loads(event.payload["raw_completion"])
        for event in completed
    )
    retry_starts = [
        event
        for event in trace.events
        if event.event_type == "worker_call_started"
        and "Deterministic proposal rejection"
        in str(event.payload["rendered_prompt"])
    ]
    assert len(retry_starts) == 2
    assert all(
        "required three-key JSON" in event.payload["rendered_prompt"]
        and "Python will derive `changes`" in event.payload["rendered_prompt"]
        for event in retry_starts
    )

    metrics = summary["proposal_change_metrics"][0]
    assert metrics["parented_proposal_count"] == 4
    assert metrics["rejected_no_change_count"] == 2
    assert metrics["rejected_invalid_changes_count"] == 0
    assert metrics["accepted_changed_proposal_count"] == 2
    assert metrics["average_changed_node_count"] > 0
    assert trace.token_usage["calls_completed"] == 6


def test_v7_diagnostic_config_is_capped_at_50_rounds() -> None:
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "diagnostics"
        / (
            "graph_coloring_two_agent_audit_ollama_zopi_"
            "python_delta_retry_ctx131k_v7.toml"
        )
    )
    bundle = load_two_agent_config(config_path)
    assert bundle.config.execution.max_rounds == 50
    assert bundle.config.benchmark.graph_generator.problem_max_steps == 50


def test_nonworsening_policy_retries_worse_candidate_against_valid_parent(
    tmp_path: Path,
) -> None:
    bundle = load_two_agent_config(_write_nonworsening_retry_config(tmp_path))
    output_dir = tmp_path / "nonworsening_run"
    summary = run_two_agent_graph_coloring(
        bundle,
        completion_mode="fake",
        completion_fn=_worse_then_solve_completion,
        output_dir=output_dir,
    )

    assert (
        summary["task_prompt_version"]
        == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_5_VERSION
    )
    trace = read_trace(summary["trace_paths"][0])
    configured = next(
        event
        for event in trace.events
        if event.event_type == "context_selection_configured"
    )
    assert configured.payload["reject_worse_than_parent"] is True
    assert (
        configured.payload["parent_eligibility"]
        == "latest_other_syntax_valid_comparable_coloring_v1"
    )

    rejected = [
        event
        for event in trace.events
        if event.event_type == "proposal_rejected_before_publish"
    ]
    assert len(rejected) == 2
    assert all(
        event.payload["status"] == "REJECTED_WORSE_THAN_PARENT"
        for event in rejected
    )
    assert all(
        event.payload["candidate_conflict_count"]
        > event.payload["parent_conflict_count"]
        for event in rejected
    )
    assert all(event.payload["published_to_blackboard"] is False for event in rejected)

    worker_records = [
        record
        for record in trace.records
        if record.creator_node_id in trace.genome.node_ids
    ]
    assert len(worker_records) == 4
    records_by_id = {record.record_id: record for record in worker_records}
    verification_by_id = {
        event.payload["record_id"]: event.payload["verification_result"]
        for event in trace.events
        if event.event_type == "verification_completed"
        and isinstance(event.payload.get("record_id"), str)
    }
    for record in worker_records[2:]:
        parent = records_by_id[record.parent_ids[0]]
        assert record.content["changes"] == derive_color_changes(
            parent.content["colors"],
            record.content["colors"],
        )
        parent_conflicts = verification_by_id[parent.record_id][
            "feedback_details"
        ]["conflicts"]
        candidate_conflicts = verification_by_id[record.record_id][
            "feedback_details"
        ]["conflicts"]
        assert len(candidate_conflicts) <= len(parent_conflicts)

    round_one_context = [
        event
        for event in trace.events
        if event.event_type == "worker_context_selected"
        and event.payload["round"] == 1
    ]
    assert len(round_one_context) == 2
    assert all(
        len(event.payload["selected_record_ids"]) == 1
        and set(event.payload["selected_record_ids"]).issubset(
            event.payload["parent_eligible_record_ids"]
        )
        for event in round_one_context
    )
    retry_prompts = [
        event.payload["rendered_prompt"]
        for event in trace.events
        if event.event_type == "worker_call_started"
        and "REJECTED_WORSE_THAN_PARENT"
        in str(event.payload["rendered_prompt"])
    ]
    assert len(retry_prompts) == 2
    assert all("no more conflicts than the visible parent" in prompt for prompt in retry_prompts)

    metrics = summary["proposal_change_metrics"][0]
    assert metrics["rejected_worse_than_parent_count"] == 2
    assert metrics["rejected_no_change_count"] == 0
    assert metrics["accepted_changed_proposal_count"] == 2
    assert metrics["worsening_conflict_transition_count"] == 0
    assert metrics["improving_conflict_transition_count"] == 2
    assert trace.token_usage["calls_completed"] == 6


def test_v8_diagnostic_config_is_capped_at_50_rounds() -> None:
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "diagnostics"
        / (
            "graph_coloring_two_agent_audit_ollama_zopi_"
            "valid_parent_nonworsening_ctx131k_v8.toml"
        )
    )
    bundle = load_two_agent_config(config_path)
    assert bundle.config.execution.max_rounds == 50
    assert bundle.config.benchmark.graph_generator.problem_max_steps == 50


def test_v9_prompts_use_examples_typed_feedback_and_final_fresh_json_rule() -> None:
    problem = GraphColoringProblem(
        problem_id="v9_prompt_contract",
        nodes=["node_a", "node_b", "node_c"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        generator_seed=13,
    )
    record = BlackboardRecord(
        record_id="typed_parent",
        creator_node_id="worker_002",
        artifact_type="color_assignment",
        content={
            "work_log": "Changed node_b.",
            "message_to_agents": "Inspect node_b.",
            "colors": {"node_a": 0, "node_b": 0, "node_c": 0},
            "changes": [],
            "raw_response": "RAW_RESPONSE_MUST_NOT_LEAK",
        },
        evidence_status=EvidenceStatus.FORMAT_VALID,
        timestamp=1.0,
        problem_family="graph_coloring",
        problem_id=problem.problem_id,
        validation_state={"is_syntactically_valid": True, "errors": []},
    )
    visible = _format_verified_visible_record(
        record,
        checker_result={
            "is_semantically_correct": False,
            "score": 0.0,
            "feedback_details": {
                "conflicts": [["node_a", "node_b"]],
            },
        },
        typed_only=True,
    )
    assert "raw_response" not in visible["content"]

    feedback = {
        "error_code": "MALFORMED_JSON",
        "errors": ["malformed JSON color assignment"],
    }
    v9a_prompt = render_graph_coloring_prompt(
        problem,
        [visible],
        prompt_version=GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION,
        self_validation_feedback=feedback,
    )
    v9b_prompt = render_graph_coloring_prompt(
        problem,
        [visible],
        prompt_version=GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION,
        self_validation_feedback=feedback,
    )
    for prompt in (v9a_prompt, v9b_prompt):
        assert "Valid changed demo proposal" in prompt
        assert "Invalid no-op demo proposal" in prompt
        assert '"error_code":"MALFORMED_JSON"' in prompt
        assert "RAW_RESPONSE_MUST_NOT_LEAK" not in prompt
        assert prompt.endswith(
            "No copy text from the visible record. Generate a new JSON object."
        )
    assert "Current proposal mode: PARENTED_MOVES" in v9b_prompt
    assert "and moves" in v9b_prompt


def test_v9b_parser_and_python_move_application_contract() -> None:
    problem = GraphColoringProblem(
        problem_id="v9b_move_contract",
        nodes=["node_a", "node_b", "node_c"],
        edges=[("node_a", "node_b"), ("node_b", "node_c")],
        color_count=3,
        generator_seed=14,
    )
    raw = json.dumps(
        {
            "work_log": "Changed v2 to color 1 and checked both incident edges.",
            "message_to_agents": "Inspect both edges incident to v2.",
            "moves": [{"node": "v2", "new_color": 1}],
        }
    )
    candidate = parse_graph_coloring_candidate(
        raw,
        problem,
        require_collaboration_output=True,
        require_moves_output=True,
        strict_json_output=True,
    )
    assert candidate is not None
    assert candidate["moves"] == [{"node": "node_b", "new_color": 1}]
    colors, validation = apply_color_moves(
        {"node_a": 0, "node_b": 0, "node_c": 0},
        candidate["moves"],
        color_count=3,
    )
    assert validation.is_syntactically_valid
    assert colors == {"node_a": 0, "node_b": 1, "node_c": 0}
    assert parse_graph_coloring_candidate(
        f"prefix {raw}",
        problem,
        require_collaboration_output=True,
        require_moves_output=True,
        strict_json_output=True,
    ) is None

    full_schema = graph_coloring_structured_output_schema(
        problem,
        mode="full_colors",
    )
    moves_schema = graph_coloring_structured_output_schema(
        problem,
        mode="moves",
    )
    assert full_schema["required"] == [
        "work_log",
        "message_to_agents",
        "colors",
    ]
    assert full_schema["properties"]["colors"]["required"] == [
        "v1",
        "v2",
        "v3",
    ]
    assert moves_schema["required"] == [
        "work_log",
        "message_to_agents",
        "moves",
    ]
    assert moves_schema["properties"]["moves"]["minItems"] == 1


def test_v9a_same_parent_circuit_breaker_stops_repeated_noops(
    tmp_path: Path,
) -> None:
    bundle = load_two_agent_config(
        _write_v9_config(
            tmp_path,
            variant="v9a",
            max_rounds=5,
        )
    )
    summary = run_two_agent_graph_coloring(
        bundle,
        completion_mode="fake",
        completion_fn=_all_zero_v9a_completion,
        output_dir=tmp_path / "v9a_stall",
    )
    assert (
        summary["task_prompt_version"]
        == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_6_VERSION
    )
    trace = read_trace(summary["trace_paths"][0])
    assert trace.termination_reason == "stalled_parents"
    assert sum(
        event.event_type == "same_parent_stall_updated"
        for event in trace.events
    ) == 4
    suppressed = [
        event
        for event in trace.events
        if event.event_type == "worker_call_suppressed_stall"
    ]
    assert len(suppressed) == 2
    assert all(
        event.payload["exhaustion_count"] == 2
        and event.payload["exhaustion_limit"] == 2
        for event in suppressed
    )
    retries = [
        event.payload["rendered_prompt"]
        for event in trace.events
        if event.event_type == "worker_call_started"
        and "REQUIRED CHANGE:" in str(event.payload["rendered_prompt"])
    ]
    assert retries
    assert all(
        "No copy text from the visible record. Generate a new JSON object."
        in prompt
        for prompt in retries
    )
    metrics = summary["proposal_change_metrics"][0]
    assert metrics["proposal_retry_exhausted_count"] == 4
    assert metrics["worker_call_suppressed_stall_count"] == 2


def test_v9a_malformed_raw_is_trace_only_and_feedback_is_typed(
    tmp_path: Path,
) -> None:
    bundle = load_two_agent_config(
        _write_v9_config(
            tmp_path,
            variant="v9a",
            max_rounds=2,
        )
    )
    summary = run_two_agent_graph_coloring(
        bundle,
        completion_mode="fake",
        completion_fn=_v9a_malformed_then_recover_completion,
        output_dir=tmp_path / "v9a_typed_error",
    )
    trace = read_trace(summary["trace_paths"][0])
    malformed_events = [
        event
        for event in trace.events
        if event.event_type == "worker_call_completed"
        and event.payload.get("raw_completion")
        == "MALFORMED_RAW_MUST_REMAIN_TRACE_ONLY {"
    ]
    assert len(malformed_events) == 1
    rejected_record = next(
        record
        for record in trace.records
        if record.creator_node_id == "worker_001"
        and record.evidence_status == EvidenceStatus.REJECTED
    )
    assert rejected_record.content["validation_error_code"] == "MALFORMED_JSON"
    assert "raw_response" not in rejected_record.content
    assert (
        rejected_record.failed_attempt_metadata["raw_response"]
        == "MALFORMED_RAW_MUST_REMAIN_TRACE_ONLY {"
    )

    recovered_start = next(
        event
        for event in trace.events
        if event.event_type == "worker_call_started"
        and event.payload.get("node_id") == "worker_001"
        and event.payload.get("round") == 1
        and event.payload.get("proposal_retry_index") is None
    )
    prompt = recovered_start.payload["rendered_prompt"]
    assert '"error_code":"MALFORMED_JSON"' in prompt
    assert "MALFORMED_RAW_MUST_REMAIN_TRACE_ONLY" not in prompt
    baseline = summary["baseline_results"][0]
    assert (
        baseline["baseline_protocol_version"]
        == "solo_typed_self_correction_v2"
    )
    assert len(baseline["attempt_records"]) >= 2
    second_baseline_prompt = baseline["attempt_records"][1]["rendered_prompt"]
    assert '"error_code":"MALFORMED_JSON"' in second_baseline_prompt
    assert "MALFORMED_RAW_MUST_REMAIN_TRACE_ONLY" not in second_baseline_prompt


def test_v9b_parented_moves_are_applied_and_recorded(
    tmp_path: Path,
) -> None:
    bundle = load_two_agent_config(
        _write_v9_config(
            tmp_path,
            variant="v9b",
            max_rounds=2,
        )
    )
    summary = run_two_agent_graph_coloring(
        bundle,
        completion_mode="fake",
        completion_fn=_v9b_move_completion,
        output_dir=tmp_path / "v9b_moves",
    )
    assert (
        summary["task_prompt_version"]
        == GRAPH_COLORING_TWO_AGENT_TASK_PROMPT_V1_7_VERSION
    )
    trace = read_trace(summary["trace_paths"][0])
    worker_records = [
        record
        for record in trace.records
        if record.creator_node_id in trace.genome.node_ids
    ]
    assert len(worker_records) == 4
    parented = [record for record in worker_records if record.parent_ids]
    assert len(parented) == 2
    assert all(
        record.content["moves"]
        and record.content["changes"]
        and record.content["colors"]
        for record in parented
    )
    completed = [
        event
        for event in trace.events
        if event.event_type == "worker_call_completed"
        and event.payload.get("step") in {2, 3}
    ]
    assert all(
        event.payload["response_format"]["required"]
        == ["work_log", "message_to_agents", "moves"]
        for event in completed
    )


def test_v9_diagnostic_configs_are_defined_but_not_run() -> None:
    config_dir = Path(__file__).parents[1] / "configs" / "diagnostics"
    expected = {
        "graph_coloring_two_agent_audit_ollama_zopi_"
        "v9a_typed_full_colors_ctx131k.toml": (
            "latest_other_valid_proposal_"
            "v9a_typed_nonworsening_retry_v1",
            "graph_coloring_v9a_full_colors_v1",
        ),
        "graph_coloring_two_agent_audit_ollama_zopi_"
        "v9b_typed_moves_ctx131k.toml": (
            "latest_other_valid_proposal_"
            "v9b_moves_nonworsening_retry_v1",
            "graph_coloring_v9b_conditional_moves_v1",
        ),
    }
    for filename, (context_policy, structured_policy) in expected.items():
        bundle = load_two_agent_config(config_dir / filename)
        config = bundle.config
        assert config.context_policy == context_policy
        assert config.worker.structured_output_policy == structured_policy
        assert config.worker.num_predict == 2048
        assert config.worker.num_ctx == 131072
        assert config.no_change_retry_limit == 2
        assert config.same_parent_stall_exhaustion_limit == 2
        assert config.execution.max_rounds == 50
        assert config.benchmark.graph_generator.problem_max_steps == 50
