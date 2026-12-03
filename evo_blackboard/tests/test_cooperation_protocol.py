"""Synthetic unit fixtures only: no provider, downloaded data, or study run."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.agents.schema_translation import build_response_format
from evo_blackboard.benchmarks.cooperation import evaluate_proposal, final_exact, parse_proposal, proposal_schema
from evo_blackboard.evolution.cooperation import BlindPopulation, mutate_institution, next_population, static_institution
from evo_blackboard.experiments.cooperation_data import arc_partition_ids, assert_disjoint, digest, load_partition
from evo_blackboard.experiments.cooperation_study import calibration_decision, load_config, study_plan
from evo_blackboard.genomes.contracts import BlackboardRecord, EvidenceStatus
from evo_blackboard.genomes.cooperation import CooperationConfig, Institution, PublicProblem, SealedProblem
from evo_blackboard.orchestration.cooperation import institution_store, run_episode, visible_board
from evo_blackboard.verification.arc_program import execute_arc_program
from evo_blackboard.metrics.cooperation import specialization_bits, edge_recurrence


def configuration(**updates) -> CooperationConfig:
    payload = dict(condition_id="unit_test", family="arc_agi_1", seed=17,
        output_dir="artifacts", token_budget=12000, min_completion_tokens=16,
        bootstrap_samples=100,
        worker=dict(backend="api", model_tag="unit_fixture", seed=17,
            endpoint="https://openrouter.ai/api/v1/chat/completions", api_key_env="OPENROUTER_API_KEY",
            num_predict=300, concurrency_limit=2, reasoning_effort="medium"),
        dataset=dict(seed=71, calibration_count=2, evolution_count=2, validation_count=2,
            final_count=2, calibration_attempts=2),
        search=dict(population=3, survivors=1, generations=2, tasks_per_generation=2, replicates=2))
    payload.update(updates)
    return CooperationConfig.model_validate(payload)


def arc_problem() -> PublicProblem:
    return PublicProblem(problem_id="synthetic", family="arc_agi_1", payload={
        "train": [{"input": [[1, 2]], "output": [[2, 1]]}], "test_inputs": [[[3, 4]], [[5, 6]]]})


def graph_problem() -> PublicProblem:
    return PublicProblem(problem_id="triangle", family="graph_coloring",
        payload={"nodes": ["a", "b", "c"], "edges": [["a", "b"], ["b", "c"], ["c", "a"]], "color_count": 3})


def test_configs_are_inert_and_provider_conditions_are_separate(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "configs/cooperation"
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: pytest.fail("network contacted"))
    configs = [load_config(root / name) for name in (
        "graph_gemma4b_v1.toml", "graph_gemma12b_v1.toml", "arc_luna_v1.toml")]
    assert len({c.condition_id for c in configs}) == 3
    assert len({c.output_dir for c in configs}) == 3
    for config in configs:
        plan = study_plan(config)
        assert "not started" in plan["execution"]
        assert plan["total_token_upper_bound"] > 0
    assert configs[-1].worker.reasoning_effort == "medium"
    assert configs[0].dataset.seed == configs[1].dataset.seed
    assert configs[0].seed != configs[1].seed


@pytest.mark.parametrize("updates", [
    {"endpoint": "https://api.openai.com/v1/chat/completions"},
    {"api_key_env": "OPENAI_API_KEY"},
    {"endpoint": "http://openrouter.ai/api/v1/chat/completions"},
    {"endpoint": "https://secret@openrouter.ai/api/v1/chat/completions"},
    {"max_call_attempts": 2},
])
def test_direct_openai_or_mutable_retry_condition_is_rejected(updates):
    payload = configuration().model_dump()
    payload["worker"].update(updates)
    with pytest.raises(ValidationError):
        CooperationConfig.model_validate(payload)


def test_static_schema_does_not_contain_test_targets_and_translates():
    public = arc_problem()
    schema = proposal_schema(public)
    build_response_format(schema)
    build_response_format(proposal_schema(graph_problem()))
    assert "test_output" not in json.dumps(schema)
    with pytest.raises(ValidationError):
        PublicProblem(problem_id="bad", family="arc_agi_1", payload={**public.payload, "answers": [[[8]]]})


@pytest.mark.parametrize("program,grid,expected", [
    ([], [[1, 2]], [[1, 2]]),
    ([{"op": "rotate", "args": [1]}], [[1, 2], [3, 4]], [[3, 1], [4, 2]]),
    ([{"op": "flip", "args": [1]}], [[1, 2]], [[2, 1]]),
    ([{"op": "transpose", "args": []}], [[1, 2]], [[1], [2]]),
    ([{"op": "crop", "args": [0]}], [[0, 0, 0], [0, 2, 0]], [[2]]),
    ([{"op": "component", "args": [0, 0]}], [[1, 0, 2], [1, 0, 0]], [[1], [1]]),
    ([{"op": "component", "args": [0, 1]}], [[1, 0, 2], [1, 0, 0]], [[2]]),
    ([{"op": "scale", "args": [2, 2]}], [[1, 2]], [[1, 1, 2, 2], [1, 1, 2, 2]]),
    ([{"op": "tile", "args": [1, 2]}], [[1, 2]], [[1, 2, 1, 2]]),
    ([{"op": "translate", "args": [0, 1, 0]}], [[1, 2]], [[0, 1]]),
    ([{"op": "fill_holes", "args": [0, 2]}], [[1, 1, 1], [1, 0, 1], [1, 1, 1]], [[1, 1, 1], [1, 2, 1], [1, 1, 1]]),
    ([{"op": "mirror", "args": [1]}], [[1, 2]], [[1, 2, 2, 1]]),
])
def test_arc_program_executes_rules_deterministically(program, grid, expected):
    original = json.loads(json.dumps(grid))
    assert execute_arc_program(program, grid, seed=7) == expected
    assert execute_arc_program(program, grid, seed=19) == expected
    assert grid == original


@pytest.mark.parametrize("program", [
    [{"op": "python", "args": []}],
    [{"op": "lookup", "args": []}],
    [{"op": "rotate", "args": [True]}],
    [{"op": "scale", "args": [100, 100]}],
    [{"op": "rotate", "args": [1], "code": "anything"}],
    [{"op": "transpose", "args": []}] * 9,
])
def test_arc_program_rejects_execution_and_resource_escape(program):
    with pytest.raises(ValueError):
        execute_arc_program(program, [[1]], seed=1)


def test_arc_rule_evidence_cannot_be_manufactured_by_copying_demo_grids():
    public = arc_problem()
    direct = evaluate_proposal(public, {"kind": "grids", "outputs": [[[2, 1]], [[2, 1]]]}, seed=1)
    assert direct.valid and direct.score is None and not direct.public_pass
    program = {"kind": "program", "program": [{"op": "flip", "args": [1]}]}
    result = evaluate_proposal(public, program, seed=1)
    assert result.public_pass and result.output == [[[4, 3]], [[6, 5]]]
    wrong_seal = SealedProblem(public=public, answers=[[[9]], [[9]]],
                              partition="final", source_fingerprint="fixture")
    assert not final_exact(wrong_seal, result.output, seed=1)
    assert result.feedback["evidence_scope"] == "examples_only_test_unverified"


def test_all_arc_sibling_tests_must_be_correct():
    seal = SealedProblem(public=arc_problem(), answers=[[[4, 3]], [[6, 5]]],
                         partition="final", source_fingerprint="fixture")
    assert not final_exact(seal, [[[4, 3]], [[0]]], seed=1)
    assert final_exact(seal, [[[4, 3]], [[6, 5]]], seed=1)


def test_final_verifier_independently_rejects_python_bool_equality():
    public = PublicProblem(problem_id="boolean", family="arc_agi_1", payload={
        "train": [{"input": [[1]], "output": [[1]]}], "test_inputs": [[[1]]]})
    seal = SealedProblem(public=public, answers=[[[1]]], partition="final", source_fingerprint="fixture")
    assert not final_exact(seal, [[[True]]], seed=1)
    assert not final_exact(seal, [[[1.0]]], seed=1)


def test_graph_patch_applies_only_declared_nodes_and_checks_complete_result():
    graph = graph_problem()
    result = evaluate_proposal(graph, {"kind": "patch", "moves": [{"node": 2, "color": 2}]},
                               parent_output=[0, 1, 1], seed=9)
    assert result.valid and result.public_pass and result.output == [0, 1, 2]
    assert not evaluate_proposal(graph, {"kind": "patch", "moves": [{"node": 0, "color": 0}]}, seed=9).valid


def add_proposal(store, record_id, slot, score=0.5, valid=True):
    record = BlackboardRecord(record_id=record_id, creator_node_id=f"worker_{slot:03d}",
        artifact_type="proposal", content={"action": {"kind": "colors", "colors": [0, 1, 1]},
        "evaluation": {"valid": valid, "score": score, "public_pass": score == 1,
                       "output": [0, 1, 1]}}, evidence_status=EvidenceStatus.DRAFT, timestamp=float(slot))
    store.add_record(record)
    store.transition(record_id, EvidenceStatus.FORMAT_VALID if valid else EvidenceStatus.REJECTED)


def test_visibility_read_gates_permissions_and_channel_ablation():
    institution = Institution(workers=3, edges=[(0, 1), (1, 2)], order=[0, 1, 2])
    store = institution_store(institution, seed=1)
    add_proposal(store, "p0", 0)
    assert "p0" in visible_board(store, institution, slot=1, round_index=1, mode="cooperative")[1]
    assert not visible_board(store, institution, slot=2, round_index=1, mode="cooperative")[1]
    assert not visible_board(store, institution, slot=1, round_index=0, mode="cooperative")[1]
    assert not visible_board(store, institution, slot=1, round_index=1, mode="no_peer")[1]
    assert not visible_board(store, institution, slot=0, round_index=1, mode="independent")[1]
    gated = Institution.model_validate({**institution.model_dump(), "peer_gate": "public_pass"})
    assert not visible_board(store, gated, slot=1, round_index=1, mode="cooperative")[1]
    assert "p0" in visible_board(store, gated, slot=0, round_index=1, mode="no_peer")[1]


def test_genome_trace_preserves_actual_schedule_and_note_write_permissions():
    institution = Institution(workers=2, edges=[(0, 1)], order=[1, 0], write_notes=False)
    store = institution_store(institution, seed=1)
    assert store.genome.schedule.execution_order == [["worker_001", "worker_000"]]
    assert store.genome.fixed_node_count
    with pytest.raises(PermissionError):
        store.add_record(BlackboardRecord(record_id="n", creator_node_id="worker_000",
            artifact_type="coordination_intent", content={"note": "hello"},
            evidence_status=EvidenceStatus.DRAFT, timestamp=0))


def test_specialization_and_recurrence_describe_known_structures():
    assert specialization_bits({"a": {"x": 4}, "b": {"y": 4}}) == 1.0
    assert specialization_bits({"a": {"x": 2, "y": 2}, "b": {"x": 2, "y": 2}}) == 0.0
    pairs = edge_recurrence([{"edges": [(0, 1)]}, {"edges": [(0, 1), (1, 0)]}])["pairs"]
    assert pairs[0]["edge_jaccard"] == 0.5


def test_constructor_boundaries_and_random_parent_control_ignore_scores():
    genomes = [static_institution(name, workers=3, seed=2) for name in ("ring", "chain", "star")]
    blind = BlindPopulation(genomes=genomes, ranks=[0, 1, 2])
    with pytest.raises(ValidationError):
        BlindPopulation(**blind.model_dump(), scores=[1, 0, 0])
    with pytest.raises(ValidationError):
        BlindPopulation(genomes=genomes, ranks=[0, 0, 1])
    for seed in range(40):
        child = mutate_institution(genomes[0], seed=seed, scope="topology")
        assert {k: v for k, v in child.model_dump().items() if k != "edges"} == {
            k: v for k, v in genomes[0].model_dump().items() if k != "edges"}
    a = next_population(blind, seed=8, survivors=1, scope="full", random_parents=True)
    b = next_population(BlindPopulation(genomes=genomes, ranks=[2, 0, 1]), seed=8,
                        survivors=1, scope="full", random_parents=True)
    assert a == b
    assert next_population(blind, seed=8, survivors=1, scope="full")[0] == genomes[0]


def test_arc_splits_group_siblings_and_do_not_open_other_partition(tmp_path, monkeypatch):
    cfg = configuration()
    directory = tmp_path / "data/arc_agi_1/training"
    directory.mkdir(parents=True)
    for i in range(10):
        (directory / f"task{i:03d}.json").write_text(json.dumps({
            "train": [{"input": [[i]], "output": [[i]]}],
            "test": [{"input": [[i]], "output": [[i]]}, {"input": [[i, i]], "output": [[i, i]]}]}))
    ids = arc_partition_ids(cfg, root=tmp_path)
    assert len({name for group in ids.values() for name in group}) == 8
    original = Path.read_text

    def guarded_read(path, *args, **kwargs):
        assert path.stem in ids["evolution"], "a sealed partition was read"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    problems = load_partition(cfg, "evolution", root=tmp_path, arc_ids=ids)
    assert len(problems) == 2
    assert all(len(p.public.payload["test_inputs"]) == 2 for p in problems)
    with pytest.raises(ValueError, match="leaks"):
        assert_disjoint([problems, problems])


def test_calibration_refuses_floor_ceiling_and_incomplete_attempts():
    cfg = configuration()
    rows = [{"problem_id": task, "level": 0, "calls": 1, "invalid_calls": 0, "exact": exact}
            for task in ("a", "b") for exact in (True, False)]
    assert calibration_decision(cfg, rows)["passed"]
    assert not calibration_decision(cfg, [{**r, "exact": False} for r in rows])["passed"]
    assert not calibration_decision(cfg, [{**r, "exact": True} for r in rows])["passed"]
    with pytest.raises(ValueError, match="incomplete"):
        calibration_decision(cfg, rows[:-1])


class ScriptedClient:
    """Replies depend only on the prompt, so thread scheduling cannot change them."""

    def complete_response(self, prompt, **kwargs):
        payload = json.loads(prompt.splitlines()[-1])
        parents = [r for r in payload["board"] if r["artifact_type"] == "proposal"
                   and r["evidence_status"] == "FORMAT_VALID" and r["creator"] != payload["worker"]]
        action = {"kind": "program", "program": [{"op": "flip", "args": [1]}]}
        text = json.dumps({"parents": [parents[-1]["record_id"]] if parents else [], "note": "", "action": action})
        return CompletionResponse(text=text, prompt_tokens=len(prompt.encode()) // 3,
            completion_tokens=min(90, kwargs["num_predict"]), token_count_source="provider",
            provider_token_usage={"reasoning_tokens": 50, "api_attempts": 1})


def test_episode_has_token_cap_complete_trace_and_no_test_answer(tmp_path):
    cfg = configuration()
    society = static_institution("fully_connected", workers=2, seed=3)
    public = arc_problem()
    result = run_episode(public, society, cfg, client=ScriptedClient(), seed=8,
                         trace_path=tmp_path / "episode.jsonl")
    assert 0 < result.tokens <= cfg.token_budget
    assert result.invalid_calls == 0 and result.output == [[[4, 3]], [[6, 5]]]
    events = [json.loads(line) for line in (tmp_path / "episode.jsonl").read_text().splitlines()]
    starts = [e for e in events if e["event"] == "call_started"]
    completed = [e for e in events if e["event"] == "call_completed"]
    assert len(starts) == len(completed) == result.calls
    assert sum(e["response"]["prompt_tokens"] + e["response"]["completion_tokens"] for e in completed) == result.tokens
    assert all("test_output" not in e["prompt"] and "answers" not in e["prompt"] for e in starts)
    assert all(not e["visible_ids"] for e in starts if e["round_index"] == 0)
    assert not any(e.get("transition", {}).get("payload", {}).get("to") == "VERIFIED_CERTIFIED" for e in events)
    assert events[-1]["event"] == "episode_committed"
    with pytest.raises(FileExistsError):
        run_episode(public, society, cfg, client=ScriptedClient(), seed=8, trace_path=tmp_path / "episode.jsonl")


def test_reconstruction_and_no_peer_intervention(tmp_path):
    cfg = configuration()
    society = static_institution("fully_connected", workers=2, seed=3)
    results = [run_episode(arc_problem(), society, cfg, client=ScriptedClient(), seed=8,
                trace_path=tmp_path / f"episode{i}.jsonl") for i in range(2)]
    assert results[0].output == results[1].output and results[0].tokens == results[1].tokens
    def calls(path):
        return [(e["seed"], e["prompt"], e["max_completion"])
                for e in map(json.loads, path.read_text().splitlines()) if e["event"] == "call_started"]
    assert calls(tmp_path / "episode0.jsonl") == calls(tmp_path / "episode1.jsonl")
    assert results[0].metrics["cross_worker_parent_uses"] > 0
    removed = run_episode(arc_problem(), society, cfg, client=ScriptedClient(), seed=8,
                         trace_path=tmp_path / "removed.jsonl", mode="no_peer")
    assert removed.metrics["cross_worker_parent_uses"] == 0


@pytest.mark.parametrize("bad_usage", ["estimated", "retry", "overrun", "empty"])
def test_episode_fails_closed_on_unaccounted_usage(tmp_path, bad_usage):
    class BadClient:
        def complete_response(self, prompt, **kwargs):
            response = ScriptedClient().complete_response(prompt, **kwargs)
            fields = vars(response).copy()
            if bad_usage == "estimated":
                fields["token_count_source"] = "estimated"
            elif bad_usage == "retry":
                fields["provider_token_usage"] = {"api_attempts": 2}
            elif bad_usage == "overrun":
                fields["completion_tokens"] = kwargs["num_predict"] + 1
            else:
                fields["prompt_tokens"] = fields["completion_tokens"] = 0
            return CompletionResponse(**fields)
    with pytest.raises(RuntimeError, match="incomplete"):
        run_episode(arc_problem(), static_institution("solo", workers=1, seed=2), configuration(),
                    client=BadClient(), seed=8, trace_path=tmp_path / "failed.jsonl")
    assert json.loads((tmp_path / "failed.jsonl").read_text().splitlines()[-1])["event"] == "episode_aborted"


def test_invisible_or_rejected_parent_never_becomes_valid_evidence(tmp_path):
    class BadParentClient(ScriptedClient):
        def complete_response(self, prompt, **kwargs):
            response = super().complete_response(prompt, **kwargs)
            payload = json.loads(response.text)
            payload["parents"] = ["nonexistent"]
            return CompletionResponse(**{**vars(response), "text": json.dumps(payload)})
    result = run_episode(arc_problem(), static_institution("solo", workers=1, seed=2), configuration(),
        client=BadParentClient(), seed=8, trace_path=tmp_path / "invalid.jsonl")
    assert result.output is None and result.invalid_calls == result.calls
    assert result.metrics["invalid_parent_references"] == result.calls


def test_parser_rejects_literal_demo_grid_as_program_and_bool_color():
    with pytest.raises(ValueError):
        parse_proposal(arc_problem(), json.dumps({"parents": [], "note": "", "action": {
            "kind": "program", "program": [{"op": "grid", "args": [[1]]}]}}))
    with pytest.raises(ValueError):
        parse_proposal(graph_problem(), json.dumps({"parents": [], "note": "", "action": {
            "kind": "colors", "colors": [True, 1, 2]}}))
