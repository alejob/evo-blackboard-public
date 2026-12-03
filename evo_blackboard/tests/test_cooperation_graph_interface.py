"""Regression checks for the separately frozen graph v1.1 interface."""
import json
from pathlib import Path

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.benchmarks.cooperation import evaluate_proposal
from evo_blackboard.evolution.cooperation import static_institution
from evo_blackboard.experiments.cooperation_data import assert_disjoint, load_partition
from evo_blackboard.experiments.cooperation_study import calibration_decision, load_config
from evo_blackboard.orchestration.cooperation import compact_graph_payload, prompt_template, run_episode
from evo_blackboard.tests.test_cooperation_protocol import graph_problem


def config():
    return load_config(Path(__file__).resolve().parents[1] /
                       "configs/cooperation/graph_gemma4b_v1_1.toml")


def test_display_aliases_preserve_constraints_feedback_notes_and_canonical_ids():
    problem = graph_problem()
    evaluation = evaluate_proposal(problem, {"kind": "colors", "colors": [0, 0, 1]}, seed=5)
    payload = {"problem": problem.payload, "worker": "worker_000", "board": [
        {"artifact_type": "proposal", "content": {"evaluation": evaluation.model_dump()}},
        {"artifact_type": "coordination_intent", "content": {"note": "a"}},
    ]}
    original = json.dumps(payload)
    displayed = compact_graph_payload(payload, problem)
    assert displayed["problem"]["nodes"] == ["n0", "n1", "n2"]
    assert displayed["problem"]["edges"] == [["n0", "n1"], ["n1", "n2"], ["n2", "n0"]]
    assert displayed["board"][1] == payload["board"][1]
    assert json.dumps(payload) == original
    assert evaluate_proposal(problem, {"kind": "colors", "colors": [0, 1, 2]}, seed=5).public_pass
    assert not evaluation.public_pass
    assert '"a"' not in json.dumps(displayed["board"][0]["content"]["evaluation"]["feedback"])


def test_new_gate_accepts_deterministic_task_mixture_but_not_floor_ceiling_or_errors():
    cfg = config()
    rows = [{"problem_id": str(task), "level": 6, "calls": 1, "invalid_calls": 0,
             "exact": task < 4}
            for task in range(12) for attempt in range(4)]
    assert calibration_decision(cfg, rows)["passed"]
    legacy = cfg.model_copy(update={"protocol": "cooperation_v1.0.0"})
    assert not calibration_decision(legacy, rows)["passed"]
    for updates in ({"exact": False}, {"exact": True}, {"invalid_calls": 1}):
        assert not calibration_decision(cfg, [{**r, **updates} for r in rows])["passed"]
    with pytest.raises(ValueError, match="incomplete"):
        calibration_decision(cfg, rows[:-1])


def test_compact_display_keeps_canonical_partition_names_disjoint(tmp_path):
    cfg = config()
    cfg = cfg.model_copy(update={"dataset": cfg.dataset.model_copy(update={
        "seed": 91300, "calibration_count": 2, "evolution_count": 2,
        "validation_count": 2, "final_count": 2})})
    parts = [load_partition(cfg, part, root=tmp_path, graph_nodes=8)
             for part in ("calibration", "evolution", "validation", "final")]
    assert_disjoint(parts)
    node_sets = [set(n for p in part for n in p.public.payload["nodes"]) for part in parts]
    assert all(not left & right for i, left in enumerate(node_sets) for right in node_sets[i + 1:])


def test_new_prompt_is_used_for_every_arm_and_traces_retain_canonical_problem(tmp_path):
    cfg = config()

    class GraphClient:
        def complete_response(self, prompt, **kwargs):
            assert prompt.startswith(prompt_template("graph_coloring", cfg.protocol))
            assert json.loads(prompt.splitlines()[-1])["problem"]["nodes"] == ["n0", "n1", "n2"]
            return CompletionResponse(text=json.dumps({"parents": [], "note": "",
                "action": {"kind": "colors", "colors": [0, 1, 2]}}),
                prompt_tokens=300, completion_tokens=40, token_count_source="provider", provider_token_usage={})

    for mode in ("independent", "solo", "cooperative", "no_peer"):
        result = run_episode(graph_problem(), static_institution("fully_connected", workers=2, seed=5),
            cfg, client=GraphClient(), seed=5, token_budget=5000,
            trace_path=tmp_path / f"{mode}.jsonl", mode=mode)
        assert result.calls > 0 and result.output == [0, 1, 2]
        first = json.loads(Path(result.trace_path).read_text().splitlines()[0])
        assert first["problem"]["payload"]["nodes"] == ["a", "b", "c"]
        assert first["genome"]["nodes"]["worker_000"]["system_prompt_version"] == cfg.protocol
    assert prompt_template("graph_coloring") != prompt_template("graph_coloring", cfg.protocol)


def test_new_interface_partial_episode_resume_preserves_requests_and_tokens(tmp_path):
    from evo_blackboard.experiments.checkpoint import AllocationControl, PauseRequested
    from evo_blackboard.tests.test_durable_checkpoints import session

    cfg = config()
    institution = static_institution("solo", workers=1, seed=5)

    class Client:
        def __init__(self, control=None):
            self.control = control
            self.requests = []

        def complete_response(self, prompt, **kwargs):
            self.requests.append((prompt, kwargs))
            if self.control is not None:
                self.control.request_stop("synthetic graph interruption")
            return CompletionResponse(text=json.dumps({"parents": [], "note": "",
                "action": {"kind": "colors", "colors": [0, 1, 2]}}),
                prompt_tokens=300, completion_tokens=40, token_count_source="provider", provider_token_usage={})

    baseline_client = Client()
    baseline = run_episode(graph_problem(), institution, cfg, client=baseline_client,
        seed=5, token_budget=6000, mode="solo", trace_path=tmp_path / "baseline.jsonl")
    control = AllocationControl(cfg.checkpoint)
    first, second = Client(control), Client()
    trace = tmp_path / "resumed.jsonl"
    with pytest.raises(PauseRequested):
        with session(tmp_path / "checkpoints", control=control) as saved:
            run_episode(graph_problem(), institution, cfg, client=first, seed=5,
                token_budget=6000, mode="solo", trace_path=trace, checkpoint=saved)
    with session(tmp_path / "checkpoints", resume=True) as saved:
        resumed = run_episode(graph_problem(), institution, cfg, client=second, seed=5,
            token_budget=6000, mode="solo", trace_path=trace, checkpoint=saved)
    assert first.requests + second.requests == baseline_client.requests
    assert resumed.tokens == baseline.tokens and resumed.output == baseline.output
    assert resumed.metrics["replayed_calls"] == 1
