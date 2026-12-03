"""Synthetic v1.2 parent-contract tests. No live providers or study data."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.agents.schema_translation import build_response_format, validate_instance
from evo_blackboard.benchmarks.cooperation import graph_action_schema, parse_graph_action, proposal_schema
from evo_blackboard.evolution.cooperation import static_institution
from evo_blackboard.experiments import cooperation_study as study
from evo_blackboard.experiments.checkpoint import AllocationControl, PauseRequested
from evo_blackboard.genomes.contracts import BlackboardRecord, EvidenceStatus
from evo_blackboard.orchestration.cooperation import (
    eligible_coloring_parents, institution_store, prompt_template, run_episode, visible_board,
)
from evo_blackboard.tests.test_cooperation_protocol import graph_problem
from evo_blackboard.tests.test_durable_checkpoints import session


def config():
    return study.load_config(Path(__file__).resolve().parents[1] /
                             "configs/cooperation/graph_gemma4b_v1_2.toml")


def patch(parent="p1"):
    return {"note": "", "action": {"kind": "patch", "parent": parent,
                                    "moves": [{"node": 1, "color": 2}]}}


def test_patch_has_one_visible_parent_and_normalizes_without_repair():
    schema = graph_action_schema(graph_problem(), ["p2", "p1"])
    assert schema == graph_action_schema(graph_problem(), ["p1", "p2"])
    original = patch()
    normalized = parse_graph_action(json.dumps(original), schema)
    assert normalized == {"parents": ["p1"], "note": "",
                          "action": {"kind": "patch", "moves": [{"node": 1, "color": 2}]}}
    assert original == patch()
    build_response_format(schema)  # Existing strict adapter also accepts it.


@pytest.mark.parametrize("action", [
    {"kind": "patch", "moves": [{"node": 1, "color": 2}]},
    {"kind": "patch", "parent": [], "moves": [{"node": 1, "color": 2}]},
    {"kind": "patch", "parent": ["p1", "p2"], "moves": [{"node": 1, "color": 2}]},
    {"kind": "patch", "parent": "invisible", "moves": [{"node": 1, "color": 2}]},
    {"kind": "patch", "parent": "p1", "parents": ["p2"], "moves": [{"node": 1, "color": 2}]},
    {"kind": "colors", "colors": [0, 1, 2], "parents": ["invisible"]},
    {"kind": "colors", "colors": [0, 1, 2], "parents": ["p1", "p1"]},
])
def test_invalid_or_ambiguous_parent_is_rejected_client_side(action):
    with pytest.raises(ValueError):
        parse_graph_action(json.dumps({"note": "", "action": action}),
                           graph_action_schema(graph_problem(), ["p1", "p2"]))


def test_empty_view_offers_only_complete_colors_and_no_parent_references():
    schema = graph_action_schema(graph_problem(), [])
    build_response_format(schema)
    action = {"kind": "colors", "colors": [0, 1, 2], "parents": []}
    assert parse_graph_action(json.dumps({"note": "", "action": action}), schema)["parents"] == []
    with pytest.raises(ValueError):
        parse_graph_action(json.dumps(patch()), schema)
    with pytest.raises(ValueError):
        parse_graph_action(json.dumps({"note": "", "action": {**action, "parents": ["p1"]}}), schema)
    # The historical wire contract still accepts the old parentless patch;
    # its existing runtime guard, rather than v1.2 normalization, handles it.
    validate_instance({"note": "", "parents": [], "action": {
        "kind": "patch", "moves": [{"node": 1, "color": 2}]}}, proposal_schema(graph_problem()))


def test_eligible_parents_follow_visibility_gates_without_ranking_by_score():
    society = static_institution("fully_connected", workers=2, seed=9)
    store = institution_store(society, seed=9)
    for i, status in enumerate((EvidenceStatus.FORMAT_VALID, EvidenceStatus.REJECTED,
                               EvidenceStatus.DRAFT, EvidenceStatus.INCOMPLETE)):
        store.add_record(BlackboardRecord(record_id=f"p{i}", creator_node_id="worker_000",
            artifact_type="proposal", evidence_status=status, timestamp=float(i),
            content={"evaluation": {"valid": status != EvidenceStatus.REJECTED,
                                    "public_pass": False, "score": 0.0, "output": [0, 0, 0]}}))
    store.add_record(BlackboardRecord(record_id="note", creator_node_id="worker_000",
        artifact_type="coordination_intent", evidence_status=EvidenceStatus.PLAUSIBLE,
        timestamp=5.0, content={"note": "not a coloring"}))
    society = society.model_copy(update={"history_per_worker": 4})
    def ids(slot=1, round_index=1, mode="cooperative", institution=society):
        return eligible_coloring_parents(visible_board(store, institution, slot=slot,
            round_index=round_index, mode=mode)[1])
    assert ids() == ["p0"]  # A score of zero is still a legal search parent.
    assert ids(round_index=0) == []
    assert ids(mode="independent") == []
    assert ids(mode="no_peer") == []
    assert ids(slot=0, mode="no_peer") == ["p0"]
    assert ids(institution=society.model_copy(update={"peer_gate": "public_pass"})) == []


class ActionClient:
    def __init__(self, control=None, stop_after=None, invalid=False):
        self.control, self.stop_after, self.invalid = control, stop_after, invalid
        self.requests = []
        self.lock = threading.Lock()

    def complete_response(self, prompt, **kwargs):
        payload = json.loads(prompt.splitlines()[-1])
        ids = payload["available_parent_ids"]
        proposal = (patch(ids[0]) if ids else
                    {"note": "", "action": {"kind": "colors", "colors": [0, 0, 1], "parents": []}})
        if self.invalid:
            proposal = patch("nonexistent")
        else:
            validate_instance(proposal, kwargs["response_format"])
        with self.lock:
            self.requests.append((prompt, kwargs))
            if len(self.requests) == self.stop_after:
                self.control.request_stop("synthetic parent-schema interruption")
        return CompletionResponse(text=json.dumps(proposal), prompt_tokens=700,
            completion_tokens=80, token_count_source="provider", provider_token_usage={})


@pytest.mark.parametrize("mode", ["cooperative", "solo", "independent", "no_peer"])
def test_all_arms_use_visibility_snapshot_and_log_exact_request_schema(tmp_path, mode):
    cfg = config()
    society = static_institution("fully_connected", workers=2, seed=9)
    client = ActionClient()
    result = run_episode(graph_problem(), society, cfg, client=client, seed=9,
        trace_path=tmp_path / "trace.jsonl", mode=mode, token_budget=14000)
    assert result.invalid_calls == 0 and result.calls > 2
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    starts = [e for e in events if e["event"] == "call_started"]
    for event in starts:
        payload = json.loads(event["prompt"].splitlines()[-1])
        ids = payload["available_parent_ids"]
        assert event["response_schema"] == graph_action_schema(graph_problem(), ids)
        assert set(ids) <= set(event["visible_ids"])
        assert event["prompt"].startswith(prompt_template("graph_coloring", cfg.protocol))
        if event["round_index"] == 0 or mode == "independent":
            assert ids == []
        if mode == "no_peer":
            assert all(r["creator"] == payload["worker"] for r in payload["board"])
        assert event["prompt_reservation"] >= len(event["prompt"].encode()) + len(
            json.dumps(event["response_schema"], sort_keys=True).encode())
    if mode != "independent":
        assert any(json.loads(e["prompt"].splitlines()[-1])["available_parent_ids"] for e in starts)
        assert result.output == [0, 2, 1]
    assert result.tokens == 780 * result.calls <= result.token_budget


def test_provider_ignoring_schema_is_rejected_and_all_calls_remain_accounted(tmp_path):
    result = run_episode(graph_problem(), static_institution("solo", workers=1, seed=9),
        config(), client=ActionClient(invalid=True), seed=9, trace_path=tmp_path / "invalid.jsonl",
        mode="independent", token_budget=6000, single_call=True)
    assert result.calls == result.invalid_calls == 1
    assert result.output is None and result.tokens == 780
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    assert '"nonexistent"' in next(e for e in events if e["event"] == "call_completed")["response"]["text"]


def test_parent_schema_and_blackboard_replay_survive_mid_episode_interruption(tmp_path):
    cfg = config()
    society = static_institution("fully_connected", workers=2, seed=9)
    baseline_client = ActionClient()
    baseline = run_episode(graph_problem(), society, cfg, client=baseline_client, seed=9,
        token_budget=16000, trace_path=tmp_path / "baseline.jsonl")
    control = AllocationControl(cfg.checkpoint)
    first, second = ActionClient(control, stop_after=4), ActionClient()
    trace = tmp_path / "resumed.jsonl"
    with pytest.raises(PauseRequested):
        with session(tmp_path / "checkpoints", control=control) as saved:
            run_episode(graph_problem(), society, cfg, client=first, seed=9,
                token_budget=16000, trace_path=trace, checkpoint=saved)
    with session(tmp_path / "checkpoints", resume=True) as saved:
        resumed = run_episode(graph_problem(), society, cfg, client=second, seed=9,
            token_budget=16000, trace_path=trace, checkpoint=saved)
    canonical = lambda calls: sorted(json.dumps(c, sort_keys=True) for c in calls)
    assert canonical(first.requests + second.requests) == canonical(baseline_client.requests)
    assert resumed.tokens == baseline.tokens and resumed.output == baseline.output
    assert resumed.metrics["replayed_calls"] == 4
    def transitions(path):
        return [e["transition"] for e in map(json.loads, path.read_text().splitlines()) if e["event"] == "blackboard"]
    assert transitions(trace) == transitions(tmp_path / "baseline.jsonl")
    assert any(json.loads(prompt.splitlines()[-1])["available_parent_ids"] for prompt, _ in first.requests)


def test_guard_still_stops_at_original_limit_and_identifies_failed_arm():
    with pytest.raises(RuntimeError, match=r"arm=full: 162/1617.*10.0186%"):
        study._guard_rows(config(), [{"arm": "full", "calls": 1617, "invalid_calls": 162}])
    study._guard_rows(config(), [{"arm": "full", "calls": 100, "invalid_calls": 10}])


def test_new_condition_defaults_to_inert_plan(monkeypatch, capsys):
    path = Path(__file__).resolve().parents[1] / "configs/cooperation/graph_gemma4b_v1_2.toml"
    monkeypatch.setattr("sys.argv", ["cooperation_study", "--config", str(path)])
    monkeypatch.setattr(study, "execute_phase", lambda *a, **k: pytest.fail("study executed"))
    study.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["protocol"] == "cooperation_v1.2.0"
    assert plan["execution"].startswith("not started")
