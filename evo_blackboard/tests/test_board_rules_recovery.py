"""Prospective ARC study: synthetic-only recovery, budgets and selection checks."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import signal
import threading
import io

import pytest

from evo_blackboard.agents.board_rules_client import SingleAttemptOpenRouter
from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.analysis.board_rules_budget import budget_report
from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.evolution.board_rules_selection import nominate
from evo_blackboard.experiments import board_rules_study as study
from evo_blackboard.experiments.board_rules import BoardRules, hand_written_board
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointError, CheckpointSession, PauseRequested, UnknownCallOutcome,
    content_hash, read_checkpoint,
)
from evo_blackboard.genomes.board_rules_study import BoardSplit, BoardStudyConfig
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from evo_blackboard.orchestration.board_rules import (
    BudgetError, StudyLedger, accounted_tokens, run_board_unit,
)


class SyntheticClient:
    def __init__(self, *, stop_control=None, stop_after=None, fail_after=None):
        self.calls = []
        self.lock = threading.Lock()
        self.stop_control, self.stop_after, self.fail_after = stop_control, stop_after, fail_after

    def prepare(self):
        pass

    def send(self, body):
        with self.lock:
            self.calls.append(body)
            n = len(self.calls)
        if n == self.fail_after:
            raise RuntimeError("synthetic secret must not escape")
        payload = {"output": [[body["seed"] % 2]]}
        schema = body["response_format"]["json_schema"]["schema"]
        if "rationale" in schema["properties"]:
            payload["rationale"] = "synthetic explanation"
        if "confidence" in schema["properties"]:
            payload["confidence"] = "low"
        if n == self.stop_after:
            self.stop_control.request_stop("synthetic interruption")
        p, c = len(json.dumps(body).encode()) // 3, max(1, body["max_tokens"] // 2)
        return CompletionResponse(text=json.dumps(payload), prompt_tokens=p, completion_tokens=c,
            token_count_source="provider", provider_token_usage={"api_attempts": 1,
                "total_tokens": p + c, "reasoning_tokens": c // 2})


def fixtures(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    split = BoardSplit(seed=31, source="synthetic", evolution=["e_00"], validation=["v_00"], final=["f_00"])
    (root / "split.json").write_text(split.model_dump_json())
    tasks = {name: ArcTask(task_id=name.split("_")[0], train_pairs=[ArcPair(input=[[i]], output=[[i]])],
        test_input=[[i]], test_output=[[1]]) for i, name in enumerate(split.evolution + split.validation + split.final)}
    config = BoardStudyConfig(output_dir="study", split_path="split.json", seed=31,
        worker={"concurrency": 1, "max_completion_tokens": 1000},
        budget={"episode_tokens": 20000, "study_tokens": 2_000_000, "min_completion_tokens": 50},
        search={"population": 2, "survivors": 1, "generations": 2, "tasks_per_generation": 1,
                "selection_seeds": [31], "control_seeds": [31], "nomination_generations": 2,
                "validation_replicates": 1, "final_replicates": 1})
    return config, split, tasks


def session(path, *, resume=False, control=None, fingerprint="test"):
    return CheckpointSession(path, fingerprint=fingerprint, phase="evolve", seed=31,
        config=CheckpointConfig(), resume=resume, control=control, handle_signals=False)


def unit(config, tasks, s, client, namespace="unit", mode="board", rules=None):
    return run_board_unit(study.public_problem(tasks["e_00"]), rules or hand_written_board(), config,
        seed=31, namespace=namespace, mode=mode, session=s,
        ledger=StudyLedger(s, config.budget.study_tokens), client=client)


def test_partial_wave_recovery_preserves_board_prompts_tokens_and_calls(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    reference_client = SyntheticClient()
    with session(tmp_path / "reference") as s:
        reference = unit(config, tasks, s, reference_client)
    control = AllocationControl(config.checkpoint)
    first = SyntheticClient(stop_control=control, stop_after=7)
    with pytest.raises(PauseRequested), session(tmp_path / "resumed", control=control) as s:
        unit(config, tasks, s, first)
    assert len(first.calls) == 7
    second = SyntheticClient()
    with session(tmp_path / "resumed", resume=True) as s:
        resumed = unit(config, tasks, s, second)
    assert resumed == reference
    assert first.calls + second.calls == reference_client.calls
    assert resumed.tokens <= config.budget.episode_tokens
    assert any(r.read_record_ids for r in resumed.records)
    assert resumed.tokens == sum(read_checkpoint(p)["response"]["prompt_tokens"] +
        read_checkpoint(p)["response"]["completion_tokens"] for p in (tmp_path / "resumed/responses").glob("*/*.json"))


def test_unknown_call_blocks_every_arm_and_never_retries(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    failed = SyntheticClient(fail_after=1)
    with pytest.raises(UnknownCallOutcome), session(tmp_path / "ck") as s:
        unit(config, tasks, s, failed)
    next_client = SyntheticClient()
    with pytest.raises(UnknownCallOutcome), session(tmp_path / "ck", resume=True) as s:
        unit(config, tasks, s, next_client, namespace="different_arm")
    assert not next_client.calls
    errors = list((tmp_path / "ck/request_errors").glob("*/*.json"))
    assert len(errors) == 1 and "synthetic secret" not in errors[0].read_text()


def test_completed_units_are_reused_without_provider_and_receipts_are_checked(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    first = SyntheticClient()
    with session(tmp_path / "ck") as s:
        expected = unit(config, tasks, s, first)
    replay = SyntheticClient()
    with session(tmp_path / "ck", resume=True) as s:
        assert unit(config, tasks, s, replay) == expected
    assert not replay.calls
    receipt = next((tmp_path / "ck/responses").glob("*/*.json"))
    receipt.write_text(receipt.read_text().replace('"checksum": "', '"checksum": "corrupted'))
    with pytest.raises(CheckpointError, match="invalid checkpoint"), session(tmp_path / "ck", resume=True) as s:
        unit(config, tasks, s, replay)


def test_no_cross_arm_reuse_and_all_modes_receive_same_budget(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    client = SyntheticClient()
    with session(tmp_path / "ck") as s:
        outputs = [unit(config, tasks, s, client, namespace=mode, mode=mode)
                   for mode in ("board", "independent", "no_peer")]
        ledger = StudyLedger(s, config.budget.study_tokens)
    assert all(r.allowance == config.budget.episode_tokens for r in outputs)
    assert all(0 < r.tokens <= r.allowance for r in outputs)
    assert ledger.used == sum(r.tokens for r in outputs)
    assert len(client.calls) == sum(r.calls for r in outputs)
    assert not any(r.read_record_ids for result in outputs[1:] for r in result.records)
    assert outputs[1].calls > 5  # independent baseline can spend beyond one blind ensemble


def test_study_cap_survives_restart(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    client = SyntheticClient()
    with session(tmp_path / "ck") as s:
        completed = unit(config, tasks, s, client)
    capped = config.model_copy(update={"budget": config.budget.model_copy(update={"study_tokens": completed.tokens + 1})})
    later = SyntheticClient()
    with pytest.raises(BudgetError, match="study budget"), session(tmp_path / "ck", resume=True) as s:
        unit(capped, tasks, s, later, namespace="next_unit")
    assert not later.calls


def test_usage_does_not_double_count_reasoning_and_rejects_unknown_or_overrun():
    req = {"prompt_reserve": 100, "body": {"max_tokens": 100}}
    r = CompletionResponse("{}", 30, 50, "provider", {"reasoning_tokens": 40, "total_tokens": 80, "api_attempts": 1})
    assert accounted_tokens(r, req) == 80
    for bad in (replace(r, prompt_tokens=-1), replace(r, completion_tokens=150),
                replace(r, token_count_source="estimated"),
                replace(r, provider_token_usage={"api_attempts": 2}),
                replace(r, provider_token_usage={"total_tokens": 120})):
        with pytest.raises(BudgetError):
            accounted_tokens(bad, req)


def test_duplicate_generation_presence_is_not_eligibility():
    a = hand_written_board().as_dict()
    b = {**a, "adopt_policy": "verify_first"}
    rows = [{"generation": g, "rules": [{"rules": b, "fitness": 0.4}]} for g in range(3)]
    rows[0]["rules"] += [{"rules": a, "fitness": 0.9}] * 3
    result = nominate(rows, last=3, seed=31)
    assert len(result) == 1 and result[0]["rules"] == b
    rows[1]["rules"] = [{"rules": a, "fitness": 0.9}]
    with pytest.raises(ValueError, match="no candidate"):
        nominate(rows, last=3, seed=31)


def test_equal_weight_per_generation_ties_missing_and_legacy_wrapper(tmp_path):
    from scripts.board_rules_heldout_eval import pooled_champion
    a = hand_written_board().as_dict()
    rows = [{"generation": 0, "rules": [{"rules": a, "fitness": 1.0}] * 3},
            {"generation": 1, "rules": [{"rules": a, "fitness": 0.0}]}]
    assert nominate(rows, last=2, seed=31)[0]["pooled_fitness"] == 0.5
    path = tmp_path / "generations.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert pooled_champion(path, last=2) == (a, 0.5)
    rows[1]["generation"] = 2
    with pytest.raises(ValueError, match="missing generation"):
        nominate(rows, last=2, seed=31)
    rows[1]["generation"] = 0
    with pytest.raises(ValueError, match="duplicate generation"):
        nominate(rows, last=2, seed=31)


def test_common_validation_selects_winner_ignoring_training_fitness_and_order():
    a = hand_written_board().as_dict()
    b = {**a, "adopt_policy": "verify_first"}
    candidates = [{"candidate_id": content_hash(g), "rules": g, "pooled_fitness": f}
                  for g, f in [(a, 1.0), (b, 0.0)]]
    nominees = {"31": candidates}
    rows = [{"candidate": "31:" + c["candidate_id"], "problem_id": "v", "replicate": 0,
             "exact": c["rules"] == b, "tokens": 100, "allowance": 200, "seed": 17} for c in candidates]
    kw = dict(validation_ids=["v"], replicates=1, fingerprint="f", seed=31)
    frozen = study.freeze_champions(nominees, rows, **kw)
    assert frozen["winners"]["31"]["rules"] == b
    assert study.freeze_champions(nominees, rows[::-1], **kw)["winners"] == frozen["winners"]
    with pytest.raises(CheckpointError, match="incomplete"):
        study.freeze_champions(nominees, rows[:1], **kw)


def test_all_phases_recover_partial_generation_and_freeze_before_final(tmp_path, monkeypatch):
    reference = tmp_path / "reference"
    config, split, tasks = fixtures(reference)
    expected = {}
    for phase in ("evolve", "validate", "evaluate"):
        p = study.execute_phase(config, phase, root=reference, client=SyntheticClient(), tasks=tasks)
        expected[phase] = json.loads(p.read_text())
    root = tmp_path / "resumed"
    fixtures(root)
    control = AllocationControl(config.checkpoint)
    first = SyntheticClient(stop_control=control, stop_after=40)
    with pytest.raises(PauseRequested):
        study.execute_phase(config, "evolve", root=root, tasks=tasks, client=first, control=control)
    p = study.execute_phase(config, "evolve", root=root, tasks=tasks, client=SyntheticClient(), resume=True)
    assert json.loads(p.read_text()) == expected["evolve"]
    with pytest.raises(CheckpointError, match="validate must complete"):
        study.execute_phase(config, "evaluate", root=root, tasks=tasks, client=SyntheticClient())
    control = AllocationControl(config.checkpoint)
    with pytest.raises(PauseRequested):
        study.execute_phase(config, "validate", root=root, tasks=tasks,
            client=SyntheticClient(stop_control=control, stop_after=2), control=control)
    p = study.execute_phase(config, "validate", root=root, tasks=tasks, client=SyntheticClient(), resume=True)
    assert json.loads(p.read_text()) == expected["validate"]
    before = p.read_bytes()
    p = study.execute_phase(config, "evaluate", root=root, tasks=tasks, client=SyntheticClient(), resume=True)
    assert json.loads(p.read_text()) == expected["evaluate"]
    assert (root / "study/validate/summary.json").read_bytes() == before
    reused = SyntheticClient()
    study.execute_phase(config, "evaluate", root=root, tasks=tasks, client=reused, resume=True)
    assert not reused.calls


def test_reject_changed_config_existing_outputs_and_duplicate_writer(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    study.execute_phase(config, "evolve", root=tmp_path, tasks=tasks, client=SyntheticClient())
    with pytest.raises(FileExistsError):
        study.execute_phase(config, "evolve", root=tmp_path, tasks=tasks, client=SyntheticClient())
    changed = config.model_copy(update={"seed": config.seed + 1})
    with pytest.raises(CheckpointError, match="fingerprint"):
        study.execute_phase(changed, "evolve", root=tmp_path, tasks=tasks, client=SyntheticClient(), resume=True)
    with session(tmp_path / "exclusive"):
        with pytest.raises(CheckpointError, match="another process"):
            with session(tmp_path / "exclusive", resume=True):
                pass


def test_public_problem_and_nomination_do_not_receive_final_answers(tmp_path):
    config, split, tasks = fixtures(tmp_path)
    public = study.public_problem(tasks["f_00"])
    changed = tasks["f_00"].model_copy(update={"test_output": [[9, 9]]})
    assert study.public_problem(changed) == public
    assert "test_output" not in public.model_dump()
    with pytest.raises(ValueError, match="overlap"):
        BoardSplit(seed=31, source="test", evolution=["a_00"], validation=["a_00"], final=["b_00"])
    with pytest.raises(ValueError, match="same ARC task"):
        BoardSplit(seed=31, source="test", evolution=["a_00"], validation=["a_01"], final=["b_00"])
    duplicate = {**tasks, "v_00": tasks["e_00"].model_copy(update={"task_id": "v"})}
    with pytest.raises(ValueError, match="content crosses"):
        study.validate_tasks(config, split, duplicate)


def test_allocation_reserves_outstanding_waves_and_signals(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    control = AllocationControl(CheckpointConfig(wall_time_seconds=1000, safety_margin_seconds=100), clock=lambda: 0)
    client = SyntheticClient()
    with pytest.raises(PauseRequested), session(tmp_path / "ck", control=control) as s:
        unit(config, tasks, s, client)
    assert not client.calls
    control = AllocationControl(config.checkpoint)
    control._signal(signal.SIGTERM, None)
    with pytest.raises(PauseRequested, match="SIGTERM"):
        control.check()


def test_budget_report_does_not_call_unequal_consumption_matched():
    rows = [{"arm": a, "problem_id": "p", "replicate": 0, "allowance": 100,
             "tokens": t, "exact": True, "invalid_calls": 0, "stop_reason": "budget_reservation"}
            for a, t in [("winner", 90), ("control", 40)]]
    result = budget_report(rows, primary_arm="winner", tolerance=0.1, seed=31)
    assert result["comparisons"][0]["allowance_matched"]
    assert not result["comparisons"][0]["all_consumption_matched"]


def test_transport_never_retries_or_uses_another_endpoint(tmp_path, monkeypatch):
    from evo_blackboard.agents import board_rules_client as module
    config, _, _ = fixtures(tmp_path)
    client = SingleAttemptOpenRouter(config.worker, root=tmp_path)
    (tmp_path / ".env").write_text('OPENROUTER_API_KEY="synthetic-key"\n')
    client.prepare()
    calls = []
    class FailingOpener:
        def open(self, request, **kwargs):
            calls.append(request)
            raise TimeoutError("synthetic")
    monkeypatch.setattr(module.urllib.request, "build_opener", lambda *args: FailingOpener())
    with pytest.raises(TimeoutError):
        client.send({"prompt": "synthetic"})
    assert len(calls) == 1 and calls[0].full_url == "https://openrouter.ai/api/v1/chat/completions"


def test_invalid_response_gate_cannot_be_bypassed_by_resume(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    class InvalidClient(SyntheticClient):
        def send(self, body):
            return replace(super().send(body), text='{"output": "not a grid"}')
    with pytest.raises(CheckpointError, match="invalid-response threshold"):
        study.execute_phase(config, "evolve", root=tmp_path, tasks=tasks, client=InvalidClient())
    replay = SyntheticClient()
    with pytest.raises(CheckpointError, match="invalid-response threshold"):
        study.execute_phase(config, "evolve", root=tmp_path, tasks=tasks, client=replay, resume=True)
    assert not replay.calls


def test_missing_usage_is_saved_then_blocks_resume_without_retry(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    class NoUsage(SyntheticClient):
        def send(self, body):
            return replace(super().send(body), prompt_tokens=-1)
    with pytest.raises(BudgetError, match="unknown usage"), session(tmp_path / "ck") as s:
        unit(config, tasks, s, NoUsage())
    assert list((tmp_path / "ck/responses").glob("*/*.json"))
    client = SyntheticClient()
    with pytest.raises(BudgetError, match="unknown usage"), session(tmp_path / "ck", resume=True) as s:
        unit(config, tasks, s, client)
    assert not client.calls


def test_final_interruption_and_frozen_champion_corruption(tmp_path):
    config, _, tasks = fixtures(tmp_path)
    for phase in ("evolve", "validate"):
        study.execute_phase(config, phase, root=tmp_path, tasks=tasks, client=SyntheticClient())
    frozen_path = tmp_path / "study/validate/summary.json"
    frozen = frozen_path.read_bytes()
    control = AllocationControl(config.checkpoint)
    with pytest.raises(PauseRequested):
        study.execute_phase(config, "evaluate", root=tmp_path, tasks=tasks,
            client=SyntheticClient(stop_control=control, stop_after=3), control=control)
    first_receipts = {p: p.read_bytes() for p in (tmp_path / "study/checkpoints/responses").glob("*/*.json")}
    result = study.execute_phase(config, "evaluate", root=tmp_path, tasks=tasks, client=SyntheticClient(), resume=True)
    assert json.loads(result.read_text())["frozen_champion_digest"] == content_hash(json.loads(frozen))
    assert all(p.read_bytes() == old for p, old in first_receipts.items())
    value = json.loads(frozen); value["winner_seed"] = "forged"
    frozen_path.write_text(json.dumps(value))
    client = SyntheticClient()
    with pytest.raises(CheckpointError, match="published artifact differs"):
        study.execute_phase(config, "evaluate", root=tmp_path, tasks=tasks, client=client, resume=True)
    assert not client.calls


def test_final_labels_cannot_change_evolution_or_validated_winner(tmp_path):
    selections = []
    prompts = []
    for index in range(2):
        root = tmp_path / str(index)
        config, _, tasks = fixtures(root)
        if index:
            tasks["f_00"] = tasks["f_00"].model_copy(update={"test_output": [[9, 8, 7]]})
        client = SyntheticClient()
        study.execute_phase(config, "evolve", root=root, tasks=tasks, client=client)
        p = study.execute_phase(config, "validate", root=root, tasks=tasks, client=client)
        selections.append(json.loads(p.read_text())["winners"])
        prompts.append(client.calls)
    assert selections[0] == selections[1]
    assert prompts[0] == prompts[1]


def test_validation_ties_are_deterministic_and_budgets_must_match():
    a = hand_written_board().as_dict()
    b = {**a, "adopt_policy": "verify_first"}
    cs = [{"candidate_id": content_hash(g), "rules": g} for g in [a, b]]
    rows = [{"candidate": "31:" + c["candidate_id"], "problem_id": "v", "replicate": 0,
             "exact": True, "tokens": 100, "allowance": 200, "seed": 17} for c in cs]
    kw = dict(validation_ids=["v"], replicates=1, fingerprint="f", seed=31)
    result = study.freeze_champions({"31": cs}, rows, **kw)
    assert result["winners"]["31"]["candidate_id"] == min(c["candidate_id"] for c in cs)
    rows[1]["allowance"] = 300
    with pytest.raises(CheckpointError, match="allowances"):
        study.freeze_champions({"31": cs}, rows, **kw)
    rows[1]["allowance"] = 200
    rows[1]["seed"] = 18
    with pytest.raises(CheckpointError, match="seeds"):
        study.freeze_champions({"31": cs}, rows, **kw)


def test_full_wire_response_is_durable_and_only_content_is_consumed(tmp_path, monkeypatch):
    from evo_blackboard.agents import board_rules_client as module
    from evo_blackboard.orchestration.board_rules import completion_text
    config, _, _ = fixtures(tmp_path)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=synthetic-key\n")
    client = SingleAttemptOpenRouter(config.worker, root=tmp_path)
    payload = {"choices": [{"message": {"content": '{"output":[[1]]}', "reasoning": "raw reasoning"}}],
               "usage": {"prompt_tokens": 30, "completion_tokens": 50, "total_tokens": 80,
                         "completion_tokens_details": {"reasoning_tokens": 40}}}
    raw = json.dumps(payload).encode()
    class Opener:
        def open(self, request, **kwargs):
            return io.BytesIO(raw)
    monkeypatch.setattr(module.urllib.request, "build_opener", lambda *args: Opener())
    with session(tmp_path / "ck") as s:
        response = s.call("unit", "call", request={"prompt_reserve": 100, "body": {"max_tokens": 100}},
            invoke=lambda: client.send({}), required_seconds=1, prepare=client.prepare).response
    assert response.text.encode() == raw
    assert completion_text(response) == '{"output":[[1]]}'
    assert accounted_tokens(response, {"prompt_reserve": 100, "body": {"max_tokens": 100}}) == 80
    saved = read_checkpoint(next((tmp_path / "ck/responses").glob("*/*.json")))
    assert saved["response"]["text"] == response.text
    assert "synthetic-key" not in json.dumps(saved)


def test_default_plan_is_inert_and_prospective_partition_preserves_old_final(monkeypatch, capsys):
    import sys
    root = Path(__file__).resolve().parents[2]
    config_path = root / "evo_blackboard/configs/board_rules/arc_luna_v3.toml"
    monkeypatch.setattr(sys, "argv", ["plan", "--config", str(config_path)])
    monkeypatch.setattr(study, "load_arc_tasks", lambda *a, **k: pytest.fail("plan loaded benchmark data"))
    monkeypatch.setattr(study, "execute_phase", lambda *a, **k: pytest.fail("plan executed a study"))
    study.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["execution"] == "not started"
    assert plan["planned_token_upper_bound"] == 765198336
    config = study.load_config(config_path)
    split = json.loads((root / config.split_path).read_text())
    original = json.loads((root / "docs/task071_data/split_seed20260909.json").read_text())
    assert split["final"] == original["held_out"]
    assert set(split["evolution"]) | set(split["validation"]) == set(original["evolution_pool"])
