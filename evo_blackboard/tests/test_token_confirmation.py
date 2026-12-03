"""Synthetic evidence for token accounting, frozen confirmation and crash recovery."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import signal

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.analysis.token_confirmation import summarize
from evo_blackboard.experiments import token_confirmation as study
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointError, CheckpointSession, PauseRequested, UnknownCallOutcome,
    read_checkpoint,
)
from evo_blackboard.genomes.board_rules_study import BoardProposal, PublicBoardProblem
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from evo_blackboard.genomes.contracts import EvidenceStatus
from evo_blackboard.genomes.token_confirmation import ConfirmationConfig, ConfirmationSplit
from evo_blackboard.orchestration.board_rules import BudgetError, StudyLedger
from evo_blackboard.orchestration.token_confirmation import request_for, run_episode, trial_reservation


class SyntheticClient:
    def __init__(self, *, control=None, stop_after=None, fail_after=None, defect=None):
        self.calls = []
        self.control, self.stop_after, self.fail_after, self.defect = control, stop_after, fail_after, defect

    def prepare(self):
        pass

    def send(self, body):
        self.calls.append(body)
        n = len(self.calls)
        if n == self.fail_after:
            raise RuntimeError("private transport error must not be printed")
        content = {"output": [[body["seed"] % 2]], "rationale": "synthetic", "confidence": "low"}
        if self.defect == "schema":
            content["output"] = [[True]]
        p = len(json.dumps(body, sort_keys=True).encode()) + 512
        c = body["max_tokens"]
        envelope = {"choices": [{"message": {"content": json.dumps(content)},
            "finish_reason": "length" if self.defect == "length" else "stop"}],
            "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}
        counts = {"api_attempts": 1, "wire_response_json": 1, "total_tokens": p + c, "reasoning_tokens": c // 2}
        response = CompletionResponse(json.dumps(envelope), p, c, "provider", counts)
        if self.defect == "unknown":
            response = replace(response, prompt_tokens=-1)
        elif self.defect == "overrun":
            response = replace(response, prompt_tokens=p + 1,
                provider_token_usage={**counts, "total_tokens": p + c + 1})
        elif self.defect == "no_reasoning":
            counts.pop("reasoning_tokens")
        if n == self.stop_after:
            self.control.request_stop("synthetic interruption")
        return response


def fixtures(tmp_path: Path):
    root = tmp_path / "repo"
    data = root / "data/evaluation"
    data.mkdir(parents=True)
    ids = ["aabbcc01_00", "aabbcc02_00"]
    split = ConfirmationSplit(seed=31, provenance="synthetic tasks only", held_out=ids)
    (root / "split.json").write_text(split.model_dump_json())
    for i, name in enumerate(ids):
        payload = {"train": [{"input": [[i]], "output": [[i + 1]]}],
                   "test": [{"input": [[i + 2]], "output": [[1]]}]}
        (data / (name[:-3] + ".json")).write_text(json.dumps(payload))
    config = ConfirmationConfig(condition_id="synthetic_confirmation", seed=31, execution_ready=True,
        output_dir=str(tmp_path / "artifacts"), split_path="split.json", data_root="data", benchmark="arc_agi_1",
        budgets=[4_000_000], primary_budget=4_000_000, study_token_limit=100_000_000,
        replicates=1, bootstrap_samples=100,
        worker={"provider": "synthetic", "max_completion_tokens": 100_000})
    return root, config, split


def session(path, *, resume=False, control=None):
    return CheckpointSession(path, fingerprint="synthetic", phase="evaluate", seed=31,
        config=CheckpointConfig(), resume=resume, control=control, handle_signals=False)


def test_equal_allowances_usage_detail_and_offline_freeze(tmp_path):
    root, config, split = fixtures(tmp_path)
    frozen = study.freeze(config, root=root)
    assert frozen.exists()
    with pytest.raises(FileExistsError):
        study.freeze(config, root=root)
    client = SyntheticClient()
    summary_path = study.execute(config, root=root, client=client)
    summary = json.loads(summary_path.read_text())
    rows = json.loads((summary_path.parent / "observations.json").read_text())
    assert {r["allowance"] for r in rows} == {4_000_000}
    assert summary["study_tokens"] == sum(r["total_tokens"] for r in rows)
    assert summary["data_kind"] == "injected_client_not_confirmatory"
    assert len(rows) == len(split.held_out) * 4
    readable = (summary_path.parent / "report.md").read_text()
    assert "injected_client_not_confirmatory" in readable
    assert "Predeclared primary contrast" in readable
    assert "Reasoning tokens" in readable
    assert all(r["total_tokens"] == r["prompt_tokens"] + r["completion_tokens"] for r in rows)
    assert all(r["reasoning_tokens"] == r["completion_tokens"] // 2 for r in rows)
    assert all(r["remaining_tokens"] < r["trial_reservation"] for r in rows)
    assert all(b["max_tokens"] == config.worker.max_completion_tokens for b in client.calls)
    assert all(b["provider"]["allow_fallbacks"] is False for b in client.calls)
    ck = summary_path.parent / "checkpoints"
    receipts = [read_checkpoint(p) for p in (ck / "responses").glob("*/*.json")]
    assert len(receipts) == len(client.calls)
    assert sum(r["response"]["prompt_tokens"] + r["response"]["completion_tokens"] for r in receipts) == summary["study_tokens"]
    # A completed resume validates/replays receipts without preparing or sending.
    class NoCalls:
        def prepare(self): pytest.fail("resumed saved work prepared credentials")
        def send(self, body): pytest.fail("resumed saved work called provider")
    study.execute(config, root=root, client=NoCalls(), resume=True)
    with pytest.raises(CheckpointError, match="resume"):
        study.execute(config, root=root, client=NoCalls())


def test_partial_blackboard_replay_matches_uninterrupted_tokens_prompts_and_records(tmp_path):
    root, config, split = fixtures(tmp_path)
    problem = study.read_public(root, config, split.held_out)[split.held_out[0]]
    full_client = SyntheticClient()
    def run(s, client):
        return run_episode(problem, "blackboard", 4_000_000, config, seed=31, namespace="board",
            session=s, ledger=StudyLedger(s, 100_000_000), client=client)
    with session(tmp_path / "reference") as s:
        reference = run(s, full_client)
    control = AllocationControl(config.checkpoint)
    first = SyntheticClient(control=control, stop_after=16)
    with pytest.raises(PauseRequested), session(tmp_path / "resumed", control=control) as s:
        run(s, first)
    second = SyntheticClient()
    with session(tmp_path / "resumed", resume=True) as s:
        recovered = run(s, second)
    assert recovered == reference
    assert first.calls + second.calls == full_client.calls
    assert recovered.calls == 25
    assert all(len(r.read_record_ids) == (13 if r.round == 1 else 0) for r in recovered.records)


def test_budget_permits_repeated_groups_and_keeps_arms_independent(tmp_path):
    root, config, split = fixtures(tmp_path)
    p = study.read_public(root, config, split.held_out)[split.held_out[0]]
    with session(tmp_path / "ck") as s:
        ledger = StudyLedger(s, 100_000_000)
        results = [run_episode(p, arm, 8_000_000, config, seed=31, namespace=arm,
            session=s, ledger=ledger, client=SyntheticClient()) for arm in ("voting", "blackboard")]
        assert ledger.used == sum(r.total_tokens for r in results)
    assert all(r.trials >= 2 for r in results)
    assert not set(r.record_id for r in results[0].records) & set(r.record_id for r in results[1].records)
    assert all(not r.read_record_ids for r in results[0].records)


@pytest.mark.parametrize("defect", ["unknown", "overrun"])
def test_bad_usage_is_durable_and_blocks_every_resume(tmp_path, defect):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    client = SyntheticClient(defect=defect)
    with pytest.raises(BudgetError):
        study.execute(config, root=root, client=client)
    assert len(client.calls) == 1
    assert len(list((Path(config.output_dir) / "checkpoints/responses").glob("*/*.json"))) == 1
    second = SyntheticClient()
    with pytest.raises(BudgetError):
        study.execute(config, root=root, client=second, resume=True)
    assert not second.calls


def test_uncertain_request_never_retries_and_error_text_is_sanitized(tmp_path):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    client = SyntheticClient(fail_after=1)
    with pytest.raises(UnknownCallOutcome) as error:
        study.execute(config, root=root, client=client)
    assert "private transport" not in str(error.value)
    second = SyntheticClient()
    with pytest.raises(UnknownCallOutcome):
        study.execute(config, root=root, client=second, resume=True)
    assert not second.calls


@pytest.mark.parametrize("defect", ["length", "schema"])
def test_invalid_results_cost_tokens_and_do_not_disappear(tmp_path, defect):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    summary = json.loads(study.execute(config, root=root, client=SyntheticClient(defect=defect)).read_text())
    assert not summary["quality_pass"]
    assert all(a["accuracy"] == 0 and a["calls"] == a["invalid_calls"] and a["total_tokens"] > 0
               for a in summary["budgets"][0]["arms"].values())


def test_missing_reasoning_detail_is_not_zero(tmp_path):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    report = json.loads(study.execute(config, root=root, client=SyntheticClient(defect="no_reasoning")).read_text())
    assert all(a["reasoning_tokens"] is None and a["reasoning_usage_calls"] == 0
               for a in report["budgets"][0]["arms"].values())


def test_frozen_budget_provider_prompts_and_dataset_reject_changes(tmp_path):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    changes = [{"primary_budget": 5_000_000, "budgets": [5_000_000]},
               {"worker": config.worker.model_copy(update={"provider": "changed"})},
               {"max_rationale_chars": 100}, {"seed": 32}]
    client = SyntheticClient()
    for change in changes:
        with pytest.raises(CheckpointError, match="changed"):
            study.execute(config.model_copy(update=change), root=root, client=client)
    path = root / "data/evaluation/aabbcc01.json"
    payload = json.loads(path.read_text())
    payload["test"][0]["output"] = [[2]]
    path.write_text(json.dumps(payload))
    with pytest.raises(CheckpointError, match="changed"):
        study.execute(config, root=root, client=client)
    assert not client.calls


def test_exposure_inventory_excludes_historical_family_and_content_copy(tmp_path):
    root, config, split = fixtures(tmp_path)
    history = root / "docs/a12_data"
    history.mkdir(parents=True)
    (history / "rows.jsonl").write_text(json.dumps({"problem_id": "aabbcc01_01"}) + "\n")
    with pytest.raises(ValueError, match="prior exposure"):
        study.preflight(config, split, root=root)
    (history / "rows.jsonl").write_text(json.dumps({"problem_id": "ddeeff01_00"}) + "\n")
    data = root / "data/evaluation"
    (data / "ddeeff01.json").write_bytes((data / "aabbcc01.json").read_bytes())
    with pytest.raises(ValueError, match="duplicates an exposed"):
        study.preflight(config, split, root=root)


def test_public_preflight_does_not_consume_held_out_answers(tmp_path):
    root, config, split = fixtures(tmp_path)
    before = study.preflight(config, split, root=root)
    for path in (root / "data/evaluation").glob("*.json"):
        payload = json.loads(path.read_text())
        payload["test"][0].pop("output")
        path.write_text(json.dumps(payload))
    assert study.preflight(config, split, root=root) == before
    with pytest.raises(KeyError):
        study.freeze(config, root=root)
    assert not Path(config.output_dir).exists()


def test_preflight_rejects_infeasible_or_starving_budgets_before_calls(tmp_path):
    root, config, split = fixtures(tmp_path)
    low = config.model_copy(update={"budgets": [100], "primary_budget": 100})
    assert not study.preflight(low, split, root=root)["feasible"]
    with pytest.raises(BudgetError):
        study.freeze(low, root=root)
    starved = config.model_copy(update={"study_token_limit": 100})
    assert not study.preflight(starved, split, root=root)["feasible"]
    assert not Path(config.output_dir).exists()


@pytest.mark.parametrize("character", ['"', '\\', '\x00', '\uffff', '\U0010ffff', 'a'])
def test_group_reservation_covers_largest_records_and_escapes(tmp_path, character):
    root, config, split = fixtures(tmp_path)
    p = study.read_public(root, config, split.held_out)[split.held_out[0]]
    bound = trial_reservation(p, "blackboard", config, seed=31)
    records = [BoardProposal(record_id="0" * 64, slot=i, cycle=999, round=0,
        grid=[[9] * 30 for _ in range(30)], rationale=character * 300,
        confidence="medium", evidence_status=EvidenceStatus.FORMAT_VALID) for i in range(13)]
    request = request_for(p, records, config, seed=2**32 - 1)
    assert request["prompt_reserve"] <= bound.final_prompt
    assert bound.total == 13 * (bound.initial_prompt + bound.completion_cap) + 12 * (bound.final_prompt + bound.completion_cap)


def test_corrupt_receipt_and_duplicate_writer_are_rejected(tmp_path):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    control = AllocationControl(config.checkpoint)
    with pytest.raises(PauseRequested):
        study.execute(config, root=root, client=SyntheticClient(control=control, stop_after=1), control=control)
    checkpoints = Path(config.output_dir) / "checkpoints"
    receipt = next((checkpoints / "responses").glob("*/*.json"))
    receipt.write_text("{}")
    with pytest.raises(CheckpointError, match="invalid checkpoint"):
        study.execute(config, root=root, client=SyntheticClient(), resume=True)
    with session(tmp_path / "lock"):
        with pytest.raises(CheckpointError, match="another process"), session(tmp_path / "lock", resume=True):
            pass


def test_deadline_and_signal_pause_without_resetting_budget(tmp_path):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    for reason in ("deadline", "signal"):
        control = AllocationControl(config.checkpoint)
        if reason == "deadline":
            control.deadline = control.clock() + 1
        else:
            control._signal(signal.SIGUSR1, None)
        client = SyntheticClient()
        with pytest.raises(PauseRequested):
            study.execute(config, root=root, client=client, control=control, resume=reason == "signal")
        assert not client.calls


def test_analysis_requires_complete_pairs_and_clusters_sibling_tests(tmp_path):
    _, config, _ = fixtures(tmp_path)
    ids = ["aabbcc01_00", "aabbcc01_01", "aabbcc02_00"]
    rows = [{"allowance": 4_000_000, "problem_id": pid, "replicate": 0, "arm": arm,
        "exact": arm == "blackboard", "prompt_tokens": 100, "completion_tokens": 3_999_000,
        "total_tokens": 3_999_100, "remaining_tokens": 900, "trial_reservation": 1000,
        "calls": 25, "invalid_calls": 0, "truncated_calls": 0, "trials": 1,
        "reasoning_usage_calls": 25, "reasoning_tokens": 1000}
        for pid in ids for arm in ("blackboard", "voting", "no_peer", "solo")]
    report = summarize(rows, config, expected_ids=ids, seed=31)
    assert report["budgets"][0]["arms"]["voting"]["task_families"] == 2
    assert report["budgets"][0]["blackboard_minus_voting"]["accuracy_difference_ci95"] == [1, 1]
    for bad in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError, match="paired observations"):
            summarize(bad, config, expected_ids=ids, seed=31)


def test_unready_template_only_plans_and_never_freezes(tmp_path):
    root, config, split = fixtures(tmp_path)
    config = config.model_copy(update={"execution_ready": False})
    assert study.plan(config, split)["execution"] == "not started"
    with pytest.raises(ValueError, match="not ready"):
        study.freeze(config, root=root)
    assert not Path(config.output_dir).exists()


def test_study_resumes_partial_second_episode_without_changing_observations(tmp_path):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    control = AllocationControl(config.checkpoint)
    first = SyntheticClient(control=control, stop_after=45)
    with pytest.raises(PauseRequested):
        study.execute(config, root=root, client=first, control=control)
    second = SyntheticClient()
    result = study.execute(config, root=root, client=second, resume=True)
    resumed = json.loads((result.parent / "observations.json").read_text())
    # A new isolated study uses the same scientific seed/public inputs; sample
    # requests are identical, but no saved responses cross study directories.
    config2 = config.model_copy(update={"output_dir": str(tmp_path / "reference")})
    study.freeze(config2, root=root)
    reference_client = SyntheticClient()
    reference = study.execute(config2, root=root, client=reference_client)
    assert resumed == json.loads((reference.parent / "observations.json").read_text())
    assert first.calls + second.calls == reference_client.calls


def test_synthetic_receipts_cannot_be_resumed_as_a_real_run(tmp_path):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    control = AllocationControl(config.checkpoint)
    with pytest.raises(PauseRequested):
        study.execute(config, root=root, client=SyntheticClient(control=control, stop_after=1), control=control)
    with pytest.raises(CheckpointError, match="completed checkpoint"):
        study.execute(config, root=root, resume=True)


def test_cli_plan_does_not_read_credentials_or_send_requests(tmp_path, monkeypatch, capsys):
    import sys
    root, config, split = fixtures(tmp_path)
    config = config.model_copy(update={"split_path": str(root / "split.json")})
    monkeypatch.setattr(study, "load_config", lambda _: config)
    monkeypatch.setattr(study.SingleAttemptOpenRouter, "prepare", lambda _: pytest.fail("credentials read"))
    monkeypatch.setattr(study, "execute", lambda *a, **kw: pytest.fail("study executed"))
    monkeypatch.setattr(sys, "argv", ["confirmation", "--config", "unused.toml"])
    study.main()
    assert json.loads(capsys.readouterr().out)["execution"] == "not started"
    monkeypatch.setattr(sys, "argv", ["confirmation", "--config", "unused.toml", "--resume"])
    with pytest.raises(SystemExit) as exc:
        study.main()
    assert exc.value.code == 2


def test_resume_cannot_start_without_original_checkpoints(tmp_path):
    root, config, _ = fixtures(tmp_path)
    study.freeze(config, root=root)
    client = SyntheticClient()
    with pytest.raises(CheckpointError, match="original checkpoint"):
        study.execute(config, root=root, resume=True, client=client)
    assert not client.calls


def test_raw_input_types_are_not_silently_coerced(tmp_path):
    root, config, split = fixtures(tmp_path)
    path = root / "data/evaluation/aabbcc01.json"
    payload = json.loads(path.read_text())
    payload["test"][0]["input"] = [[True]]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="invalid public"):
        study.preflight(config, split, root=root)
