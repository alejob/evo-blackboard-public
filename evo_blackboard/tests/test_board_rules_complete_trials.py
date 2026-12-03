"""Synthetic-only checks of bounded complete-trial admission and recovery."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from evo_blackboard.analysis.board_rules_preflight import load_public_problems, preflight_report
from evo_blackboard.experiments import board_rules_study as study
from evo_blackboard.experiments.board_rules import BoardRules, hand_written_board
from evo_blackboard.experiments.checkpoint import AllocationControl, CheckpointError, PauseRequested, read_checkpoint
from evo_blackboard.genomes.board_rules_study import BoardProposal, BoardStudyConfig
from evo_blackboard.genomes.contracts import EvidenceStatus
from evo_blackboard.orchestration.board_rules import BudgetError, StudyLedger, accounted_tokens, finish_reason, make_request, render, trial_budget
from evo_blackboard.tests.test_board_rules_recovery import SyntheticClient, fixtures, session, unit


def bounded_fixtures(root):
    legacy, split, tasks = fixtures(root)
    payload = legacy.model_dump()
    payload.update(protocol="board_rules_v3.1.0", condition_id="synthetic_complete_trials")
    payload["budget"]["prompt_reservation"] = "wire_utf8_three_quarters_plus_512"
    payload["content"]["max_rationale_chars"] = 30
    config = BoardStudyConfig.model_validate(payload)
    report = preflight_report(config, split, {k: study.public_problem(v) for k, v in tasks.items()}, seed=31)
    payload["budget"].update(episode_tokens=report["minimum_episode_tokens"], study_tokens=20_000_000)
    return BoardStudyConfig.model_validate(payload), split, tasks


class MaximalClient(SyntheticClient):
    """Spend the exact reservation; emit largest permitted public records."""
    def __init__(self, config, *, bad=None, fixed_digit=None, **kwargs):
        super().__init__(**kwargs)
        self.config, self.bad, self.fixed_digit = config, bad, fixed_digit

    def send(self, body):
        response = super().send(body)
        payload = json.loads(response.text)
        digit = body["seed"] % 2 if self.fixed_digit is None else self.fixed_digit
        side = 31 if self.bad == "grid" else 30
        payload["output"] = [[digit] * side for _ in range(side)]
        if "rationale" in payload:
            count = self.config.content.max_rationale_chars + int(self.bad == "rationale")
            payload["rationale"] = "\U0010ffff" * count
        if "confidence" in payload:
            payload["confidence"] = "medium"
        wire_bytes = len(json.dumps(body, sort_keys=True).encode())
        p, c = (3 * wire_bytes + 3) // 4 + 512, body["max_tokens"]
        envelope = {"choices": [{"message": {"content": json.dumps(payload)},
                                  "finish_reason": "length" if self.bad == "truncated" else "stop"}],
                    "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}
        return replace(response, text=json.dumps(envelope), prompt_tokens=p, completion_tokens=c,
                       provider_token_usage={"api_attempts": 1, "wire_response_json": 1,
                                             "total_tokens": p + c, "reasoning_tokens": c // 2})


def rule(rounds=1, *, post="proposal", revise="always"):
    return BoardRules(str(rounds), "every_round", post, "all_peers", "verify_first", revise)


def exact_trial_config(config, tasks, rules, *, extra=0):
    bound = trial_budget(study.public_problem(tasks["e_00"]), rules, config, mode="board", seed=31)
    amount = bound.required_tokens + extra
    return config.model_copy(update={"budget": config.budget.model_copy(update={
        "episode_tokens": amount, "study_tokens": amount})}), bound


def test_scaled_reservation_and_protocol_are_explicit(tmp_path):
    config, _, _ = bounded_fixtures(tmp_path)
    for n in range(4):
        request = make_request(config, "a" * n, hand_written_board(), seed=31, maximum=1000)
        size = len(json.dumps(request["body"], sort_keys=True).encode())
        assert request["prompt_reserve"] == (3 * size + 3) // 4 + 512
    with pytest.raises(ValueError, match="reservation"):
        BoardStudyConfig.model_validate({**config.model_dump(), "protocol": "board_rules_v3.0.0"})


@pytest.mark.parametrize("envelope", [{"choices": [None]}, {"choices": []}, {}, {"choices": [{"finish_reason": 1}]}])
def test_malformed_finish_metadata_is_reported_as_unknown(tmp_path, envelope):
    config, _, _ = bounded_fixtures(tmp_path)
    request = make_request(config, "test", hand_written_board(), seed=31, maximum=1000)
    response = MaximalClient(config).send(request["body"])
    assert finish_reason(replace(response, text=json.dumps(envelope))) is None


@pytest.mark.parametrize("character", ['"', '\\', '\x00', '\uffff', '\U0010ffff', 'a'])
def test_wire_bound_covers_escaped_unicode_and_fixed_width_record_ids(tmp_path, character):
    config, _, tasks = bounded_fixtures(tmp_path)
    rules = rule(2, post="proposal_rationale_confidence")
    problem = study.public_problem(tasks["e_00"])
    bound = trial_budget(problem, rules, config, mode="board", seed=31)
    peers = [BoardProposal(record_id="0" * 64, slot=i, cycle=999, round=1,
        grid=[[9] * 30 for _ in range(30)], rationale=character * config.content.max_rationale_chars,
        confidence="medium", evidence_status=EvidenceStatus.FORMAT_VALID) for i in range(4)]
    prompt = render(problem, rules, peers, board_round=True, config=config)
    request = make_request(config, prompt, rules, seed=2**32 - 1, maximum=config.worker.max_completion_tokens)
    assert request["prompt_reserve"] <= bound.board_prompt_reserve_per_call


@pytest.mark.parametrize("rounds", [1, 2])
def test_maximal_outputs_fit_full_trials_without_blind_tail_or_cap_shrink(tmp_path, rounds):
    config, _, tasks = bounded_fixtures(tmp_path)
    rules = rule(rounds, post="proposal_rationale_confidence")
    # A large public problem, unrelated to any real final answer.
    tasks["e_00"] = tasks["e_00"].model_copy(update={"test_input": [[3] * 30 for _ in range(30)]})
    config, bound = exact_trial_config(config, tasks, rules, extra=1000)
    client = MaximalClient(config)
    with session(tmp_path / "ck") as s:
        result = unit(config, tasks, s, client, rules=rules)
    assert result.calls == 5 * (rounds + 1)
    assert result.execution.trials_completed == 1
    assert result.execution.board_rounds_executed == rounds
    assert result.execution.board_rounds_omitted_for_budget == 0
    assert result.execution.reduced_completion_cap_calls == 0
    assert all(body["max_tokens"] == config.worker.max_completion_tokens for body in client.calls)
    assert {r.round for r in result.records if r.record_id in result.vote_record_ids} == {rounds}
    assert result.execution.remaining_tokens == result.allowance - result.tokens
    assert result.tokens <= bound.required_tokens


def test_unaffordable_first_trial_is_rejected_before_requests(tmp_path):
    config, _, tasks = bounded_fixtures(tmp_path)
    config, _ = exact_trial_config(config, tasks, rule(2), extra=-1)
    client = MaximalClient(config)
    with session(tmp_path / "ck") as s, pytest.raises(BudgetError, match="initial complete trial"):
        unit(config, tasks, s, client, rules=rule(2))
    assert not client.calls
    assert not list((tmp_path / "ck/requests").glob("*/*.json"))


@pytest.mark.parametrize("stop_after", [2, 7, 12])
def test_partial_trial_replay_does_not_reserve_saved_tokens_twice(tmp_path, stop_after):
    config, _, tasks = bounded_fixtures(tmp_path)
    rules = rule(2, post="proposal_rationale_confidence")
    config, _ = exact_trial_config(config, tasks, rules)
    reference_client = MaximalClient(config)
    with session(tmp_path / "reference") as s:
        expected = unit(config, tasks, s, reference_client, rules=rules)
    control = AllocationControl(config.checkpoint)
    first = MaximalClient(config, stop_control=control, stop_after=stop_after)
    with pytest.raises(PauseRequested), session(tmp_path / "resumed", control=control) as s:
        unit(config, tasks, s, first, rules=rules)
    second = MaximalClient(config)
    with session(tmp_path / "resumed", resume=True) as s:
        actual = unit(config, tasks, s, second, rules=rules)
        assert StudyLedger(s, config.budget.study_tokens).used == actual.tokens
    assert actual == expected
    assert first.calls + second.calls == reference_client.calls
    assert len(list((tmp_path / "resumed/trial_admissions").glob("*/*.json"))) == 1


def test_rule_driven_unanimity_skip_is_distinct_from_budget_omission(tmp_path):
    config, _, tasks = bounded_fixtures(tmp_path)
    rules = rule(2, revise="only_if_disagreement")
    config, _ = exact_trial_config(config, tasks, rules)
    with session(tmp_path / "ck") as s:
        result = unit(config, tasks, s, MaximalClient(config, fixed_digit=1), rules=rules)
    assert result.calls == 5
    assert result.execution.board_rounds_planned == 2
    assert result.execution.board_rounds_skipped_by_rule == 2
    assert result.execution.board_rounds_executed == result.execution.board_rounds_omitted_for_budget == 0


@pytest.mark.parametrize("bad", ["grid", "rationale", "truncated"])
def test_oversize_or_truncated_content_is_rejected_without_silent_clipping(tmp_path, bad):
    config, _, tasks = bounded_fixtures(tmp_path)
    rules = rule(1, post="proposal_rationale_confidence")
    config, _ = exact_trial_config(config, tasks, rules)
    with session(tmp_path / "ck") as s:
        result = unit(config, tasks, s, MaximalClient(config, bad=bad), rules=rules)
    assert result.invalid_calls == result.calls
    assert all(r.grid is None and r.rationale is None for r in result.records)
    assert result.execution.truncated_calls == (result.calls if bad == "truncated" else 0)
    receipt = read_checkpoint(next((tmp_path / "ck/responses").glob("*/*.json")))
    raw = json.loads(json.loads(receipt["response"]["text"])["choices"][0]["message"]["content"])
    if bad == "rationale":
        assert len(raw["rationale"]) == config.content.max_rationale_chars + 1


def test_arm_allowances_and_durable_usage_remain_separate(tmp_path):
    config, _, tasks = bounded_fixtures(tmp_path)
    with session(tmp_path / "ck") as s:
        results = [unit(config, tasks, s, MaximalClient(config), namespace=mode, mode=mode)
                   for mode in ("board", "independent", "no_peer")]
        assert StudyLedger(s, config.budget.study_tokens).used == sum(r.tokens for r in results)
    assert {r.allowance for r in results} == {config.budget.episode_tokens}
    assert all(r.tokens <= r.allowance for r in results)
    assert all(not p.read_record_ids for r in results[1:] for p in r.records)
    assert results[1].calls > 5


def test_public_preflight_ignores_test_answers_and_checks_all_rules(tmp_path):
    config, split, tasks = bounded_fixtures(tmp_path)
    data = tmp_path / "public/evaluation"
    data.mkdir(parents=True)
    for name, task in tasks.items():
        (data / (task.task_id + ".json")).write_text(json.dumps({
            "train": [p.model_dump() for p in task.train_pairs], "test": [{"input": task.test_input}]}))
    public = load_public_problems(data.parent, "evaluation", split, seed=31)
    original = preflight_report(config, split, public, seed=31)
    for path in data.glob("*.json"):
        payload = json.loads(path.read_text())
        payload["test"][0]["output"] = "deliberately invalid and unused final answer"
        path.write_text(json.dumps(payload))
    changed = preflight_report(config, split, load_public_problems(data.parent, "evaluation", split, seed=31), seed=31)
    assert changed == original
    assert original["feasible"] and original["rules_checked_per_task"] == 216
    assert sum(s["rules_checked"] for s in original["tasks"][0]["scenarios"]) == 216 * 3


def test_execution_rejects_incompatible_global_cap_before_outputs(tmp_path):
    config, _, tasks = bounded_fixtures(tmp_path)
    config = config.model_copy(update={"budget": config.budget.model_copy(update={
        "study_tokens": config.budget.episode_tokens})})
    client = MaximalClient(config)
    with pytest.raises(BudgetError, match="planned episode ceilings"):
        study.execute_phase(config, "evolve", root=tmp_path, tasks=tasks, client=client)
    assert not client.calls
    assert not (tmp_path / "study").exists()


def test_preflight_cli_is_offline_and_returns_failure_for_unaffordable_plan(tmp_path, monkeypatch, capsys):
    import sys
    config, split, tasks = bounded_fixtures(tmp_path)
    config = config.model_copy(update={"split_path": str(tmp_path / "split.json")})
    data = tmp_path / "public/evaluation"
    data.mkdir(parents=True)
    for task in tasks.values():
        (data / (task.task_id + ".json")).write_text(json.dumps({
            "train": [p.model_dump() for p in task.train_pairs], "test": [{"input": task.test_input}]}))
    monkeypatch.setattr(study, "load_config", lambda path: config)
    monkeypatch.setattr(study, "load_arc_tasks", lambda *a, **kw: pytest.fail("preflight loaded labels"))
    monkeypatch.setattr(study, "execute_phase", lambda *a, **kw: pytest.fail("preflight executed a study"))
    monkeypatch.setattr(study.SingleAttemptOpenRouter, "prepare", lambda *a: pytest.fail("preflight read credentials"))
    monkeypatch.setattr(sys, "argv", ["plan", "--config", "unused.toml", "--preflight", "--data-root", str(data.parent)])
    study.main()
    assert json.loads(capsys.readouterr().out)["feasible"]
    config = config.model_copy(update={"budget": config.budget.model_copy(update={"episode_tokens": 1})})
    with pytest.raises(SystemExit) as error:
        study.main()
    assert error.value.code == 2
    assert not json.loads(capsys.readouterr().out)["feasible"]
    assert not (tmp_path / "study").exists()


def test_v31_recovers_each_phase_and_preserves_champion_freeze(tmp_path):
    config, _, tasks = bounded_fixtures(tmp_path / "reference")
    bounded_fixtures(tmp_path / "resumed")
    expected_client = MaximalClient(config)
    actual_calls = []
    for phase in ("evolve", "validate", "evaluate"):
        expected = study.execute_phase(config, phase, root=tmp_path / "reference", tasks=tasks, client=expected_client)
        control = AllocationControl(config.checkpoint)
        first = MaximalClient(config, stop_control=control, stop_after=7)
        with pytest.raises(PauseRequested):
            study.execute_phase(config, phase, root=tmp_path / "resumed", tasks=tasks, client=first, control=control)
        second = MaximalClient(config)
        actual = study.execute_phase(config, phase, root=tmp_path / "resumed", tasks=tasks, client=second, resume=True)
        assert json.loads(actual.read_text()) == json.loads(expected.read_text())
        actual_calls.extend(first.calls + second.calls)
    assert actual_calls == expected_client.calls
    report = json.loads(actual.read_text())["budget_report"]
    assert all(a["execution"]["board_rounds_omitted_for_budget"] == 0 for a in report["arms"].values())
    assert all(a["execution"]["trials_started"] == a["execution"]["trials_completed"] for a in report["arms"].values())
    reused = MaximalClient(config)
    study.execute_phase(config, "evaluate", root=tmp_path / "resumed", tasks=tasks, client=reused, resume=True)
    assert not reused.calls


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_corrupt_admission_blocks_resume_and_provider_overrun_is_still_audited(tmp_path, damage):
    config, _, tasks = bounded_fixtures(tmp_path)
    control = AllocationControl(config.checkpoint)
    with pytest.raises(PauseRequested), session(tmp_path / "ck", control=control) as s:
        unit(config, tasks, s, MaximalClient(config, stop_control=control, stop_after=2))
    path = next((tmp_path / "ck/trial_admissions").glob("*/*.json"))
    if damage == "corrupt":
        path.write_text(path.read_text().replace('"checksum": "', '"checksum": "corrupted'))
    else:
        path.unlink()
    client = MaximalClient(config)
    with pytest.raises(CheckpointError, match="invalid checkpoint|no durable admission"), session(tmp_path / "ck", resume=True) as s:
        unit(config, tasks, s, client)
    assert not client.calls
    request = make_request(config, "test", hand_written_board(), seed=31, maximum=1000)
    response = MaximalClient(config).send(request["body"])
    with pytest.raises(BudgetError, match="reservation"):
        accounted_tokens(replace(response, prompt_tokens=response.prompt_tokens + 1,
                                 provider_token_usage={"api_attempts": 1}), request)
