"""Synthetic-only checks for v3.2: full wire-byte reservation and operational
episode concurrency that leaves every scientific output unchanged."""
from dataclasses import replace
import json

import pytest

from evo_blackboard.analysis.board_rules_preflight import preflight_report
from evo_blackboard.experiments import board_rules_study as study
from evo_blackboard.experiments.board_rules import hand_written_board
from evo_blackboard.genomes.board_rules_study import BoardStudyConfig
from evo_blackboard.orchestration.board_rules import BudgetError, StudyLedger, make_request, render
from evo_blackboard.tests.test_board_rules_complete_trials import MaximalClient
from evo_blackboard.tests.test_board_rules_recovery import fixtures, session


def v32_fixtures(root):
    legacy, split, tasks = fixtures(root)
    payload = legacy.model_dump()
    payload.update(protocol="board_rules_v3.2.0", condition_id="synthetic_v32")
    payload["budget"]["prompt_reservation"] = "wire_utf8_bytes_plus_512"
    payload["content"]["max_rationale_chars"] = 30
    config = BoardStudyConfig.model_validate(payload)
    report = preflight_report(config, split, {k: study.public_problem(v) for k, v in tasks.items()}, seed=31)
    payload["budget"].update(episode_tokens=report["minimum_episode_tokens"], study_tokens=20_000_000)
    return BoardStudyConfig.model_validate(payload), split, tasks


class FullByteClient(MaximalClient):
    """Spend the exact v3.2 reservation: every wire byte plus the 512 pad."""
    def send(self, body):
        response = super().send(body)
        p = len(json.dumps(body, sort_keys=True).encode()) + 512
        c = body["max_tokens"]
        envelope = json.loads(response.text)
        envelope["usage"] = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
        return replace(response, text=json.dumps(envelope), prompt_tokens=p, completion_tokens=c,
                       provider_token_usage={"api_attempts": 1, "wire_response_json": 1,
                                             "total_tokens": p + c, "reasoning_tokens": c // 2})


def test_v32_reserves_full_wire_bytes_and_rejects_the_scaled_rule(tmp_path):
    config, _, tasks = v32_fixtures(tmp_path)
    rules = hand_written_board()
    prompt = render(study.public_problem(tasks["e_00"]), rules, [], board_round=False, config=config)
    request = make_request(config, prompt, rules, seed=1, maximum=config.worker.max_completion_tokens)
    assert request["prompt_reserve"] == len(json.dumps(request["body"], sort_keys=True).encode()) + 512
    bad = config.model_dump()
    bad["budget"]["prompt_reservation"] = "wire_utf8_three_quarters_plus_512"
    with pytest.raises(ValueError):
        BoardStudyConfig.model_validate(bad)


def test_episode_concurrency_changes_no_published_result(tmp_path):
    config, _, tasks = v32_fixtures(tmp_path / "sequential")
    v32_fixtures(tmp_path / "concurrent")
    for phase in ("evolve", "validate", "evaluate"):
        a = study.execute_phase(config, phase, root=tmp_path / "sequential", tasks=tasks, client=FullByteClient(config))
        b = study.execute_phase(config, phase, root=tmp_path / "concurrent", tasks=tasks,
                                client=FullByteClient(config), episode_concurrency=4)
        assert json.loads(a.read_text()) == json.loads(b.read_text())


def test_concurrency_bounds_are_enforced():
    with pytest.raises(ValueError):
        study.run_episodes([1], lambda job: job, 0)
    with pytest.raises(ValueError):
        study.run_episodes([1], lambda job: job, 9)
    assert study.run_episodes([3, 1, 2], lambda job: job * 2, 3) == [6, 2, 4]


def test_first_failure_stops_new_episodes_and_surfaces_the_real_error():
    started = []

    def run(job):
        started.append(job)
        if job == 0:
            raise BudgetError("boom")
        return job

    with pytest.raises(BudgetError):
        study.run_episodes(list(range(50)), run, 2)
    assert len(started) < 50


def test_in_flight_trials_cannot_jointly_exceed_the_study_ceiling(tmp_path):
    config, _, _ = v32_fixtures(tmp_path)
    with session(tmp_path / "ledger") as active:
        ledger = StudyLedger(active, 1_000)
        ledger.admit_trial("a", 600)
        with pytest.raises(BudgetError):
            ledger.admit_trial("b", 600)
        ledger.admit_trial("a", 700)          # the same episode replaces its own hold
        ledger.release("a")
        ledger.admit_trial("b", 600)
