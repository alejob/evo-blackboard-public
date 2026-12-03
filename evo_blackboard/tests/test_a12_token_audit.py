"""Only fabricated A12 records; never recover usage by guessing price."""
import pytest

from evo_blackboard.analysis.a12_token_audit import audit


def fixtures():
    phases = {"propose": 25, "half_all_prc": 12, "blind_grid": 12}
    calls = [{"problem_id": "synthetic_00", "rep": 0, "phase": phase, "slot": i,
              "attempt": 0, "call_failed": False, "prompt_tokens": 100, "completion_tokens": 50}
             for phase, n in phases.items() for i in range(n)]
    rows = [{"problem_id": "synthetic_00", "rep": 0}]
    summary = {"agents": 25, "pools": 1, "calls": 49, "retried": 0,
               "arms": {"half_all_prc": [13, 12, "all", "proposal_rationale_confidence", "free"]}}
    return calls, rows, summary


def test_shared_proposals_are_attributed_but_invoice_is_counted_once():
    calls, rows, summary = fixtures()
    report = audit(calls, rows, summary, seed=31)
    assert report["study_log_usage"]["recorded_total_tokens"] == 49 * 150
    assert report["study_log_usage"]["total_tokens"] is None
    assert {r["recorded_total_tokens"] for r in report["attributed_arm_usage"].values()} == {25 * 150}
    assert all(r["unverified_counter_attempts"] == 25 for r in report["attributed_arm_usage"].values())


def test_zero_failure_cost_is_unknown_even_when_retry_succeeds():
    calls, rows, summary = fixtures()
    calls[0].update(call_failed=True, prompt_tokens=0, completion_tokens=0, is_retry_source=True)
    calls.append({**calls[0], "attempt": 1, "call_failed": False, "prompt_tokens": 100,
                  "completion_tokens": 50, "is_retry_source": False})
    summary["retried"] = 1
    report = audit(calls, rows, summary, seed=31)
    for arm in ("voting", "blackboard"):
        row = report["attributed_arm_usage"][arm]
        assert row["total_tokens"] is None
        assert row["recorded_subtotal_tokens"] == 25 * 150
        assert row["unknown_usage_attempts"] == 1


def test_missing_duplicate_and_unexpected_calls_fail_closed():
    calls, rows, summary = fixtures()
    for bad in (calls[:-1], calls + calls[:1], [{**calls[0], "rep": 99}] + calls[1:]):
        with pytest.raises(ValueError):
            audit(bad, rows, summary, seed=31)


def test_internal_retry_or_estimated_usage_is_never_certified():
    calls, rows, summary = fixtures()
    for call in calls:
        call.update(token_count_source="provider", api_attempts=1)
    proven = audit(calls, rows, summary, seed=31)
    assert proven["study_log_usage"]["total_tokens"] == 49 * 150
    calls[0]["api_attempts"] = 2
    assert audit(calls, rows, summary, seed=31)["study_log_usage"]["total_tokens"] is None
    calls[0].update(api_attempts=1, token_count_source="estimated")
    assert audit(calls, rows, summary, seed=31)["study_log_usage"]["total_tokens"] is None
