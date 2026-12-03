"""A32: the advocate on Haiku's banked pools. The two batch waves, the analysis, and (where the A30 runs are on disk)
the pool loader."""
from __future__ import annotations
import json, pathlib, threading

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.group_structure import _board_rules
from scripts.a12.curve_n import Sized
from scripts.a22.advocate import run_board
from scripts.a32.analyze_a32 import analyze, with_outcomes

ROOT = pathlib.Path(__file__).resolve().parents[1]
HAVE_RUNS = (ROOT / "runs/a30/curve10_arc1/calls.jsonl").exists() and (ROOT / "data").exists()
RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]


class Server:
    """Stands in for the batch endpoint: advocates get a case against the leader, deciders get the right grid."""
    def __init__(self):
        self.batches = []; self.lock = threading.Lock()

    def __call__(self, method, url, payload, key, timeout):
        with self.lock:
            if method == "POST":
                self.batches.append(payload); return {"id": f"b{len(self.batches)}", "status": "validating"}
            reqs = self.batches[int(url.rsplit("/b", 1)[1]) - 1]["requests"]
            results = []
            for r in reqs:
                advocate = "case_against" in json.dumps(r["body"].get("response_format"))
                text = (json.dumps({"case_against": "ZQX the rule fails on example 1", "better_alternative": 0}) if advocate
                        else json.dumps({"output": RIGHT, "rationale": "recolor", "confidence": "high"}))
                results.append({"custom_id": r["custom_id"], "error": None, "response": {"status_code": 200, "body": {
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 5, "cost": 0.001}}}})
            return {"id": url.rsplit("/", 1)[1], "status": "completed", "results": results, "usage": {"cost": 0.001 * len(reqs)}}


def units(n):
    posted = [{"grid": WRONG, "rationale": "copy", "confidence": "high", "exact": False}] * 3 + \
             [{"grid": RIGHT, "rationale": "recolor", "confidence": "low", "exact": True}] * 2
    return [{"set": "curve", "problem_id": "t_00", "rep": i, "source": "arc1", "posted": posted, "V": 0, "B": 0} for i in range(n)]


def test_the_advocates_go_out_as_one_wave_and_the_deciders_as_the_next(tmp_path, monkeypatch):
    from scripts.a32.advocate_bank import queue_wave, seed_parts
    from scripts.group_structure_evolution import LiveModel
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    task = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)
    server = Server(); quick = lambda s: threading.Event().wait(0.002)  # noqa: E731
    model = LiveModel("anthropic/claude-haiku-5.5", 64, None, 1.0, 1.0, extra_body={"top_p": None, "seed": None},
                      batch=dict(provider="anthropic", http=server, flush_seconds=0.15, max_hold_seconds=5.0, poll_seconds=0.01,
                                 tick_seconds=0.01, sleep=quick, cache=str(tmp_path / "cache"), sync_below=0))
    s = Sized(5, 10, "all", "deliberators", "proposal_rationale_confidence", "free"); rules = _board_rules(s)
    U = units(6); tasks = {"t_00": task}
    queue_wave(model, U, tasks, "medium", s, rules, "wave 1")
    assert [len(b["requests"]) for b in server.batches] == [6]                       # six advocates, nothing else
    queue_wave(model, U, tasks, "medium", s, rules, "wave 2")
    assert [len(b["requests"]) for b in server.batches] == [6, 24]                   # then four deciders a board
    assert all("ZQX the rule fails" in r["body"]["messages"][0]["content"] for r in server.batches[1]["requests"])   # they read the case
    calls: list = []
    rows = [run_board(model, task, u["posted"], seed_parts(u), {"unit": i}, "medium", s, rules, calls, parallel=True) for i, u in enumerate(U)]
    assert len(server.batches) == 2                                                  # the final read sends nothing
    assert len(calls) == 30 and sum(c["role"] == "advocate" for c in calls) == 6
    assert all(r["lead_count"] == 3 and not r["lead_correct"] and r["DA"]["board_correct"] for r in rows)


def test_analysis_tells_the_triggered_board_from_the_always_on_one():
    rows = []
    for t in range(6):   # trap task: consensus on a wrong answer; the advocate rescues half the pools, the plain board none
        for i in range(4):
            rows.append({"problem_id": f"trap{t}", "set": "curve", "V": 0, "B": 0, "lead_count": 4, "lead_correct": False, "DA": {"board_correct": i % 2 == 0}})
    for t in range(6):   # easy task without a consensus: the advocate board is wrong there, but it is not triggered
        for i in range(4):
            rows.append({"problem_id": f"easy{t}", "set": "curve", "V": 1, "B": 1, "lead_count": 2, "lead_correct": True, "DA": {"board_correct": False}})
    env = {**{f"trap{t}": "Trap" for t in range(6)}, **{f"easy{t}": "Easy" for t in range(6)}}
    R = with_outcomes(rows)
    assert sum(r["A"] for r in R if r["problem_id"].startswith("easy")) == 24        # no consensus: A is the plain board
    res = analyze(rows, env, draws=300)
    trap, easy = res["by_environment"]["Trap"], res["by_environment"]["Easy"]
    assert trap["A_minus_B"][0] == pytest.approx(0.5) and trap["consensus"]["D_minus_B_leader_wrong"][0] == pytest.approx(0.5)
    assert easy["A_minus_B"][0] == 0.0 and easy["D_always_on"][0] == 0.0 and easy["consensus_pools"] == 0
    assert res["go_indicator"]["met"] and res["go_indicator"]["estimate"][0] == pytest.approx(0.5)
    assert res["all"]["pools"] == 48 and res["all"]["consensus_pools"] == 24


@pytest.mark.skipif(not HAVE_RUNS, reason="needs the A30 runs and the ARC data on disk")
def test_haikus_banked_pools_rebuild_and_match_their_rows():
    from scripts.a32.common import haiku_pools
    U, tasks = haiku_pools()
    assert len(U) == 864 and len(tasks) == 158 and {u["set"] for u in U} == {"curve", "confirm"}
    assert all(len(u["posted"]) == 5 for u in U) and sum(u["set"] == "curve" for u in U) == 474
    committed = json.loads((ROOT / "docs/a32_data/haiku_task_classes.json").read_text())
    assert len(committed["env"]) == 158 and len(committed["trap"]) == 35
