"""A33: the three-role evolution on Haiku. The batch passes against a plain blocking run, the whole pipeline with
FakeModel, the analysis, and the thresholds on file."""
from __future__ import annotations
import json, pathlib, re, threading

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from scripts.a28.three_role_evolve import MIXED_START
from scripts.a33.three_role_haiku import run

ROOT = pathlib.Path(__file__).resolve().parents[1]
RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]


class Server:
    """Stands in for the batch endpoint: advocates get a case against the leader, everyone else gets the right grid."""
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


def world():
    """Two trap tasks (the wrong answer dominates the banked answers) and two easy ones (every banked answer right)."""
    def task(tid):
        return ArcTask(task_id=tid, train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)

    def answers(pid, n_right, n_wrong):
        return [{"grid": RIGHT if i < n_right else WRONG, "rationale": "r", "confidence": "high", "exact": i < n_right, "source": pid, "seed": i}
                for i in range(n_right + n_wrong)]
    envs = {"Trap": ["trapa_00", "trapb_00"], "Easy": ["easya_00", "easyb_00"], "Hill": []}
    tasks = {p: task(p[:-3]) for e in envs.values() for p in e}
    props = {p: answers(p, 2, 18) if p.startswith("trap") else answers(p, 20, 0) for p in tasks}
    return envs, tasks, props, {p: "arc1" for p in tasks}


def test_the_batch_passes_give_the_evolution_a_blocking_run_gives_and_cover_every_call(tmp_path, monkeypatch):
    from scripts.group_structure_evolution import LiveModel
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    server = Server(); quick = lambda s: threading.Event().wait(0.002)  # noqa: E731
    model = LiveModel("anthropic/claude-haiku-5.5", 64, None, 1.0, 1.0, extra_body={"top_p": None, "seed": None},
                      batch=dict(provider="anthropic", http=server, flush_seconds=0.3, max_hold_seconds=5.0, poll_seconds=0.01,
                                 tick_seconds=0.01, sleep=quick, cache=str(tmp_path / "cache"), sync_below=0))
    envs, tasks, props, src = world(); said: list = []; evals: list = []; gens: list = []; calls: list = []
    kw = dict(boards=6, generations=3, start=MIXED_START)
    res = run(model, envs, tasks, props, src, ["Trap", "Easy"], [1, 2, 3], deferred=True, calls=calls, evals_log=evals, gens_log=gens, say=said.append, **kw)
    n = len(server.batches)
    first = int(re.search(r"(\d+) calls queued", said[0]).group(1))
    assert first >= 6 * 6 * 5                                   # the first wave carries every population's plain boards at once
    assert sum("calls queued" in s for s in said) <= 2 * 3 + 1  # at most two waves a generation (boards and advocates, then deciders)
    assert len(evals) == 6 * 3 * 6 and len(gens) == 6 * 3 and not any(c["call_failed"] for c in calls)
    again = run(model, envs, tasks, props, src, ["Trap", "Easy"], [1, 2, 3], deferred=False, **kw)
    assert len(server.batches) == n                             # a blocking run over the same cache sends nothing new
    assert again == res                                         # and is the same evolution
    trap = [r for r in evals if r["env"] == "Trap"]
    assert all(r["V"] == 0 and r["B"] == 1 for r in trap if r["B"] is not None)      # voters fall into the trap, boards do not
    assert all(r["A"] == 1 for r in trap if r["A"] is not None)
    assert any(r["consensus"] and r["tokens"].get("A") for r in trap)                # the advocate ran where the answers agreed


def test_an_open_circuit_breaker_ends_the_run_before_any_board_is_read(tmp_path, monkeypatch):
    from scripts.group_structure_evolution import LiveModel
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    server = Server(); quick = lambda s: threading.Event().wait(0.002)  # noqa: E731
    model = LiveModel("anthropic/claude-haiku-5.5", 64, None, 1.0, 1.0, extra_body={"top_p": None, "seed": None},
                      batch=dict(provider="anthropic", http=server, flush_seconds=0.3, max_hold_seconds=5.0, poll_seconds=0.01,
                                 tick_seconds=0.01, sleep=quick, cache=str(tmp_path / "cache"), sync_below=0))
    envs, tasks, props, src = world(); evals: list = []
    model.client.dispatcher("anthropic/claude-haiku-5.5").tripped = True
    with pytest.raises(SystemExit, match="circuit breaker"):
        run(model, envs, tasks, props, src, ["Trap", "Easy"], [1, 2], boards=6, generations=3, start=MIXED_START, deferred=True,
            evals_log=evals, say=lambda m: None)
    assert not evals and not server.batches                    # nothing read, nothing sent


def test_pipeline_with_fakemodel_and_the_analysis(tmp_path):
    from scripts.a33.analyze_a33 import analyze
    from scripts.group_structure_evolution import FakeModel
    envs, tasks, props, src = world(); evals: list = []; gens: list = []; calls: list = []
    seeds = [11, 12, 13, 14]
    res = run(FakeModel(), envs, tasks, props, src, ["Trap", "Easy"], seeds, boards=8, generations=5, calls=calls, evals_log=evals, gens_log=gens)
    assert len(res) == 8 and all(len(p["history_share"]) == 5 for p in res)
    assert all(g["share"]["selection"]["V"] == 1.0 for g in gens if g["gen"] == 0)   # every group starts as a pure voter
    (tmp_path / "summary.json").write_text(json.dumps({"model": "fake", "populations": res, "failed_after_retry": 0}))
    (tmp_path / "gens.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gens))
    (tmp_path / "evals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in evals))
    out = analyze(tmp_path, draws=200)
    assert out["seeds"] == seeds and set(out["P1_board"]) >= {"estimate", "T", "met"} and out["P1_board"]["T"] == 0.172
    assert out["Trap"]["S_board"][0] > out["Easy"]["S_board"][0]                     # the board spreads where voters are trapped
    assert out["live_payoff"]["Trap"]["board_records"] == 4 * 5 * 8


def test_thresholds_on_file_are_the_ones_the_analysis_uses():
    from scripts.a33 import analyze_a33
    t = json.loads((ROOT / "docs/a33_data/thresholds.json").read_text())
    assert (t["P1_board"]["T_null_97_5"], t["P2_advocate_given_board"]["T_null_97_5"]) == (analyze_a33.T1, analyze_a33.T2)
    assert t["environments"] == ["Trap", "Easy"] and t["seeds"] == 24 and t["boards_per_generation"] == 36 and t["generations"] == 12
    assert t["P1_board"]["power_bank"] >= 0.8 and t["P2_advocate_given_board"]["power_bank"] >= 0.8   # the bar A32 registered
