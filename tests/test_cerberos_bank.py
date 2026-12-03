"""Answer reuse for a local model: the bank built from curve runs, pools drawn from it, and the three-role evolution
run from it, including a restart that is answered wholly from the proxy's cache."""
from __future__ import annotations
import json, pathlib, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evo_blackboard.benchmarks.arc_agi import DEFAULT_DATA_ROOT, ArcPair, ArcTask
from scripts.a28.three_role_evolve import MIXED_START
from scripts.cerberos import bank as bank_mod
from scripts.cerberos.three_role_endpoint import run
from scripts.group_structure_evolution import FakeModel, bank_pool, draw_pools

ROOT = pathlib.Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not (DEFAULT_DATA_ROOT / "evaluation").is_dir(), reason="needs the local ARC-AGI-1 dataset")
RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]


def call(pid, seed, grid, exact, **kw):
    return {"phase": "propose", "problem_id": pid, "seed": seed, "grid": grid, "exact": exact, "call_failed": False,
            "rationale": "r", "confidence": "high", **kw}


def test_the_bank_keeps_successful_solo_answers_and_classifies_the_tasks(tmp_path):
    a, b = tmp_path / "curve10_arc1", tmp_path / "curve10_arc2"; a.mkdir(); b.mkdir()
    rows = [call("trap_00", i, WRONG, False) for i in range(18)] + [call("trap_00", 100 + i, RIGHT, True) for i in range(2)]
    rows += [call("easy_00", i, RIGHT, True) for i in range(20)] + [call("few_00", i, RIGHT, True) for i in range(3)]
    rows += [call("easy_00", 900, None, False, call_failed=True), call("easy_00", 901, RIGHT, True, is_retry_source=True),
             call("easy_00", 902, RIGHT, True, from_bank="x"), {"phase": "half_all_prc", "problem_id": "easy_00", "seed": 5, "grid": RIGHT, "exact": True, "call_failed": False}]
    (a / "calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (b / "calls.jsonl").write_text("".join(json.dumps(call("hard_00", i, [[i % 10, i // 10]], False)) + "\n" for i in range(12)))
    bank, bench = bank_mod.gather([("arc1", a), ("arc2", b)])
    assert {p: len(v) for p, v in bank.items()} == {"trap_00": 20, "easy_00": 20, "few_00": 3, "hard_00": 12}   # failures, retries, board calls and bank draws left out; "hard" has twelve different wrong answers
    res = bank_mod.write(tmp_path / "bank", bank, bench)
    assert res["env"] == {"trap_00": "Trap", "easy_00": "Easy", "hard_00": "Hard"} and res["left_out_fewer_than_min_answers"] == ["few_00"]
    assert res["benchmark"]["hard_00"] == "arc2" and res["proposals_on_file"] == 55
    again, cls = bank_mod.read(tmp_path / "bank")
    assert again["trap_00"][0]["source"] == "curve10_arc1" and cls["env"] == res["env"]
    (b / "calls.jsonl").write_text(json.dumps(call("trap_00", 1, WRONG, False)) + "\n")
    with pytest.raises(SystemExit, match="both benchmarks"):
        bank_mod.gather([("arc1", a), ("arc2", b)])


def task(tid):
    return ArcTask(task_id=tid, train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]], test_output=RIGHT)


def answers(pid, n_right, n_wrong):
    return [{"problem_id": pid, "grid": RIGHT if i < n_right else WRONG, "rationale": "r", "confidence": "high", "exact": i < n_right, "source": "curve", "seed": i}
            for i in range(n_right + n_wrong)]


def test_a_pool_drawn_from_the_bank_makes_no_call_and_is_the_same_draw_every_time():
    t = task("ta"); bank = {t.problem_id: answers(t.problem_id, 6, 24)}; log: list = []
    pools = draw_pools(None, [t], 2, seed=1, stage="g0", effort="medium", calls_log=log, concurrency=4, pool_size=10, bank=bank)   # model None: nothing is called
    again = draw_pools(None, [t], 2, seed=1, stage="g0", effort="medium", calls_log=[], concurrency=4, pool_size=10, bank=bank)
    assert pools == again and set(pools) == {(t.problem_id, 0), (t.problem_id, 1)} and len(log) == 20
    p0 = pools[(t.problem_id, 0)]
    assert [c["slot"] for c in p0] == list(range(10)) and len({c["seed"] for c in p0}) == 10                # ten different banked answers
    assert all(c["phase"] == "propose" and c["from_bank"] == "curve" and c["completion_tokens"] == 0 and not c["call_failed"] for c in p0)
    assert pools[(t.problem_id, 0)] != pools[(t.problem_id, 1)]
    assert draw_pools(None, [t], 1, seed=1, stage="g1", effort="medium", calls_log=[], concurrency=4, pool_size=10, bank=bank) != {(t.problem_id, 0): p0}
    with pytest.raises(SystemExit, match="banked answers"):
        bank_pool(bank, t, 31, seed=1, stage="g0", rep=0)


def world():
    envs = {"Trap": ["trapa_00", "trapb_00"], "Easy": ["easya_00", "easyb_00"], "Hill": []}
    tasks = {p: task(p[:-3]) for e in envs.values() for p in e}
    props = {p: answers(p, 2, 18) if p.startswith("trap") else answers(p, 20, 0) for p in tasks}
    return envs, tasks, props, {p: "arc1" for p in tasks}


def test_three_roles_from_a_bank_side_by_side_equals_one_at_a_time():
    envs, tasks, props, src = world(); kw = dict(tag=990, boards=6, generations=4, start=MIXED_START)
    ev1: list = []; ev2: list = []
    one = run(FakeModel(), envs, tasks, props, src, ["Trap", "Easy"], [1, 2, 3], evals_log=ev1, **kw)
    many = run(FakeModel(), envs, tasks, props, src, ["Trap", "Easy"], [1, 2, 3], board_workers=8, evals_log=ev2, **kw)
    assert one == many and len(ev1) == len(ev2) == 6 * 4 * 6
    assert all(len(p["history_share"]) == 4 for p in one)


class RoleServer:
    """A stand-in model server that answers advocates with a case and everyone else with the right grid."""
    def __init__(self):
        self.count = 0; outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): return

            def do_POST(self):   # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); outer.count += 1
                advocate = "case_against" in json.dumps(body.get("response_format"))
                text = (json.dumps({"case_against": "the rule fails on example 1", "better_alternative": 0}) if advocate
                        else json.dumps({"output": RIGHT, "rationale": "recolor", "confidence": "high"}))
                data = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 9, "completion_tokens": 5}}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H); self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


def test_a_restarted_run_is_answered_from_the_proxys_cache(tmp_path, monkeypatch):
    from scripts.cerberos.proxy import serve
    from scripts.group_structure_evolution import LiveModel
    monkeypatch.setenv("LOCAL_KEY", "unused")
    servers = [RoleServer(), RoleServer()]
    proxy, router, _ = serve("127.0.0.1:0", [s.url for s in servers], cap=8, cache=str(tmp_path / "cache"), status_seconds=0, log=lambda m: None)
    endpoint = f"http://127.0.0.1:{proxy.server_address[1]}/v1/chat/completions"
    envs, tasks, props, src = world(); kw = dict(tag=991, boards=6, generations=3, start=MIXED_START, board_workers=8)

    def go():
        model = LiveModel("m", 64, None, 1.0, 1.0, endpoint=endpoint, api_key_env="LOCAL_KEY", extra_body={"reasoning": None})
        calls: list = []
        return run(model, envs, tasks, props, src, ["Trap", "Easy"], [1, 2], calls=calls, **kw), calls
    first, calls1 = go(); sent = sum(s.count for s in servers)
    assert sent == len(calls1) > 100 and not any(c["call_failed"] for c in calls1)
    second, calls2 = go()
    assert second == first and len(calls2) == len(calls1)
    assert sum(s.count for s in servers) == sent and router.snapshot()["cache_hits"] == sent     # nothing reached a model the second time


@needs_data
def test_evolution_script_runs_from_a_bank(tmp_path):
    from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
    from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
    from scripts.group_structure_evolution import one_call, stable_seed
    split = json.loads((ROOT / "scripts/a10/curve_arc1.json").read_text())["evolution_pool"][:3]
    by_id = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    rows = []
    for pid in split:
        for i in range(30):
            r = one_call(FakeModel(), by_id[pid], render_proposer_prompt(by_id[pid]), proposer_schema(by_id[pid]), "medium", stable_seed("fakebank", pid, i), {"phase": "propose"}, [])
            rows.append({"problem_id": pid, "benchmark": "arc1", "grid": r["grid"], "rationale": r["rationale"], "confidence": r["confidence"], "exact": r["exact"], "source": "fake", "seed": r["seed"]})
    out = ROOT / "runs" / f"_test_bank_{tmp_path.name}"; (out / "bank").mkdir(parents=True)
    try:
        (out / "bank" / "bank.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out / "split.json").write_text(json.dumps({"evolution_pool": split}))
        rel = out.relative_to(ROOT)
        p = subprocess.run([sys.executable, "scripts/group_structure_evolution.py", "--mode", "fake", "--replicate-seed", "5", "--generations", "2",
                            "--split", str(rel / "split.json"), "--proposal-bank", str(rel / "bank"), "--initial", "voters", "--ranking", "current_generation",
                            "--out", str(rel / "evo")], cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-2000:]
        gens = [json.loads(line) for line in open(out / "evo" / "generations.jsonl")]
        assert len(gens) == 2 and all(g["reconciliation"]["ok"] for g in gens)
        calls = [json.loads(line) for line in open(out / "evo" / "calls.jsonl")]
        props = [c for c in calls if c["phase"] == "propose"]
        assert len(props) == 2 * 3 * 2 * 10 and all(c["from_bank"] == "fake" and c["completion_tokens"] == 0 for c in props)
        assert json.loads((out / "evo" / "manifest.json").read_text())["proposal_bank"]["folder"] == str(rel / "bank")
    finally:
        import shutil
        shutil.move(str(out), str(tmp_path / "moved_out"))
