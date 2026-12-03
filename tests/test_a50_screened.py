"""A50: the screen of never-used ARC tasks, the task selection, and the A49 comparison on the screened problems."""
from __future__ import annotations

import json
import pathlib
import threading

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from scripts.a40.analyze_a40 import clustered
from scripts.a48 import end_to_end as ee
from scripts.a49 import analyze_a49 as an49
from scripts.a50 import analyze_a50 as an
from scripts.a50 import candidates as cd
from scripts.a50 import screen as sc
from scripts.a50 import select_tasks as st
from scripts.group_structure_evolution import stable_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
RIGHT, WRONG = [[2, 2], [0, 0]], [[1, 1], [0, 0]]
LOCAL = all((ROOT / f"data/{d}").exists() for d in ("arc_agi_1/evaluation", "arc_agi_1/training", "arc_agi_2/training"))


def task(tid: str, index: int = 0) -> ArcTask:
    return ArcTask(task_id=tid, train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])], test_input=[[1, 1], [0, 0]],
                   test_output=RIGHT, test_index=index)


def scripted(pattern: dict[str, str], log: list):
    """pattern[problem] is a string of R/W, one per attempt in the order the calls arrive for that problem."""
    lock = threading.Lock(); n: dict[str, int] = {}

    def send(tk, messages, seed, schema, effort):
        with lock:
            k = n.get(tk.problem_id, 0); n[tk.problem_id] = k + 1; log.append((tk.problem_id, seed))
        grid = RIGHT if pattern[tk.problem_id][k] == "R" else WRONG
        text = json.dumps({"output": grid, "rationale": "r", "confidence": "high"})
        body = {"id": "x", "provider": "Fake", "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.001},
                "choices": [{"finish_reason": "stop", "message": {"content": text}}]}
        return text, body, 1
    return send


def ctx_for(pattern, log):
    c = sc.Ctx(); c.ms, c.salt = "luna", "a50screen"
    c.tasks = {p: task(p[:8], int(p[-2:])) for p in pattern}; c.send = scripted(pattern, log)
    c.ledger = ee.Ledger(None, (0.1, 0.5)); c.calls = []
    return c


def test_classes():
    R = lambda k, s, made=True: {"k": k, "solved": s, "made": made}  # noqa: E731
    assert sc.classify([R(0, 1), R(1, 1), R(2, 1)]) == "above_3of3"
    assert sc.classify([R(k, k == 4) for k in range(6)]) == "band"
    assert sc.classify([R(k, k in (0, 1, 5)) for k in range(6)]) == "band"
    assert sc.classify([R(k, k in (0, 1, 3, 5)) for k in range(6)]) == "above"
    assert sc.classify([R(k, False) for k in range(6)]) == "below"
    assert sc.classify([R(0, 1), R(1, 0), R(2, 1)]) == "unscreened"
    assert sc.classify([R(0, 1), R(1, 1), R(2, 1, made=False)]) == "unscreened"


def test_staged_screen_stops_at_three_of_three_and_never_queues_stage_two_twice(tmp_path):
    pattern = {"aaaaaaaa_00": "RRR", "bbbbbbbb_00": "RWWWWW", "cccccccc_00": "WWWWWW", "dddddddd_01": "RRWRRR", "eeeeeeee_00": "WWWRWW"}
    pattern.update({f"{i:08x}_00": "RRWWRW" for i in range(30)})
    log: list = []
    res = sc.run(ctx_for(pattern, log), sorted(pattern), None, 0.0, tmp_path, 16)
    made = {p: sum(r["made"] for r in rs) for p, rs in res.items()}
    assert made["aaaaaaaa_00"] == 3 and all(made[p] == 6 for p in pattern if p != "aaaaaaaa_00")
    cls = {p: sc.classify(rs) for p, rs in res.items()}
    assert cls["aaaaaaaa_00"] == "above_3of3" and cls["bbbbbbbb_00"] == "band" and cls["cccccccc_00"] == "below"
    assert cls["dddddddd_01"] == "above" and cls["eeeeeeee_00"] == "band" and cls["00000000_00"] == "band"
    seeds = [s for p, s in log if p == "bbbbbbbb_00"]
    assert sorted(seeds) == sorted(stable_seed("a50screen", "luna", "bbbbbbbb_00", k) for k in range(6))


def test_the_ceiling_leaves_problems_unscreened(tmp_path):
    pattern = {f"{i:08x}_00": "WWWWWW" for i in range(40)}
    log: list = []
    res = sc.run(ctx_for(pattern, log), sorted(pattern), 0.02, 0.0, tmp_path, 1)
    cls = [sc.classify(rs) for rs in res.values()]
    assert "unscreened" in cls and len(log) < 240 and all(len(rs) in (3, 6) for rs in res.values())


def test_selection_rule():
    def results(n_band, extra=0):
        r = {f"{i:08x}_00": {"class": "band", "source": "arc1" if i % 2 else "arc2t", "solved": 1 + i % 3} for i in range(n_band)}
        r.update({f"f{i:07x}_00": {"class": "above", "source": "arc1", "solved": 5} for i in range(extra)})
        return r
    big = st.choose("haiku", results(90, 5))
    assert len(big["band"]) == 90 and len(big["chosen"]) == 60 and big["sampled"] and big["status"] == "main run"
    assert big == st.choose("haiku", results(90, 5)) and len(big["pool_order"]) == 240
    assert all(p["pool"] < 4 for p in big["pool_order"]) and {p["problem_id"] for p in big["pool_order"]} == set(big["chosen"])
    mid = st.choose("luna", results(45))
    assert len(mid["chosen"]) == 45 and not mid["sampled"] and mid["chosen"]["00000001_00"]["solo"] == pytest.approx(2 / 6, abs=1e-4)
    small = st.choose("luna", results(29))
    assert small["chosen"] == {} and small["status"].startswith("stopped") and small["pool_order"] == []


def test_the_bootstrap_unit_is_the_arc_task():
    rows = [{"problem_id": "aaaaaaaa_00", "b_correct": True, "c_tb_correct": False}, {"problem_id": "aaaaaaaa_01", "b_correct": True, "c_tb_correct": False},
            {"problem_id": "bbbbbbbb_00", "b_correct": False, "c_tb_correct": False}, {"problem_id": "cccccccc_00", "b_correct": False, "c_tb_correct": True}]
    t = an.by_task(rows)
    assert [r["problem_id"] for r in t] == ["aaaaaaaa", "aaaaaaaa", "bbbbbbbb", "cccccccc"] and t[1]["problem"] == "aaaaaaaa_01"
    d = clustered(t, an49.d_of, 4000)
    assert d["mean"] == pytest.approx(0.25) and d["tasks_positive"] == 1 and d["tasks_negative"] == 1


@pytest.mark.skipif(not LOCAL, reason="needs the ARC data, which is not in the repository")
def test_registered_candidates_are_recomputed_exactly():
    reg = json.loads((ROOT / "docs/a50_data/candidates.json").read_text())
    now = cd.candidates()
    assert now == reg and reg["counts"]["candidate_tasks"] == {"arc1": 148, "arc2t": 233}
    assert reg["counts"]["candidate_problems"] == {"arc1": 151, "arc2t": 274}
    probs = sc.load_problems({p: s for p, s in list(reg["problems"].items())[:5] + list(reg["problems"].items())[-5:]})
    assert len(probs) == 10 and all(p.problem_id in reg["problems"] for p in probs.values())
