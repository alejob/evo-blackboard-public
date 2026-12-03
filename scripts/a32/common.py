"""A32 shared pieces: Claude Haiku 5.5's banked natural pools and its task classes.

  haiku_pools()   A30's natural 10-agent pools for Haiku: the reward curve (158 tasks x 3 pools) and the confirmation
                  pools (39 tasks x 10). Each pool is 10 blind answers; the first five are the ones the 5 + 5 boards
                  posted. Every pool is rebuilt from the call logs and checked against the run's committed rows
                  (voting among 10, and the number of correct answers), or the loader refuses.
  haiku_bank()    every successful proposer-format answer Haiku has given on the 158 tasks, in A17's record format.
  task_classes()  A25's classification (3,000 random 5-answer boards per task) and A28's environments, on that bank."""
from __future__ import annotations

import collections
import glob
import json
import pathlib

from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote

ROOT = pathlib.Path(__file__).resolve().parents[2]
LISTS = ("arc1", "arc1_mid", "arc2")
SOURCE_OF = {"arc1": "arc1", "arc1_mid": "arc1", "arc2": "arc2"}
SETS = {"curve": "curve10", "confirm": "confirm10"}
N_POSTED, N_POOL = 5, 10


def arc_tasks() -> dict:
    a1 = {t.problem_id: t for t in load_arc_tasks("evaluation")}
    a2 = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=ROOT / "data/arc_agi_2")}
    return {"arc1": a1, "arc2": a2}


def _jsonl(path) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def haiku_pools(runs: str = "runs/a30", limit: int | None = None) -> tuple[list[dict], dict]:
    """(units, tasks). A unit: {set, problem_id, rep, source, posted (5 answers, with correctness), V, B}."""
    arc = arc_tasks(); units = []; tasks = {}
    for set_name, prefix in SETS.items():
        for lst in LISTS:
            d = ROOT / runs / f"{prefix}_{lst}"; src = SOURCE_OF[lst]
            rows = {(r["problem_id"], r["rep"]): r for r in _jsonl(d / "rows.jsonl")}
            props: dict = collections.defaultdict(dict)
            for c in _jsonl(d / "calls.jsonl"):
                if c.get("phase") == "propose" and not c.get("is_retry_source") and c["slot"] < N_POOL:
                    props[(c["problem_id"], c["rep"])][c["slot"]] = c
            if set(props) != set(rows):
                raise SystemExit(f"{d.name}: pools in the call log ({len(props)}) and in the rows ({len(rows)}) differ; refusing to run")
            for key in sorted(rows):
                pid, rep = key; slots = props[key]; task = arc[src][pid]; row = rows[key]
                if len(slots) != N_POOL:
                    raise SystemExit(f"{d.name} {key}: {len(slots)} of {N_POOL} proposals on file; refusing to run")
                grids = [slots[i].get("grid") for i in range(N_POOL)]
                if (plurality_vote(grids)[0] == task.test_output) != bool(row["voting"]) or sum(g == task.test_output for g in grids) != row["k_all"]:
                    raise SystemExit(f"{d.name} {key}: the rebuilt pool does not match the committed row; refusing to run")
                tasks[pid] = task
                units.append({"set": set_name, "problem_id": pid, "rep": rep, "source": src,
                              "posted": [{"grid": slots[i].get("grid"), "rationale": slots[i].get("rationale"),
                                          "confidence": slots[i].get("confidence"), "exact": bool(slots[i].get("exact"))}
                                         for i in range(N_POSTED)],
                              "V": int(bool(row["voting"])), "B": int(bool(row["half_all_prc"]))})
    units.sort(key=lambda u: (u["set"], u["problem_id"], u["rep"]))
    return (units[:limit] if limit else units), tasks


def haiku_bank(runs: str = "runs/a30") -> dict[str, list[dict]]:
    """Every successful proposer-format answer on file, by task (A17's load_proposals, on Haiku's runs)."""
    out: dict[str, list[dict]] = collections.defaultdict(list)
    dirs = sorted(glob.glob(str(ROOT / runs / "curve*_arc*"))) + sorted(glob.glob(str(ROOT / runs / "confirm10_arc*"))) \
        + sorted(glob.glob(str(ROOT / runs / "evo10_r2" / "*_seed*")))
    for d in dirs:
        f = pathlib.Path(d) / "calls.jsonl"
        if not f.exists():
            continue
        for c in _jsonl(f):
            if c.get("phase") != "propose" or c["call_failed"] or c.get("is_retry_source") or c.get("grid") is None:
                continue
            out[c["problem_id"]].append({"grid": c["grid"], "rationale": c.get("rationale"), "confidence": c.get("confidence"),
                                         "exact": bool(c["exact"]), "source": pathlib.Path(d).name, "seed": c["seed"]})
    return out


def task_classes(bank: dict[str, list[dict]]) -> dict:
    """A25's rule (trap: P(wrong 3-of-5 consensus) >= 0.30; reliable: P(consensus) >= 0.50 and P(wrong) <= 0.02) and A28's
    environments (Trap; Easy: solo rate above 0.5; Hill: 0.05 to 0.5; Hard: below 0.05; trap tasks excluded from the rest)."""
    from scripts.a25.trap_payoff import classify
    cls = classify(bank)
    solo = {p: sum(q["exact"] for q in ps) / len(ps) for p, ps in bank.items()}
    trap = sorted(p for p in cls if cls[p]["p_wrong_consensus"] >= 0.30)
    reliable = sorted(p for p in cls if cls[p]["p_consensus"] >= 0.50 and cls[p]["p_wrong_consensus"] <= 0.02)
    env = {p: "Trap" if p in trap else ("Easy" if solo[p] > 0.5 else ("Hill" if solo[p] >= 0.05 else "Hard")) for p in cls}
    return {"classification": cls, "solo": {p: round(s, 4) for p, s in solo.items()}, "trap": trap, "reliable": reliable, "env": env}
