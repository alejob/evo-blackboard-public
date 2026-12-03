"""A46 post hoc (registered after an unregistered descriptive look, before any interval was computed): do A43's group and
A46's one continuing judge differ in how their success is distributed across tasks, not just on average?

Registration: docs/exploratory_a46_distribution_posthoc_2026-10-29.md.

    python scripts/a46/distribution_posthoc.py --runs runs/a46/luna runs/a46/haiku --out docs/a46_data/distribution_posthoc.json

Arms (one 0/1 outcome per board): G = A43's deep board (`deep_board_correct`), C = the one-context judge's final answer
(`final_correct`), L = A41's long judge (`long_correct`), T1 = the one-context judge's turn 1 (`turn1_correct`, used only
for the complementarity reference pair).

Per arm, with p_t its accuracy on task t, every task weighted equally (each set has the same number of boards on every
task, so task-weighted and board-weighted means coincide):
  concentration   1 - mean_t[p_t(1 - p_t)] / [pbar(1 - pbar)], pbar = mean_t p_t; equal to Var_t(p_t) / [pbar(1 - pbar)],
                  the share of the arm's success variance lying between tasks; 1 = every task all-or-nothing. Defined as 1
                  when pbar is 0 or 1 (every task then is all-or-nothing); such resamples are counted and reported.
  concentration_corrected   the same with each p_t(1 - p_t) multiplied by n/(n - 1), n the task's boards (descriptive
                  sensitivity: removes the finite-board floor of about 1/n; it can fall below 0).
  all_solved, never_solved  the share of tasks solved on every board, on no board
  within          mean_t p_t(1 - p_t)

Task-clustered bootstrap: the resampling scheme of scripts/a40/analyze_a40.clustered (resample whole tasks with
replacement from the sorted task list, random.Random(20261026), 10,000 draws, interval = sorted draws at
int(0.025 * draws) and int(0.975 * draws) - 1). `clustered` takes only a per-row function, so the task-level statistics
here use `task_bootstrap`, which draws exactly the same tasks as `clustered` would, draw for draw; every statistic is
computed on the same resamples (paired). The registered A46 primary (G minus C accuracy) is recomputed as a check."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import SEED  # noqa: E402

ARMS = {"G": "deep_board_correct", "C": "final_correct", "L": "long_correct", "T1": "turn1_correct"}
DIFF_PAIRS = (("G", "C"), ("G", "L"), ("C", "L"))
COMPLEMENT_PAIRS = (("G", "C"), ("G", "L"), ("T1", "C"))
ARM_STATS = ("accuracy", "concentration", "concentration_corrected", "all_solved", "never_solved", "within")
PRIMARY_SETS = (("luna", "natural"), ("haiku", "natural"))


# ---- per-task summaries and statistics --------------------------------------------------------------------------

def summarize_task(rows: list[dict]) -> dict:
    """One task: its board count, each arm's successes, and each complementarity pair's joint counts."""
    s = {a: sum(bool(r[f]) for r in rows) for a, f in ARMS.items()}
    joint = {}
    for a, b in COMPLEMENT_PAIRS:
        fa, fb = ARMS[a], ARMS[b]
        joint[f"{a},{b}"] = {"both": sum(bool(r[fa]) and bool(r[fb]) for r in rows),
                             "a_only": sum(bool(r[fa]) and not bool(r[fb]) for r in rows),
                             "b_only": sum(bool(r[fb]) and not bool(r[fa]) for r in rows),
                             "neither": sum(not bool(r[fa]) and not bool(r[fb]) for r in rows)}
    return {"n": len(rows), "s": s, "joint": joint}


def concentration(ps: list[float], ns: list[int] | None = None, corrected: bool = False) -> tuple[float, bool]:
    """(concentration, degenerate). ps are task accuracies, equally weighted; ns their board counts (needed if corrected)."""
    pbar = sum(ps) / len(ps)
    tot = pbar * (1 - pbar)
    if tot <= 0:
        return 1.0, True
    if corrected:
        within = sum(p * (1 - p) * n / (n - 1) for p, n in zip(ps, ns)) / len(ps)
    else:
        within = sum(p * (1 - p) for p in ps) / len(ps)
    return 1 - within / tot, False


def arm_stats(tasks: list[dict], arm: str) -> dict:
    ps = [t["s"][arm] / t["n"] for t in tasks]
    ns = [t["n"] for t in tasks]
    conc, _ = concentration(ps)
    conc_c, _ = concentration(ps, ns, corrected=True)
    return {"accuracy": sum(t["s"][arm] for t in tasks) / sum(ns), "concentration": conc, "concentration_corrected": conc_c,
            "all_solved": sum(p == 1 for p in ps) / len(ps), "never_solved": sum(p == 0 for p in ps) / len(ps),
            "within": sum(p * (1 - p) for p in ps) / len(ps)}


def complement_stats(tasks: list[dict], a: str, b: str) -> dict:
    j = [t["joint"][f"{a},{b}"] for t in tasks]
    n = sum(t["n"] for t in tasks)
    acc_a = sum(t["s"][a] for t in tasks) / n
    acc_b = sum(t["s"][b] for t in tasks) / n
    either = sum(x["both"] + x["a_only"] + x["b_only"] for x in j) / n
    return {"a_only_share": sum(x["a_only"] for x in j) / n, "b_only_share": sum(x["b_only"] for x in j) / n,
            "either": either, "oracle_gain": either - max(acc_a, acc_b)}


def all_stats(tasks: list[dict]) -> dict[str, float]:
    """Every bootstrapped statistic of one set, flat, on one (re)sample of tasks."""
    out: dict[str, float] = {}
    per = {a: arm_stats(tasks, a) for a in ("G", "C", "L")}
    for a, st in per.items():
        for k, v in st.items():
            out[f"arm.{a}.{k}"] = v
    for a, b in DIFF_PAIRS:
        for k in ARM_STATS:
            out[f"diff.{a}-{b}.{k}"] = per[a][k] - per[b][k]
    for a, b in COMPLEMENT_PAIRS:
        for k, v in complement_stats(tasks, a, b).items():
            out[f"comp.{a},{b}.{k}"] = v
    return out


# ---- bootstrap ---------------------------------------------------------------------------------------------------

def task_bootstrap(by_task: dict, stat: Callable[[list], dict[str, float]], draws: int, seed: int = SEED) -> dict:
    """Point estimates and 95% intervals of every key of stat(list of task items), resampling whole tasks with
    replacement exactly as scripts/a40/analyze_a40.clustered does (same seed, same draw order, same percentiles)."""
    tasks = sorted(by_task)
    rng = random.Random(seed)
    est = collections.defaultdict(list)
    for _ in range(draws):
        pick = [by_task[tasks[rng.randrange(len(tasks))]] for _ in tasks]
        for k, v in stat(pick).items():
            est[k].append(v)
    point = stat([by_task[t] for t in tasks])
    out = {}
    for k, v in point.items():
        e = sorted(est[k])
        out[k] = {"est": v, "ci95": [e[int(0.025 * draws)], e[int(0.975 * draws) - 1]]}
    return out


# ---- readings ----------------------------------------------------------------------------------------------------

def side(ci: list[float]) -> str:
    lo, hi = ci
    return "above 0" if lo > 0 else "below 0" if hi < 0 else "spans 0"


def primary_reading(sides: dict[str, str]) -> str:
    """sides: the G - C concentration interval's side on each primary set."""
    vals = list(sides.values())
    if all(s == "above 0" for s in vals):
        return ("the group is steadier than one continuing agent at matched average accuracy: a distributional "
                "difference A46's average test missed, as the jury theorem predicts")
    if all(s == "spans 0" for s in vals) or all(s == "below 0" for s in vals):
        return "no distributional advantage detected; the descriptive pattern does not survive"
    return "mixed, reported model by model"


def prediction_outcome(gl: dict[str, dict]) -> str:
    """gl: the G - L concentration difference ({est, ci95}) on each primary set."""
    if all(side(v["ci95"]) == "above 0" for v in gl.values()):
        return "held (G - L concentration interval above 0 on both natural sets)"
    if all(v["est"] > 0 for v in gl.values()):
        return "direction as predicted on both natural sets, not distinguished on at least one"
    return "not supported"


# ---- driver ------------------------------------------------------------------------------------------------------

def r4(x: float) -> float:
    return round(x, 4)


def one_set(rows: list[dict], draws: int) -> dict:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["problem_id"]].append(r)
    by_task = {t: summarize_task(v) for t, v in groups.items()}
    boot = task_bootstrap(by_task, all_stats, draws)
    rnd = lambda d: {"est": r4(d["est"]), "ci95": [r4(d["ci95"][0]), r4(d["ci95"][1])]}  # noqa: E731
    # resamples on which an arm's pbar is 0 or 1 (concentration set to 1 by convention), per arm: same draws again
    tasks = sorted(by_task); rng = random.Random(SEED); degen_draws = collections.Counter({a: 0 for a in ("G", "C", "L")})
    for _ in range(draws):
        pick = [by_task[tasks[rng.randrange(len(tasks))]] for _ in tasks]
        for a in ("G", "C", "L"):
            n = sum(t["n"] for t in pick); s = sum(t["s"][a] for t in pick)
            degen_draws[a] += s in (0, n)
    n_t = {len(v) for v in groups.values()}
    out = {"boards": len(rows), "tasks": len(groups), "boards_per_task": sorted(n_t),
           "arms": {a: {k: rnd(boot[f"arm.{a}.{k}"]) for k in ARM_STATS} for a in ("G", "C", "L")},
           "arm_counts": {}, "differences": {}, "complementarity": {},
           "degenerate_resamples": dict(degen_draws)}
    for a in ("G", "C", "L"):
        ps = [t["s"][a] / t["n"] for t in by_task.values()]
        out["arm_counts"][a] = {"tasks_all_solved": sum(p == 1 for p in ps), "tasks_never_solved": sum(p == 0 for p in ps)}
    for a, b in DIFF_PAIRS:
        d = {k: rnd(boot[f"diff.{a}-{b}.{k}"]) for k in ARM_STATS}
        for k in d:
            d[k]["side"] = side(d[k]["ci95"])
        out["differences"][f"{a}-{b}"] = d
    for a, b in COMPLEMENT_PAIRS:
        j = collections.Counter()
        for t in by_task.values():
            j.update(t["joint"][f"{a},{b}"])
        out["complementarity"][f"{a},{b}"] = {"boards": {"both": j["both"], f"{a}_only": j["a_only"], f"{b}_only": j["b_only"],
                                                         "neither": j["neither"]},
                                              **{k: rnd(boot[f"comp.{a},{b}.{k}"]) for k in ("a_only_share", "b_only_share", "either", "oracle_gain")}}
    out["check_registered_primary_accuracy_G_minus_C"] = rnd(boot["diff.G-C.accuracy"])
    return out


def analyze(rows: list[dict], draws: int) -> dict:
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["model_set"], r["part"])].append(r)
    sets = {f"{ms}_{part}": one_set(v, draws) for (ms, part), v in sorted(g.items())}
    prim = {f"{ms}_{p}": sets[f"{ms}_{p}"] for ms, p in PRIMARY_SETS if f"{ms}_{p}" in sets}
    res = {"registration": "docs/exploratory_a46_distribution_posthoc_2026-10-29.md", "draws": draws, "seed": SEED,
           "weighting": "task-weighted (equal boards per task within each set, so identical to board-weighted)",
           "sets": sets}
    if len(prim) == len(PRIMARY_SETS):
        sides = {k: v["differences"]["G-C"]["concentration"]["side"] for k, v in prim.items()}
        res["primary_reading"] = {"sides": sides, "reading": primary_reading(sides)}
        res["prediction_G_more_concentrated_than_L"] = prediction_outcome({k: v["differences"]["G-L"]["concentration"] for k, v in prim.items()})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--draws", type=int, default=10_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = [json.loads(line) for d in a.runs for line in open(pathlib.Path(d) / "rows.jsonl") if line.strip()]
    text = json.dumps(analyze(rows, a.draws), indent=1)
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
