"""A30: the A10 rules for confirmation tasks, the task atlas and the two evolution cells, written as functions of the
rows so they can be applied to a second model's own reward curve. The rules are A10's, unchanged
(scripts/a10/task_atlas.py and scripts/a10/make_cells_and_power.py); tests/test_a30_cells.py applies these functions
to Luna 6's committed A10 rows and checks that they give back Luna's confirmation lists, atlas and cells exactly.

  confirm   every curve task whose in-run solo rate is in [.05, .50], per task list
  atlas     per task: solo rate, voting accuracy and the paired premium of the 5+5 board arms over voting on the same
            pools (curve plus confirmation), with the premium of the reasons-and-confidence board (deliberators
            decide) shrunk toward the source mean (empirical Bayes, method of moments), for tasks with >= 5 pools
  cells     ARC-AGI-1 only: HILL-12 = the 12 tasks with the largest shrunk premium; NO-REWARD-12 = from the tasks with
            shrunk premium <= 0.11, the 12 nearest unused matches on solo rate, taking HILL tasks in ascending solo order

Usage (from the repository root):  python scripts/a30/cells.py confirm | atlas | cells   [--runs runs/a30]"""
from __future__ import annotations
import argparse, json, pathlib, statistics as st
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
KEYS_CURVE_N = {"k": "k_all", "voting": "voting", "grid_D": "half_all", "prc_D": "half_all_prc", "prc_E": "half_all_prc|everyone"}
KEYS_A10 = {"k": "k10", "voting": "pure_sampling_10", "grid_D": "5+5_all", "prc_D": "5+5_all_prc", "prc_E": "5+5_all_prc|everyone"}
LISTS = ("arc1", "arc1_mid", "arc2")
SOURCE_OF = {"arc1": "arc1", "arc1_mid": "arc1", "arc2": "arc2"}


def load_rows(path) -> list[dict]:
    p = pathlib.Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def solo_by_task(rows: list[dict], keys: dict, agents: int = 10) -> dict[str, float]:
    by = defaultdict(list)
    for r in rows:
        by[r["problem_id"]].append(r[keys["k"]])
    return {t: sum(ks) / (agents * len(ks)) for t, ks in by.items()}


def confirm_ids(rows: list[dict], keys: dict, lo: float = 0.05, hi: float = 0.50, agents: int = 10) -> list[str]:
    return sorted(t for t, s in solo_by_task(rows, keys, agents).items() if lo <= s <= hi)


def proposal_rows(calls: list[dict], truth: dict[str, list], agents: int = 10, reps: int = 3) -> list[dict]:
    """The part of a curve's rows that the confirmation rule reads (problem_id, rep, k_all), rebuilt from the curve's
    proposal call records, for use when the proposals are back and the later phases are not. k_all is counted as
    curve_n.py counts it: proposals whose grid equals the task's answer. Refuses an incomplete set of proposals."""
    by: dict = {}
    for c in calls:
        if c.get("phase") == "propose" and not c.get("is_retry_source") and c.get("slot", 0) < agents:
            by.setdefault((c["problem_id"], c["rep"]), {})[c["slot"]] = c.get("grid")
    rows = []
    for (pid, rep), slots in sorted(by.items()):
        if len(slots) != agents:
            raise SystemExit(f"proposals incomplete for {pid}, pool {rep}: {len(slots)} of {agents}")
        rows.append({"problem_id": pid, "rep": rep, "agents": agents, "k_all": sum(g == truth[pid] for g in slots.values())})
    per_task: dict = {}
    for r in rows:
        per_task[r["problem_id"]] = per_task.get(r["problem_id"], 0) + 1
    short = sorted(t for t, n in per_task.items() if n != reps)
    if short:
        raise SystemExit(f"pools incomplete for {len(short)} task(s), e.g. {short[:3]}")
    return rows


def shrink(rows: list[dict]) -> tuple[float, float]:
    hs = [r["h"] for r in rows]; mu = st.mean(hs)
    tau2 = max(0.0, st.pvariance(hs) - st.mean(r["se2"] for r in rows))
    for r in rows:
        w = tau2 / (tau2 + r["se2"]) if tau2 + r["se2"] > 0 else 0.0
        r["h_eb"] = round(mu + w * (r["h"] - mu), 4); r["w"] = round(w, 3)
    return mu, tau2


def atlas(rows: list[dict], keys: dict, agents: int = 10) -> dict:
    """One source's atlas from its rows (curve and confirmation rows together, in run order)."""
    by = defaultdict(list)
    for r in rows:
        by[r["problem_id"]].append(r)
    tasks = []
    for t, rs in by.items():
        n = len(rs)
        rec = {"problem_id": t, "pools": n, "solo": round(sum(r[keys["k"]] for r in rs) / (agents * n), 3),
               "voting": round(sum(r[keys["voting"]] for r in rs) / n, 3)}
        for name in ("grid_D", "prc_D", "prc_E"):
            key = keys[name]
            xs = [r for r in rs if key in r]
            if xs:
                d = [float(r[key]) - float(r[keys["voting"]]) for r in xs]
                rec[name] = round(sum(r[key] for r in xs) / len(xs), 3)
                rec[name + "_prem"] = round(st.mean(d), 3); rec[name + "_n"] = len(xs)
                rec[name + "_se2"] = (st.pvariance(d) / len(d)) if len(d) > 1 else 0.25
        tasks.append(rec)
    hrows = [{"h": t["prc_D_prem"], "se2": max(t["prc_D_se2"], 1 / (4 * t["prc_D_n"])), "t": t}
             for t in tasks if "prc_D_prem" in t and t["prc_D_n"] >= 5]
    if not hrows:
        return {"mu": None, "tau": None, "tasks": tasks}
    mu, tau2 = shrink(hrows)
    for r in hrows:
        r["t"]["h_eb"] = r["h_eb"]; r["t"]["shrink_w"] = r["w"]
    return {"mu": round(mu, 4), "tau": round(tau2 ** .5, 4), "tasks": sorted(tasks, key=lambda x: -x.get("h_eb", -9))}


def cells(atlas_tasks: list[dict], size: int = 12, flat_cut: float = 0.11) -> dict[str, list[str]]:
    T = {t["problem_id"]: t for t in atlas_tasks if "h_eb" in t}
    if len(T) < 2 * size:
        raise SystemExit(f"cell rule cannot be applied: {len(T)} ARC-AGI-1 tasks have a shrunk premium, {2 * size} are needed")
    ranked = sorted(T.values(), key=lambda t: -t["h_eb"])
    hill = [t["problem_id"] for t in ranked[:size]]
    pool = sorted([t for t in T.values() if t["h_eb"] <= flat_cut and t["problem_id"] not in hill], key=lambda t: t["solo"])
    if len(pool) < size:
        raise SystemExit(f"cell rule cannot be applied: only {len(pool)} tasks outside HILL have a shrunk premium <= {flat_cut}")
    used, nor = set(), []
    for h in sorted(hill, key=lambda p: T[p]["solo"]):
        best = min((t for t in pool if t["problem_id"] not in used), key=lambda t: abs(t["solo"] - T[h]["solo"]))
        used.add(best["problem_id"]); nor.append(best["problem_id"])
    return {"hill": sorted(hill), "noreward": sorted(nor)}


def cell_means(atlas_tasks: list[dict], ids: list[str]) -> dict[str, float]:
    T = {t["problem_id"]: t for t in atlas_tasks}
    return {k: round(st.mean(T[i][k] for i in ids), 3) for k in ("solo", "voting", "prc_D", "h_eb")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["confirm", "atlas", "cells"]); ap.add_argument("--runs", default="runs/a30")
    ap.add_argument("--model-name", default="Claude Haiku 5.5")
    ap.add_argument("--source", choices=["arc1", "arc2"], default="arc1", help="cells (amendment 7): which benchmark's atlas the cells are cut from")
    ap.add_argument("--size", type=int, default=12, help="cells (amendment 7): tasks per cell")
    ap.add_argument("--from-calls", action="store_true",
                    help="confirm (amendment 5): read the solo rates from the curve's proposal call records, when the curve's later phases are not back yet")
    a = ap.parse_args(); runs = ROOT / a.runs; here = ROOT / "scripts/a30"
    if a.step == "confirm":
        for name in LISTS:
            rows = load_rows(runs / f"curve10_{name}/rows.jsonl")
            if not rows and a.from_calls:
                import sys
                sys.path.insert(0, str(ROOT))
                from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
                tasks = load_arc_tasks("evaluation", data_root=(ROOT / "data/arc_agi_2") if SOURCE_OF[name] == "arc2" else None)
                want = set(json.loads((ROOT / f"scripts/a10/curve_{name}.json").read_text())["evolution_pool"])
                calls = load_rows(runs / f"curve10_{name}/calls_partial.jsonl")
                rows = proposal_rows(calls, {t.problem_id: t.test_output for t in tasks})
                if {r["problem_id"] for r in rows} != want:
                    raise SystemExit(f"{name}: proposals cover {len({r['problem_id'] for r in rows})} of {len(want)} tasks")
            if not rows:
                raise SystemExit(f"no curve rows for {name}")
            ids = confirm_ids(rows, KEYS_CURVE_N); n_tasks = len({r["problem_id"] for r in rows})
            json.dump({"evolution_pool": ids, "note": f"A30 cell confirmation, {name}: every curve task with in-run {a.model_name} solo in "
                       f"[.05, .50] (A10's rule, fixed before the curve ran); {len(ids)} of {n_tasks} tasks"},
                      open(here / f"confirm_{name}.json", "w"), indent=1)
            print(name, "curve tasks", n_tasks, "-> confirmation tasks", len(ids))
        return
    out = {}
    for src in ("arc1", "arc2"):
        rows = []
        for name in LISTS:
            if SOURCE_OF[name] == src:
                rows += load_rows(runs / f"curve10_{name}/rows.jsonl") + load_rows(runs / f"confirm10_{name}/rows.jsonl")
        out[src] = atlas(rows, KEYS_CURVE_N)
    if a.step == "atlas":
        (runs / "task_atlas.json").write_text(json.dumps(out, indent=1))
        for src, d in out.items():
            ts = [t for t in d["tasks"] if "h_eb" in t]
            print(f"== {src}: {len(ts)} tasks with >= 5 pools on the reasons-and-confidence board | mean premium {d['mu']}, between-task SD {d['tau']}")
            for t in ts:
                print(f"   {t['problem_id']:<13} pools {t['pools']:>3} solo {t['solo']:.2f} vote {t['voting']:.2f} board {t.get('prc_D', 0):.2f} | premium {t['prc_D_prem']:+.2f} shrunk {t['h_eb']:+.3f}")
        return
    c = cells(out[a.source]["tasks"], size=a.size)
    T = {t["problem_id"]: t for t in out[a.source]["tasks"]}
    default = (a.source, a.size) == ("arc1", 12)
    bench = "ARC-AGI-1" if a.source == "arc1" else "ARC-AGI-2"
    for cell, ids in c.items():
        name = f"split_{cell}12.json" if default else f"split_{a.source}_{cell}{a.size}.json"
        json.dump({"evolution_pool": ids, "note": f"A30 {cell.upper()}-{a.size} for {a.model_name} ({bench}), by A10's rule (scripts/a30/cells.py)",
                   "per_task": {i: {k: T[i][k] for k in ("solo", "voting", "grid_D", "prc_D", "prc_E", "h_eb") if k in T[i]} for i in ids}},
                  open(here / name, "w"), indent=1)
        print(cell, name, cell_means(out[a.source]["tasks"], ids))


if __name__ == "__main__":
    main()
