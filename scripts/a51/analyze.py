"""A51 step 2, the analysis (registration: docs/exploratory_a51_owned_hardware_2026-11-05.md).

    python scripts/a51/analyze.py --export <run folder> ...    copy the runs into docs/a51_data (answers as short hashes)
    python scripts/a51/analyze.py                              analyse the committed data -> docs/a51_data/analysis.json

Export: each run folder (race.py's --out; several for one stage and load when a stopped run was continued) goes to
docs/a51_data/<tag>_{rows,launches,attempts,calls,metrics}.jsonl, tag race_L<load> or conversation: rows and launches as
written, attempts without response bodies, calls with each answer grid replaced by a short hash (A49's export).

Per load of the race (primary and registered secondaries):
  D        board accuracy minus the accuracy of the conversation's latest round ended by T_B (A50's primary), with A50's
           task-clustered bootstrap (the ARC task is the unit; 4,000 draws; A40's `clustered`); sensitivity without the
           pools that had no round by T_B
  timing   mean and median T_B; T_P; the stop-at-three time (the moment three finished deliberators agree; the answer is
           the board's) and D there; the conversation's matched round and its mean time to rounds 1 to 3
  hardware the board GPU's tokens a second and pools per board-GPU hour over the steady window ((N - L) pools over the
           time from the L-th launch to the last), and the board's and the conversation's output tokens per pool
The conversation alone: tasks and right answers per GPU-hour by the same rule (16 in flight), against the board's at
load 6, and its answers against its race-at-load-1 answers. Same requests at every load: the share of calls whose output
length matches load 1's (a check that the server's sampling repeats). Each measured headline is set against
docs/a51_data/prediction.json when it exists."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a40.analyze_a40 import clustered  # noqa: E402
from scripts.a50.posthoc_anytime import board_rules, conv_at  # noqa: E402

DATA = ROOT / "docs/a51_data"
DRAWS = 4000
KEEP = ("model_set", "arm", "problem_id", "pool", "slot", "turn", "attempt", "dispatch_mono", "end_mono", "dispatch_wall", "end_wall",
        "duration", "ok", "error", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "provider", "served_model",
        "finish_reason", "api_attempts", "messages")
CALL_KEEP = ("problem_id", "pool", "phase", "slot", "turn", "attempt", "is_retry_source", "call_failed", "exact", "completion_tokens")


def jl(path: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def grid_hash(g) -> str | None:
    return None if g is None else hashlib.sha256(json.dumps(g).encode()).hexdigest()[:16]


def export(folders: list[str], dst: pathlib.Path | None = None) -> dict:
    dst = dst or DATA
    groups: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
    for f in folders:
        run = pathlib.Path(f); plan = json.loads((run / "plan.json").read_text())
        tag = "smoke" if plan["salt"].endswith("smoke") else f"race_L{plan['load']}" if plan["stage"] == "race" else "conversation"
        groups[tag].append(run)
    dst.mkdir(parents=True, exist_ok=True); counts = {}
    for tag, runs in groups.items():
        rows = [{**r, "run": run.name} for run in runs for r in jl(run / "rows_partial.jsonl")]
        if len({r["problem_id"] for r in rows}) != len(rows):
            raise SystemExit(f"{tag}: a problem finished twice across {runs}")
        parts = {"rows": rows, "launches": [{**x, "run": run.name} for run in runs for x in jl(run / "launches.jsonl")],
                 "attempts": [{k: a[k] for k in KEEP if k in a} for run in runs for a in jl(run / "attempts.jsonl")],
                 "calls": [{**{k: c[k] for k in CALL_KEEP if k in c}, "grid": grid_hash(c.get("grid"))} for run in runs for c in jl(run / "calls_partial.jsonl")],
                 "metrics": [{**x, "run": run.name} for run in runs for x in jl(run / "metrics.jsonl")]}
        for name, recs in parts.items():
            (dst / f"{tag}_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        counts[tag] = {k: len(v) for k, v in parts.items()}
    return counts


# ------------------------------------------------------------------------------------------------ helpers

def task_of(pid: str) -> str:
    return pid.split("_")[0]


def boot(rows: list[dict], f) -> dict:
    """A50's interval: whole ARC tasks resampled (A40's clustered, which groups by `problem_id`)."""
    return clustered([{**r, "problem_id": task_of(r["problem_id"])} for r in rows], f, DRAWS)


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def steady_rate(launch_times: list[float], width: int) -> float | None:
    ls = sorted(launch_times)
    if len(ls) <= width or ls[-1] <= ls[width - 1]:
        return None
    return round((len(ls) - width) / (ls[-1] - ls[width - 1]) * 3600, 4)


def per_run_rate(rows: list[dict], width: int) -> float | None:
    """steady_rate within each run folder (one GPU pair or one continued job), averaged with weights (pools - width)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get("run")].append(r["t0_mono"])
    rated = [(steady_rate(v, width), len(v) - width) for v in by.values()]
    rated = [(x, w) for x, w in rated if x is not None and w > 0]
    return round(sum(x * w for x, w in rated) / sum(w for _, w in rated), 4) if rated else None


def gpu_rate(metrics: list[dict], lane: str, lo: float, hi: float) -> float | None:
    """The lane server's generated tokens a second between the first sample at or after lo and the last at or before hi."""
    s = sorted((m for m in metrics if m.get("lane") == lane and "generated_tokens" in m and lo <= m["t_mono"] <= hi), key=lambda m: m["t_mono"])
    if len(s) < 2 or s[-1]["t_mono"] <= s[0]["t_mono"]:
        return None
    return round((s[-1]["generated_tokens"] - s[0]["generated_tokens"]) / (s[-1]["t_mono"] - s[0]["t_mono"]), 3)


def per_run_gpu(rows: list[dict], metrics: list[dict], lane: str, width: int) -> float | None:
    """gpu_rate within each run folder over its steady window (from its width-th launch to its last), averaged."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get("run")].append(r["t0_mono"])
    rates = []
    for run, ts in by.items():
        ts = sorted(ts)
        if len(ts) > width:
            rates.append(gpu_rate([m for m in metrics if m.get("run") == run], lane, ts[width - 1], ts[-1]))
    rates = [x for x in rates if x is not None]
    return round(statistics.mean(rates), 3) if rates else None


def last_attempts(calls: list[dict]) -> dict:
    out = {}
    for c in calls:
        k = (c["problem_id"], c["phase"], c.get("slot"), c.get("turn"))
        if k not in out or c["attempt"] > out[k]["attempt"]:
            out[k] = c
    return out


# ------------------------------------------------------------------------------------------------ the race

def race_load(tag: str) -> dict | None:
    rows = jl(DATA / f"{tag}_rows.jsonl")
    if not rows:
        return None
    load = rows[0]["load"]
    t0 = {r["problem_id"]: r["t0_mono"] for r in jl(DATA / f"{tag}_launches.jsonl")}
    calls = last_attempts(jl(DATA / f"{tag}_calls.jsonl"))
    ends: dict = {}
    for a in jl(DATA / f"{tag}_attempts.jsonl"):
        if a["arm"] == "deliberator":
            k = (a["problem_id"], a["slot"]); ends[k] = max(ends.get(k, 0.0), a["end_mono"])
    per = []
    for r in rows:
        pid = r["problem_id"]; r["t0_mono"] = t0[pid]
        voters = []
        for s in range(5):
            c = calls.get((pid, "half_all_prc", s, None))       # none if the deliberator failed before its call (failed_rec)
            key = None if c is None or c["call_failed"] or c["grid"] is None else ("RIGHT" if c["exact"] else c["grid"])
            voters.append((s, ends[(pid, s)] - t0[pid] if (pid, s) in ends else r["T_B"], key))
        rules = board_rules(voters, "RIGHT")
        if rules["full"][1] != r["b_correct"] or abs(rules["full"][0] - r["T_B"]) > 1e-3:
            raise SystemExit(f"{tag} {pid}: the recount does not reproduce the logged board ({rules['full']} against {r['b_correct']}, {r['T_B']})")
        rounds = list(zip(r["c_round_end"], r["c_round_correct"]))
        if conv_at(rounds, r["T_B"]) != r["c_tb_correct"]:
            raise SystemExit(f"{tag} {pid}: the conversation's answer at T_B does not reproduce")
        per.append({**r, "T_Q3": rules["q3"][0], "c_q3_correct": conv_at(rounds, rules["q3"][0])})
    metrics = jl(DATA / f"{tag}_metrics.jsonl")
    rounds_by_k = {k: [r["c_round_end"][k - 1] for r in per if len(r["c_round_end"]) >= k] for k in (1, 2, 3)}
    carried = []
    for k in range(1, 17):
        acc = [r["c_round_correct"][min(k, len(r["c_round_correct"])) - 1] if r["c_round_correct"] else False for r in per]
        carried.append({"round": k, "acc_carried_all_pools": mean(map(int, acc)), "pools_reaching": sum(len(r["c_round_correct"]) >= k for r in per)})
    return {"load": load, "pools": len(per), "tasks": len({task_of(r["problem_id"]) for r in per}),
            "accuracy": {"board": mean(int(r["b_correct"]) for r in per), "conversation_at_T_B": mean(int(r["c_tb_correct"]) for r in per),
                         "conversation_final": mean(int(r["c_final_correct"]) for r in per)},
            "D": boot(per, lambda r: int(r["b_correct"]) - int(r["c_tb_correct"])),
            "D_sensitivity": boot([r for r in per if r["c_tb_answered"]], lambda r: int(r["b_correct"]) - int(r["c_tb_correct"]))
            if any(r["c_tb_answered"] for r in per) else None,
            "pools_without_round_by_T_B": sum(not r["c_tb_answered"] for r in per),
            "D_at_stop_at_three": boot(per, lambda r: int(r["b_correct"]) - int(r["c_q3_correct"])),
            "T_B_mean_s": mean(r["T_B"] for r in per), "T_B_median_s": round(statistics.median(r["T_B"] for r in per), 3),
            "T_P_mean_s": mean(r["T_P"] for r in per), "T_Q3_mean_s": mean(r["T_Q3"] for r in per),
            "stop_at_three_saves": round(1 - sum(r["T_Q3"] for r in per) / sum(r["T_B"] for r in per), 4),
            "matched_round_mean": mean(r["c_tb_round"] for r in per), "c_rounds_mean": mean(r["c_rounds"] for r in per),
            "c_stopped": dict(collections.Counter(r["c_stopped"] for r in per)),
            "c_time_to_round_s": {k: mean(v) for k, v in rounds_by_k.items()}, "c_curve": carried,
            "work_B_mean": mean(r["work_B"] for r in per), "work_C_by_TB_mean": mean(r["work_C_by_TB"] for r in per),
            "pools_per_board_gpu_hour": per_run_rate(per, load),
            "board_gpu_tokens_per_s": per_run_gpu(per, metrics, "board", load),
            "conversation_gpu_tokens_per_s": per_run_gpu(per, metrics, "conversation", load),
            "failed_after_retry": sum(sum(r["failed_after_retry"].values()) for r in per),
            "rows": {r["problem_id"]: r for r in per}}


def conversation_alone(race1: dict | None) -> dict | None:
    rows = jl(DATA / "conversation_rows.jsonl")
    if not rows:
        return None
    width = 16
    x = per_run_rate(rows, width); acc = mean(int(r["c_final_correct"]) for r in rows)
    same = None
    if race1:
        pairs = [(r, race1["rows"].get(r["problem_id"])) for r in rows]
        same = mean(int(r["c_final_correct"] == p["c_tb_correct"]) for r, p in pairs if p)
    return {"pools": len(rows), "T_C_mean_s": mean(r["T_C"] for r in rows), "accuracy": acc, "pools_per_gpu_hour": x,
            "right_answers_per_gpu_hour": round(x * acc, 4) if x is not None and acc is not None else None,
            "gpu_tokens_per_s": per_run_gpu(rows, jl(DATA / "conversation_metrics.jsonl"), "conversation", width),
            "work_C_mean": mean(r["work_C_total"] for r in rows), "same_correctness_as_race_at_load_1": same}


def repeat_check(tags: list[str]) -> dict:
    """Same requests at every load: the share of each load's calls whose output length equals load 1's."""
    def lengths(tag):
        return {(c["problem_id"], c["phase"], c.get("slot"), c.get("turn"), c["attempt"]): c.get("completion_tokens")
                for c in jl(DATA / f"{tag}_calls.jsonl") if not c["call_failed"]}
    base = lengths("race_L1"); out = {}
    for tag in tags:
        if tag != "race_L1":
            other = lengths(tag); common = [k for k in other if k in base]
            out[tag] = {"calls_compared": len(common), "same_length": mean(int(other[k] == base[k]) for k in common)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--export", nargs="*", default=None)
    a = ap.parse_args(argv)
    if a.export:
        print(json.dumps(export(a.export), indent=1)); return
    tags = sorted({p.name.rsplit("_rows.jsonl", 1)[0] for p in DATA.glob("race_L*_rows.jsonl")}, key=lambda t: int(t[6:]))
    loads = {t: race_load(t) for t in tags}
    race1 = loads.get("race_L1")
    res = {"race": {t: {k: v for k, v in r.items() if k != "rows"} for t, r in loads.items() if r},
           "conversation_alone": conversation_alone(race1), "repeat_check": repeat_check(tags) if race1 else None}
    b6, c = res["race"].get("race_L6"), res["conversation_alone"]
    head = {}
    if race1 and b6:
        head["T_B_ratio_3_over_1"] = round(res["race"]["race_L3"]["T_B_mean_s"] / race1["T_B_mean_s"], 4) if "race_L3" in res["race"] else None
        head["T_B_ratio_6_over_1"] = round(b6["T_B_mean_s"] / race1["T_B_mean_s"], 4)
    if b6 and c and b6["pools_per_board_gpu_hour"] and c["pools_per_gpu_hour"]:
        head["conversation_alone_over_board_at_6_tasks_per_gpu_hour"] = round(c["pools_per_gpu_hour"] / b6["pools_per_board_gpu_hour"], 4)
        rb = b6["pools_per_board_gpu_hour"] * b6["accuracy"]["board"]
        head["right_answers_per_gpu_hour"] = {"board_at_6": round(rb, 4), "conversation_alone": c["right_answers_per_gpu_hour"]}
    res["headline"] = head
    if (DATA / "prediction.json").exists():
        res["prediction"] = json.loads((DATA / "prediction.json").read_text())["headline"]
    (DATA / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    for t, r in res["race"].items():
        d = r["D"]
        print(f"{t}: {r['pools']} pools, board {r['accuracy']['board']}, conversation at T_B {r['accuracy']['conversation_at_T_B']}, "
              f"D {d['mean']:+.3f} {d['ci95']}; T_B {r['T_B_mean_s']} s; matched round {r['matched_round_mean']}; "
              f"{r['pools_per_board_gpu_hour']} pools per board-GPU hour")
    if c:
        print(f"conversation alone: {c['pools_per_gpu_hour']} pools per GPU hour, accuracy {c['accuracy']}")
    print(json.dumps(head))


if __name__ == "__main__":
    main()
