"""A9 step 2 analysis: the pinned DeepSeek curve on harder tasks. Written and fake-tested BEFORE any step-2 result
was read (2026-09-23 ~13:10 EDT). ARC-AGI-1 and ARC-AGI-2 are analysed separately and never pooled.

Unit: a pool (task x rep). Arms on the same shared pool:
  voting            pure_sampling_10 (plurality of 10 blind proposals)
  board_5+5_D       5 propose, 5 deliberate reading all five, deliberators decide
  board_5+5_E       same, everyone (5 deliberators + 5 proposers) votes
  board_8+2_D/E     8 propose, 2 deliberate
  no_peer_5         5 agents given the board prompt with NO proposals (a second look without peers)
  blind_grid_5      5 blind agents answering grid-only (answer-format control)
Difficulty axis: the IN-RUN blind solo rate of the task (all 10 proposers x all reps), NOT step 1's 4-attempt rate,
because tasks were selected on step 1 and a selected measure regresses to the mean. Step 1's rate is reported alongside.
A length-out (no answer within 65,536 tokens) is an agent with no answer: it abstains from every vote and shows as
'(unreadable)' on the board. Transport failures were retried and are reported, not scored.

Outputs per source: accuracy of every arm by difficulty band with the premium over voting and a task-clustered
bootstrap 95% CI; the same on the in-between tasks as one block; recovery P(board_5+5_D right | 1-2 of the 5 posted
proposals right) against vote rescue P(voting right | 1-4 of 10 right); length-out rates by phase.
Added 2026-09-23 15:55 EDT, mid-run, after the proposal phase and BEFORE any deliberation outcome was read: a
sensitivity block on "clean" pools only. Provider failures that are not length-outs (900 s client timeouts,
finish_reason=error, 404 during provider outages) arrive in bursts, and deliberator jobs are issued task by task
and arm by arm, so a burst can hit one arm of one task. A pool is clean when none of its final call records
(proposers, deliberators, blind-grid) failed for a non-length reason."""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st
from collections import defaultdict

BANDS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)]
ARMS = {"voting": "pure_sampling_10", "board_5+5_D": "5+5_all", "board_5+5_E": "5+5_all|everyone",
        "board_8+2_D": "8+2_all", "board_8+2_E": "8+2_all|everyone", "no_peer_5": "no_peer_5", "blind_grid_5": "blind_grid_5",
        # A10 arms (Luna 6 reward curve); an arm absent from a run's rows is skipped, so A9 output is unchanged
        "board_5+5_read2_D": "5+5_two", "board_5+5_verify_D": "5+5_all_verify",
        "board_5+5_prc_D": "5+5_all_prc", "board_5+5_prc_E": "5+5_all_prc|everyone"}
B = 4000


def boot(task_rows: dict[str, list[dict]], fn, seed: int) -> tuple[float, float, float] | None:
    """Mean of fn over pools, with a bootstrap that resamples TASKS (pools within a task are not independent)."""
    tasks = sorted(task_rows)
    if not tasks:
        return None
    def stat(ts):
        vals = [fn(r) for t in ts for r in task_rows[t]]
        vals = [v for v in vals if v is not None]
        return sum(vals) / len(vals) if vals else None
    point = stat(tasks)
    if point is None:
        return None
    rng = random.Random(seed); draws = []
    for _ in range(B):
        v = stat([rng.choice(tasks) for _ in tasks])
        if v is not None:
            draws.append(v)
    draws.sort()
    return round(point, 3), round(draws[int(.025 * len(draws))], 3), round(draws[int(.975 * len(draws)) - 1], 3)


def analyse(run: pathlib.Path, step1: dict[str, dict], seed: int) -> dict:
    rows = [json.loads(l) for l in (run / "rows.jsonl").read_text().splitlines() if l.strip()]
    calls = [json.loads(l) for l in (run / "calls.jsonl").read_text().splitlines() if l.strip()]
    final = [c for c in calls if not c.get("is_retry_source")]
    prop = {(c["problem_id"], c["rep"], c["slot"]): c for c in final if c.get("phase") == "propose"}
    for r in rows:
        r["k5"] = sum(bool(prop[(r["problem_id"], r["rep"], s)]["exact"]) for s in range(5))
    bad = {(c["problem_id"], c["rep"]) for c in final if c["call_failed"] and "'length'" not in (c.get("error") or "")}
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["problem_id"]].append(r)
    clean_by_task = {t: [r for r in rs if (t, r["rep"]) not in bad] for t, rs in by_task.items()}
    solo = {t: sum(r["k10"] for r in rs) / (10 * len(rs)) for t, rs in by_task.items()}
    arms_here = {n: k for n, k in ARMS.items() if rows and k in rows[0]}
    out: dict = {"run": run.name, "pools": len(rows), "tasks": len(by_task),
                 "summary": json.loads((run / "summary.json").read_text())}
    def block(tasks: list[str], tag: int, src=None) -> dict:
        src = by_task if src is None else src
        tr = {t: src[t] for t in tasks if src[t]}
        b = {"tasks": len(tasks), "pools": sum(len(v) for v in tr.values()),
             "mean_in_run_solo": round(st.mean(solo[t] for t in tasks), 3) if tasks else None,
             "mean_step1_solo": round(st.mean(step1[t] for t in tasks if t in step1), 3) if any(t in step1 for t in tasks) else None}
        for name, key in arms_here.items():
            b[name] = boot(tr, lambda r, k=key: float(r[k]), seed + tag)
            if name != "voting":
                b[name + "_minus_voting"] = boot(tr, lambda r, k=key: float(r[k]) - float(r["pure_sampling_10"]), seed + tag)
        b["board_5+5_D_minus_no_peer_5"] = boot(tr, lambda r: float(r["5+5_all"]) - float(r["no_peer_5"]), seed + tag)
        b["recovery_5+5_D_given_1to2_of_5"] = boot(tr, lambda r: float(r["5+5_all"]) if 1 <= r["k5"] <= 2 else None, seed + tag)
        b["recovery_pools"] = sum(1 for v in tr.values() for r in v if 1 <= r["k5"] <= 2)
        b["vote_rescue_given_1to4_of_10"] = boot(tr, lambda r: float(r["pure_sampling_10"]) if 1 <= r["k10"] <= 4 else None, seed + tag)
        b["vote_rescue_pools"] = sum(1 for v in tr.values() for r in v if 1 <= r["k10"] <= 4)
        b["board_right_when_no_posted_proposal_right"] = boot(tr, lambda r: float(r["5+5_all"]) if r["k5"] == 0 else None, seed + tag)
        return b
    out["bands"] = {f"{lo:.1f}-{min(hi, 1.0):.1f}": block(sorted(t for t in by_task if lo <= solo[t] < hi), i)
                    for i, (lo, hi) in enumerate(BANDS)}
    out["in_between_in_run"] = block(sorted(t for t in by_task if 0 < solo[t] < 1), 99)
    out["all_tasks"] = block(sorted(by_task), 100)
    out["pools_with_non_length_failure"] = len(bad)
    out["in_between_clean_pools"] = block(sorted(t for t in by_task if 0 < solo[t] < 1), 101, clean_by_task)
    ph: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for c in final:
        p = ph[c.get("phase")]
        p[0] += 1; p[1] += int(c["call_failed"] and "'length'" in (c.get("error") or "")); p[2] += int(c["call_failed"] and "'length'" not in (c.get("error") or ""))
    out["by_phase"] = {k: {"calls": v[0], "length_out_rate": round(v[1] / v[0], 3), "other_failures": v[2]} for k, v in sorted(ph.items())}
    ans = defaultdict(list)
    for c in final:
        if not c["call_failed"]:
            ans[c.get("phase")].append(c["completion_tokens"])
    out["median_completion_tokens_answered"] = {k: int(st.median(v)) for k, v in sorted(ans.items())}
    out["per_task"] = {t: {"in_run_solo": round(solo[t], 3), "step1_solo": step1.get(t), "pools": len(rs),
                           **{n: round(sum(r[k] for r in rs) / len(rs), 3) for n, k in arms_here.items()}} for t, rs in sorted(by_task.items())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--step1", default="runs/probes/a9_solo_dsv41_coreweave/per_task.json")
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=990003)
    a = ap.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]
    s1p = root / a.step1
    step1 = {x["problem_id"]: round(x["exact"] / x["attempts"], 3) for x in json.loads(s1p.read_text())} if s1p.exists() else {}
    res = {pathlib.Path(r).name: analyse(root / r, step1, a.seed) for r in a.runs}
    (root / a.out).write_text(json.dumps(res, indent=1))
    for name, r in res.items():
        print(f"== {name}: {r['tasks']} tasks, {r['pools']} pools, cost incl. length-outs ${r['summary'].get('cost_usd_incl_length_outs')}")
        for band, b in list(r["bands"].items()) + [("in-between", r["in_between_in_run"]), ("all", r["all_tasks"])]:
            if not b["tasks"]:
                continue
            f = lambda k: b[k][0] if b.get(k) else None
            print(f"  {band:>10}: tasks {b['tasks']:>2} solo {b['mean_in_run_solo']} | vote {f('voting')} "
                  f"5+5D {f('board_5+5_D')} 5+5E {f('board_5+5_E')} 8+2D {f('board_8+2_D')} nopeer {f('no_peer_5')} "
                  f"grid {f('blind_grid_5')} | 5+5D-vote {b.get('board_5+5_D_minus_voting')} 5+5D-nopeer {b.get('board_5+5_D_minus_no_peer_5')}")
        ib = r["in_between_in_run"]
        print(f"  recovery {ib['recovery_5+5_D_given_1to2_of_5']} (n={ib['recovery_pools']}) vs vote rescue "
              f"{ib['vote_rescue_given_1to4_of_10']} (n={ib['vote_rescue_pools']}); board right with 0 of 5 posted right "
              f"{ib['board_right_when_no_posted_proposal_right']}")
        cb = r["in_between_clean_pools"]
        print(f"  clean pools only ({r['pools'] - r['pools_with_non_length_failure']} of {r['pools']}): 5+5D-vote {cb.get('board_5+5_D_minus_voting')} "
              f"5+5D-nopeer {cb.get('board_5+5_D_minus_no_peer_5')} 8+2D-vote {cb.get('board_8+2_D_minus_voting')}")
        print("  length-out rate by phase:", {k: v["length_out_rate"] for k, v in r["by_phase"].items()})


if __name__ == "__main__":
    main()
