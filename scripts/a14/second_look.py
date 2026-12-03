"""A14 second look (amendment 2), written and fake-tested before any second-look call was made (2026-09-28).
Fresh pools at 50 agents on the two evolution cells, voting against the designated board (half_all_prc) only.
Judged on the second look alone (fresh pools), task-clustered bootstrap, B = 10,000, seed 20260928:
  H (HILL-12):      premium >= +0.15 and the interval's lower end > 0
  N (NO-REWARD-12): premium <= +0.075 and the interval's upper end <= +0.25
The rule was chosen by simulation before the second look (12 tasks x 10 pools, between-task spread 0.15 to 0.20):
it passes a cell with no true premium 86 to 91% of the time and one with a true +0.15 premium 15 to 20%.
The first look (36 pools per cell, docs/exploratory_a14_reward_map_50_agents_2026-09-27.md, results part 1) is reported
beside it, and the two looks combined are reported descriptively. The combined estimate decides nothing."""
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a14.compare_sizes import boot_rows, by_task, point_rows, prem_fn, rows, CELLS

root = pathlib.Path(__file__).resolve().parents[2]
FIRST = ["runs/a14/map50_confirm_arc1", "runs/a14/map50_confirm_arc1_mid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hill", required=True); ap.add_argument("--noreward", required=True)
    ap.add_argument("--first", nargs="+", default=FIRST); ap.add_argument("--out", required=True); a = ap.parse_args()
    cells = {name: set(json.loads((root / f).read_text())["evolution_pool"]) for name, f in CELLS.items()}
    second = {"HILL-12": rows(a.hill), "NO-REWARD-12": rows(a.noreward)}
    first = [r for run in a.first for r in rows(run)]
    res = {"note": __doc__.split("\n")[0], "cells": {}}
    for name, ts in cells.items():
        b2 = by_task(second[name], ts); b1 = by_task(first, ts)
        both = {t: b1.get(t, []) + [dict(r, rep=1000 + r["rep"]) for r in b2.get(t, [])] for t in ts}
        p2 = boot_rows(b2, prem_fn("half_all_prc", "voting"))
        if name == "HILL-12":
            ok = p2 is not None and p2[0] >= 0.15 and p2[1] > 0; rule = "premium >= +0.15 and lower end > 0"
        else:
            ok = p2 is not None and p2[0] <= 0.075 and p2[2] <= 0.25; rule = "premium <= +0.075 and upper end <= +0.25"
        res["cells"][name] = {"tasks": len(b2), "pools_second": sum(len(v) for v in b2.values()),
                              "voting_second": point_rows(b2, lambda r: float(r["voting"])), "board_second": point_rows(b2, lambda r: float(r["half_all_prc"])),
                              "premium_second": p2, "rule": rule, "passes": ok,
                              "board_everyone_prem_second": boot_rows(b2, prem_fn("half_all_prc|everyone", "voting")),
                              "premium_first_look": boot_rows(b1, prem_fn("half_all_prc", "voting")),
                              "premium_combined_descriptive": boot_rows(both, prem_fn("half_all_prc", "voting")),
                              "pools_combined": sum(len(v) for v in both.values())}
    h, n = res["cells"]["HILL-12"], res["cells"]["NO-REWARD-12"]
    if h["passes"] and n["passes"]:
        v = "ELIGIBLE: A15 may run on these cells after its power amendment, Kevin's go and the money"
    elif not h["passes"]:
        v = "HILL NOT CONFIRMED: A15 does not run on these cells"
    elif n["premium_second"] and n["premium_second"][1] > 0:
        v = "BOARD PAYS ON NO-REWARD AT 50: A15 does not run on these cells (a scaling finding)"
    else:
        v = "INCONCLUSIVE ON NO-REWARD: A15 does not run on these cells; next step is Kevin's call"
    res["verdict"] = v
    op = pathlib.Path(a.out); op = op if op.is_absolute() else root / op
    op.parent.mkdir(parents=True, exist_ok=True); op.write_text(json.dumps(res, indent=1))
    for name, c in res["cells"].items():
        print(f"{name}: second look {c['pools_second']} pools, voting {c['voting_second']}, board {c['board_second']}, premium {c['premium_second']} "
              f"[{c['rule']}] -> {c['passes']} | first look {c['premium_first_look']} | combined ({c['pools_combined']} pools, descriptive) {c['premium_combined_descriptive']}")
    print("VERDICT:", v)


if __name__ == "__main__":
    main()
