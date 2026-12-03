"""A52 analysis (registered before any live call: docs/exploratory_a52_luna_middle_environment_2026-11-26.md; thresholds from
scripts/a52/thresholds.py, docs/a52_data/thresholds.json; fake-tested and run on the live smoke test first).

Per environment, seed and arm: S_board = mean over generations 1 to 11 of the arm's board share (B or A); S_adv = mean over
generations 1 to 11, among those where the arm holds any board group, of the advocate's share among its board groups.
Registered design (Middle only, 36 new seeds; Trap and Easy are A28's October runs, 24 seeds, selection arm, A28's tie rule):
  P1b (primary): 36-seed mean, in Middle, of S_board(selection) - S_board(random parents); met if above T_P1b.
  P2 (primary): mean S_adv(Trap, A28's 24 seeds) - mean S_adv(Middle, 36 seeds; seeds where defined); met if above T_P2.
  P1 (secondary): mean S_board(Middle) - mean S_board(Easy, A28's 24 seeds); met if above T_P1.
  P1b_rt (registered sensitivity): P1b with the random-ties selection arm; met if above T_P1b_rt.
Descriptive: per arm the S values with seed bootstrap intervals; within Middle, S_adv(arm) - S_adv(random parents) for both
selection arms; shares of V, B and A by generation; final-generation counts; the live payoffs on the same boards (board minus
voting; advocate board minus plain board on consensus boards), task-clustered.
Usage: analyze.py --evolve DIR [--out FILE]"""
from __future__ import annotations
import argparse, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a28.common import S_advocate_given_board, S_board
from scripts.a52.common import ARMS3, S_adv_arm, S_board_arm

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTERED_SEEDS, GENERATIONS = list(range(152101, 152137)), 12
THR = json.loads((ROOT / "docs/a52_data/thresholds.json").read_text())["registered_thresholds"]
T = {"P1b": THR["P1b"]["T"], "P2": THR["P2"]["T"], "P1": THR["P1"]["T"], "P1b_rt": THR["P1b_rt"]["T"]}


def seed_boot(xs, B=10000, seed=20261129):
    rng = random.Random(seed)
    d = sorted(st.mean(rng.choice(xs) for _ in xs) for _ in range(B))
    return [round(st.mean(xs), 4), round(d[int(0.025 * B)], 4), round(d[int(0.975 * B)], 4)]


def task_boot(pairs, B=10000, seed=20261129):
    per: dict = {}
    for t, x in pairs:
        per.setdefault(t, []).append(x)
    ts = sorted(per)
    if not ts:
        return None
    mean = lambda s: sum(sum(per[t]) for t in s) / sum(len(per[t]) for t in s)  # noqa: E731
    rng = random.Random(seed)
    d = sorted(mean([rng.choice(ts) for _ in ts]) for _ in range(B))
    return [round(mean(ts), 4), round(d[int(0.025 * B)], 4), round(d[int(0.975 * B)], 4)]


def histories(d: pathlib.Path) -> dict:
    H = {}
    for l in open(d / "gens.jsonl"):
        g = json.loads(l)
        H.setdefault((g["env"], g["seed"]), []).append(g)
    for k in H:
        H[k].sort(key=lambda g: g["gen"])
    return H


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--evolve", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--october", default="docs/a28_data/evolve")
    a = ap.parse_args()
    H = histories(ROOT / a.evolve)
    seeds = sorted({s for e, s in H if e == "Middle"})
    if not seeds:
        raise SystemExit(f"no finished Middle populations in {a.evolve}")
    O = histories(ROOT / a.october)
    oseeds = sorted({s for _, s in O})
    registered = seeds == REGISTERED_SEEDS and all(len(H[("Middle", s)]) == GENERATIONS for s in seeds)
    res = {"note": __doc__.split("\n")[0], "thresholds": T, "seeds": seeds, "october_seeds": oseeds,
           "registered_seed_set_complete": registered}
    if not registered:   # a smoke test, a fake run with other seeds, or a run stopped partway
        res["WARNING"] = (f"not the registered {len(REGISTERED_SEEDS)} seeds x {GENERATIONS} generations ({len(seeds)} seeds found): "
                          "the figures below are not the registered tests")
        print(res["WARNING"], file=sys.stderr)
    mid = {}
    for arm in ARMS3:
        sb = [S_board_arm(H[("Middle", s)], arm) for s in seeds]
        sa = [x for x in (S_adv_arm(H[("Middle", s)], arm) for s in seeds) if x is not None]
        G = len(H[("Middle", seeds[0])])
        mid[arm] = {"S_board": seed_boot(sb), "S_adv_given_board": seed_boot(sa) if sa else None, "seeds_with_any_board": len(sa),
                    "shares_by_generation": {ph: [round(st.mean(H[("Middle", s)][g]["share"][arm][ph] for s in seeds), 3) for g in range(G)]
                                             for ph in ("V", "B", "A")},
                    "final_board_at_or_above_75": sum(1 for s in seeds if H[("Middle", s)][-1]["share"][arm]["board"] >= 0.75),
                    "final_A_at_or_above_50": sum(1 for s in seeds if H[("Middle", s)][-1]["share"][arm]["A"] >= 0.5)}
    res["Middle"] = mid
    o_sb = {e: [S_board(O[(e, s)]) for s in oseeds] for e in ("Trap", "Easy")}
    o_sa = {e: [x for x in (S_advocate_given_board(O[(e, s)]) for s in oseeds) if x is not None] for e in ("Trap", "Easy")}
    res["october_reference"] = {e: {"S_board": seed_boot(o_sb[e]), "S_adv_given_board": seed_boot(o_sa[e])} for e in ("Trap", "Easy")}
    m_sb = [S_board_arm(H[("Middle", s)], "selection") for s in seeds]
    m_sa = [x for x in (S_adv_arm(H[("Middle", s)], "selection") for s in seeds) if x is not None]
    d1b = [S_board_arm(H[("Middle", s)], "selection") - S_board_arm(H[("Middle", s)], "random_parents") for s in seeds]
    d1b_rt = [S_board_arm(H[("Middle", s)], "selection_random_ties") - S_board_arm(H[("Middle", s)], "random_parents") for s in seeds]
    p2 = st.mean(o_sa["Trap"]) - st.mean(m_sa)
    p1 = st.mean(m_sb) - st.mean(o_sb["Easy"])
    res["P1b_board_within_middle"] = {"rule": f"36-seed mean, in Middle, of S_board(selection) - S_board(random parents); met if above {T['P1b']}",
                                      "estimate": round(st.mean(d1b), 4), "interval_seed_bootstrap": seed_boot(d1b), "T": T["P1b"],
                                      "met": st.mean(d1b) > T["P1b"], "seeds_positive": sum(x > 0 for x in d1b)}
    res["P2_advocate_trap_minus_middle"] = {"rule": f"mean S_adv(Trap, A28's October seeds) - mean S_adv(Middle, seeds where defined); met if above {T['P2']}",
                                            "estimate": round(p2, 4), "T": T["P2"], "met": p2 > T["P2"],
                                            "middle_seeds_used": len(m_sa), "trap_seeds_used": len(o_sa["Trap"])}
    res["P1_secondary_middle_minus_easy"] = {"rule": f"mean S_board(Middle) - mean S_board(Easy, A28's October seeds); met if above {T['P1']}",
                                             "estimate": round(p1, 4), "T": T["P1"], "met": p1 > T["P1"]}
    res["P1b_rt_sensitivity_random_ties"] = {"rule": f"P1b with the random-ties selection arm; met if above {T['P1b_rt']}",
                                             "estimate": round(st.mean(d1b_rt), 4), "interval_seed_bootstrap": seed_boot(d1b_rt),
                                             "T": T["P1b_rt"], "met": st.mean(d1b_rt) > T["P1b_rt"], "seeds_positive": sum(x > 0 for x in d1b_rt)}
    within_adv = {}
    for arm in ("selection", "selection_random_ties"):
        xs = [(S_adv_arm(H[("Middle", s)], arm), S_adv_arm(H[("Middle", s)], "random_parents")) for s in seeds]
        xs = [x - y for x, y in xs if x is not None and y is not None]
        within_adv[arm] = seed_boot(xs) if xs else None
    res["descriptive_within_middle_advocate_minus_drift"] = within_adv
    recs = [json.loads(l) for l in open(ROOT / a.evolve / "evals.jsonl")]
    R = [r for r in recs if r["env"] == "Middle"]
    res["live_payoff_middle"] = {
        "board_minus_voting": task_boot([(r["problem_id"], r["B"] - r["V"]) for r in R if r["B"] is not None]),
        "advocate_minus_board_on_consensus": task_boot([(r["problem_id"], r["A"] - r["B"]) for r in R
                                                        if r["consensus"] and r["A"] is not None and r["B"] is not None]),
        "board_records": len(R), "consensus_share": round(sum(r["consensus"] for r in R) / max(1, len(R)), 3)}
    summ = json.loads((ROOT / a.evolve / "summary.json").read_text())
    res["failed_calls"] = summ["failed_after_retry"]
    res["calls"] = summ["calls"]
    res["interpretable"] = summ["failed_after_retry"] <= 0.10 * max(1, summ["calls"])
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
