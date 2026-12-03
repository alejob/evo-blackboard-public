"""A52 (computed before any live call): thresholds, power and price, replayed on the banked natural pools with A28's rules
and A52's three arms in lockstep (scripts/a52/common.py). The bank, the modes and the Middle definition are those of
scripts/a28/power_and_price.py and scripts/middle_env/power_and_price.py, unchanged.

Modes: bank (the banked outcomes); half (each of B and A takes V's outcome with probability 0.5); null_board (no institution
pays: B's and A's outcomes are V's on an independently drawn pool of the same task); null_adv (the advocate adds nothing:
A's outcome is B's on an independent pool; the board pays as measured).

Registered design: Middle only, 36 new seeds, compared with A28's October runs (24 seeds each of Trap and Easy).
  P1b (primary), the board spreads in Middle beyond drift: 36-seed mean, in Middle, of S_board(selection) - S_board(random
      parents); null null_board.
  P2 (primary), the advocate spreads only where it pays: mean of S_adv(Trap) over A28's 24 seeds minus mean of S_adv(Middle)
      over the 36 seeds (seeds where defined); null null_adv in both.
  Two primaries, so each threshold is its null's 97.5th percentile.
  P1 (secondary), the board spreads more in Middle than on Easy: mean S_board(Middle, 36) - mean S_board(Easy, A28's 24);
      null null_board; 97.5th percentile.
  P1b_rt (registered sensitivity): P1b with the random-ties selection arm in place of the selection arm.
Alternative design (if the three environments are run together): the same contrasts with 36 seeds in each environment,
and each also with the random-ties arm.
Usage: thresholds.py [--reps 3000] [--out FILE]"""
from __future__ import annotations
import argparse, collections, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a28.power_and_price import BOARDS, environments, pools
from scripts.a52.common import ARMS3, S_adv_arm, S_board_arm, evolve3
from scripts.a28.common import S_board as a28_S_board   # A52 addendum (26 Nov): October's observed Easy S_board

ROOT = pathlib.Path(__file__).resolve().parents[2]
G, MIDDLE_CUT = 12, 0.05
N_NEW, N_OCT = 36, 24


def replay(by_task, tasks, mode, rng):
    cost = [0.0]

    def sample(g):
        return [rng.choice(by_task[rng.choice(tasks)]) for _ in range(BOARDS)]

    def outcome(ph, u):
        if ph == "V":
            return u["V"]
        if mode == "null_board":
            return rng.choice(by_task[u["task"]])["V"]
        if mode == "half" and rng.random() < 0.5:
            return u["V"]
        if ph == "A" and mode == "null_adv":
            return rng.choice(by_task[u["task"]])["B"]
        return u[ph]

    def evaluate(g, boards, need):
        for u in boards:
            if "B" in need or ("A" in need and not u["consensus"]):
                cost[0] += u["cost_B"]
            if "A" in need and u["consensus"]:
                cost[0] += u["cost_A"]
        return {ph: [outcome(ph, u) for u in boards] for ph in need}
    h = evolve3(evaluate, sample, lambda g, arm: rng, generations=G)
    r = {"cost": cost[0], "final": h[-1]["share"]}
    for arm in ARMS3:
        r[f"Sb_{arm}"] = S_board_arm(h, arm)
        r[f"Sa_{arm}"] = S_adv_arm(h, arm)
    return r


# ---------------------------------------------------------------------------------------------------------------------
# A52 ADDENDUM (26 Nov 2026, pre-launch review, finding 1). APPEND-ONLY: no line of the registered code is changed, so
# every section it writes ("registered_middle_only", "alternative_three_environments", the four registered modes' rows of
# "predicted_mean", "price_usd_list") is byte-identical to the file computed before the addendum.
# Why: the coded null_board, null_adv and half draw the advocate board's outcome independently of the plain board's on
# EVERY board. In the live runner (scripts/a52/middle_evolve.py) and in the bank (scripts/a28/power_and_price.pools) the
# triggered advocate board IS the plain board wherever the 5 posted answers have no consensus (consensus on 6.7% of
# Middle's banked pools). The live-like modes keep that identity.
# RNG: the live-like replays continue the seed-20261126 stream after the four registered modes; every new test draws
# from its own random.Random(20261128); r2 (seed 20261127) is untouched.
# ---------------------------------------------------------------------------------------------------------------------
LIVE_MODES = ("null_board_live", "null_adv_live", "half_live")


def replay_live(by_task, tasks, mode, rng):
    """replay() in a live-like mode. On a board without consensus A's outcome is B's realized outcome on that board (drawn
    by B's rule, also when only A is needed: there it is the plain board's outcome); on a consensus board A is drawn as
    the coded null draws it.
      null_board_live  B = V's outcome on an independently drawn pool of the task; A = that B, or on consensus another
                       independent V draw.
      null_adv_live    B = u["B"]; A = u["B"], or on consensus B's outcome on an independently drawn pool of the task.
      half_live        B = V's outcome with probability 0.5, else u["B"]; A = that B, or on consensus V's outcome with
                       probability 0.5, else u["A"]."""
    if mode not in LIVE_MODES:
        raise ValueError(f"unknown live-like mode {mode}")
    cost = [0.0]

    def sample(g):
        return [rng.choice(by_task[rng.choice(tasks)]) for _ in range(BOARDS)]

    def plain(u):
        if mode == "null_board_live":
            return rng.choice(by_task[u["task"]])["V"]
        if mode == "null_adv_live":
            return u["B"]
        return u["V"] if rng.random() < 0.5 else u["B"]

    def advocate_on_consensus(u):
        if mode == "null_board_live":
            return rng.choice(by_task[u["task"]])["V"]
        if mode == "null_adv_live":
            return rng.choice(by_task[u["task"]])["B"]
        return u["V"] if rng.random() < 0.5 else u["A"]

    def evaluate(g, boards, need):
        out = {ph: [] for ph in need}
        for u in boards:
            runs_plain = "B" in need or ("A" in need and not u["consensus"])
            if runs_plain:
                cost[0] += u["cost_B"]
            if "A" in need and u["consensus"]:
                cost[0] += u["cost_A"]
            b = plain(u) if runs_plain else None
            for ph in need:
                if ph == "V":
                    out[ph].append(u["V"])
                elif ph == "B":
                    out[ph].append(b)
                else:
                    out[ph].append(advocate_on_consensus(u) if u["consensus"] else b)
        return out
    h = evolve3(evaluate, sample, lambda g, arm: rng, generations=G)
    r = {"cost": cost[0], "final": h[-1]["share"]}
    for arm in ARMS3:
        r[f"Sb_{arm}"] = S_board_arm(h, arm)
        r[f"Sa_{arm}"] = S_adv_arm(h, arm)
    return r


def live_like_sections(res, sims, envs, by_task, rng, REPS):
    """Adds the addendum's sections to res (called after every registered number is computed):
      predicted_mean rows    for the three live-like modes, in the registered format;
      live_like_nulls        the four registered Middle-only tests with T = the live-like null's 97.5th percentile
                             (null_board_live for P1b, P1 and P1b_rt; null_adv_live for P2), power under bank and half_live;
      P1_october_anchored    P1 with the Easy side from October's observed per-seed S_board (docs/a28_data/evolve, selection
                             arm, scripts.a28.common.S_board, 24 seeds): null = 36-replay mean of Middle S_board(selection)
                             under null_board, and separately under null_board_live, minus the mean of a 24-seed bootstrap
                             resample of the October values; power: bank, half (and half_live) Middle mean minus the same;
      registered_thresholds  per test the LARGEST candidate threshold (P1b, P2, P1b_rt: coded and live-like; P1: also the
                             two October-anchored), with power at that T from the live-like test's bank draws (power_bank)
                             and half_live draws (power_half); for P1 also the October-anchored power at that T.
                             scripts/a52/analyze.py reads its four thresholds from here."""
    S, RT = "selection", "selection_random_ties"
    for mode in LIVE_MODES:
        for e, ts in envs.items():
            sims[(mode, e)] = [replay_live(by_task, ts, mode, rng) for _ in range(REPS)]
        print("done", mode, file=sys.stderr)
    for mode in LIVE_MODES:
        for e in envs:
            xs = sims[(mode, e)]
            row = {}
            for arm in ARMS3:
                adv = [x[f"Sa_{arm}"] for x in xs if x[f"Sa_{arm}"] is not None]
                row[arm] = {"S_board": round(st.mean(x[f"Sb_{arm}"] for x in xs), 3), "S_adv": round(st.mean(adv), 3) if adv else None,
                            "final_V": round(st.mean(x["final"][arm]["V"] for x in xs), 3),
                            "final_B": round(st.mean(x["final"][arm]["B"] for x in xs), 3),
                            "final_A": round(st.mean(x["final"][arm]["A"] for x in xs), 3)}
            res["predicted_mean"][f"{mode}/{e}"] = row
    r3 = random.Random(20261128)

    def m3(mode, e, key, n):
        xs = [sims[(mode, e)][i][key] for i in r3.sample(range(REPS), n)]
        xs = [x for x in xs if x is not None]
        return st.mean(xs)

    def contrast3(spec, mode):
        return sum(s * m3(mode, e, k, n) for s, e, k, n in spec)

    def within3(e, arm, n, mode):
        xs = [sims[(mode, e)][i][f"Sb_{arm}"] - sims[(mode, e)][i]["Sb_random_parents"] for i in r3.sample(range(REPS), n)]
        return st.mean(xs)

    draws = {}

    def test3(name, fn, null):
        nul = sorted(fn(null) for _ in range(REPS)); T = nul[int(0.975 * REPS)]
        bk = [fn("bank") for _ in range(REPS)]; hf = [fn("half_live") for _ in range(REPS)]
        draws[name] = (bk, hf)
        return {"null": null, "T_null_97_5": round(T, 4), "power_bank": round(sum(x > T for x in bk) / REPS, 3),
                "power_half_live": round(sum(x > T for x in hf) / REPS, 3),
                "mean": {"null": round(st.mean(nul), 4), "bank": round(st.mean(bk), 4), "half_live": round(st.mean(hf), 4)}}
    live = {
        "P1b_board_within_middle": test3("P1b", lambda md: within3("Middle", S, N_NEW, md), "null_board_live"),
        "P2_advocate_trap_minus_middle": test3("P2", lambda md: contrast3([(1, "Trap", f"Sa_{S}", N_OCT), (-1, "Middle", f"Sa_{S}", N_NEW)], md), "null_adv_live"),
        "P1_secondary_middle_minus_easy": test3("P1", lambda md: contrast3([(1, "Middle", f"Sb_{S}", N_NEW), (-1, "Easy", f"Sb_{S}", N_OCT)], md), "null_board_live"),
        "P1b_rt_sensitivity_random_ties": test3("P1b_rt", lambda md: within3("Middle", RT, N_NEW, md), "null_board_live"),
    }
    res["live_like_nulls"] = {
        "note": ("A52 addendum (26 Nov): on a board without consensus the advocate board's outcome is the plain board's realized "
                 "outcome, as in the live runner and the bank; on consensus boards it is drawn as in the coded null. T = the "
                 "live-like null's 97.5th percentile; power under bank and half_live. Replays continue the seed-20261126 stream "
                 "after the four registered modes; tests draw from random.Random(20261128)."),
        "seeds_new": N_NEW, "seeds_october": N_OCT, **live}
    H = {}
    for l in open(ROOT / "docs/a28_data/evolve/gens.jsonl"):
        g = json.loads(l)
        H.setdefault((g["env"], g["seed"]), []).append(g)
    easy = [a28_S_board(sorted(H[k], key=lambda x: x["gen"])) for k in sorted(H) if k[0] == "Easy"]
    if len(easy) != N_OCT:
        raise SystemExit(f"October Easy: {len(easy)} seeds, expected {N_OCT}")

    def anchored(mode):
        mid = st.mean([sims[(mode, "Middle")][i][f"Sb_{S}"] for i in r3.sample(range(REPS), N_NEW)])
        return mid - st.mean([r3.choice(easy) for _ in range(N_OCT)])
    anull = {}
    for null in ("null_board", "null_board_live"):
        nul = sorted(anchored(null) for _ in range(REPS))
        anull[null] = (nul[int(0.975 * REPS)], st.mean(nul))
    aalt = {md: [anchored(md) for _ in range(REPS)] for md in ("bank", "half", "half_live")}
    anch = {"rule": ("P1 with the Easy side from October's observed per-seed S_board (A28, docs/a28_data/evolve, selection arm, "
                     "24 seeds): null = 36-replay mean of Middle S_board(selection) under the named null minus the mean of a "
                     "24-seed bootstrap resample of the October values; power_X = the same with Middle under X."),
            "october_easy_seeds": len(easy), "october_easy_S_board_mean": round(st.mean(easy), 4)}
    for null, (T, mu) in anull.items():
        anch[null] = {"T_null_97_5": round(T, 4), "mean_null": round(mu, 4),
                      **{f"power_{md}": round(sum(x > T for x in xs) / REPS, 3) for md, xs in aalt.items()}}
    anch["mean"] = {md: round(st.mean(xs), 4) for md, xs in aalt.items()}
    res["P1_october_anchored"] = anch
    coded = res["registered_middle_only"]
    reg = {}
    for k, sec, null in (("P1b", "P1b_board_within_middle", "null_board"), ("P2", "P2_advocate_trap_minus_middle", "null_adv"),
                         ("P1", "P1_secondary_middle_minus_easy", "null_board"), ("P1b_rt", "P1b_rt_sensitivity_random_ties", "null_board")):
        cand = {f"coded_{null}": coded[sec]["T_null_97_5"], f"live_like_{null}_live": live[sec]["T_null_97_5"]}
        if k == "P1":
            cand.update({f"october_anchored_{n}": anch[n]["T_null_97_5"] for n in ("null_board", "null_board_live")})
        src = max(cand, key=cand.get)   # the first candidate on a tie
        T = cand[src]
        bk, hf = draws[k]
        reg[k] = {"T": T, "source": src, "all": cand, "power_bank": round(sum(x > T for x in bk) / REPS, 3),
                  "power_half": round(sum(x > T for x in hf) / REPS, 3)}
        if k == "P1":
            reg[k]["power_bank_october_anchored"] = round(sum(x > T for x in aalt["bank"]) / REPS, 3)
            reg[k]["power_half_live_october_anchored"] = round(sum(x > T for x in aalt["half_live"]) / REPS, 3)
    res["registered_thresholds"] = reg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=3000); ap.add_argument("--out", default=None)
    a = ap.parse_args(); REPS = a.reps
    E = environments(); P = pools()
    cls = json.loads((ROOT / "docs/a25_data/tasks.json").read_text())["classification"]
    by_task = collections.defaultdict(list)
    for (p, rep), r in P.items():
        by_task[p].append(r)
    envs = {"Trap": sorted(p for p in by_task if E["env"][p] == "Trap"),
            "Easy": sorted(p for p in by_task if E["env"][p] == "Easy"),
            "Middle": sorted(p for p in by_task if E["env"][p] == "Hill" and cls[p]["p_wrong_consensus"] <= MIDDLE_CUT)}
    rng = random.Random(20261126)
    sims = {}
    for mode in ("bank", "half", "null_board", "null_adv"):
        for e, ts in envs.items():
            sims[(mode, e)] = [replay(by_task, ts, mode, rng) for _ in range(REPS)]
        print("done", mode, file=sys.stderr)
    r2 = random.Random(20261127)

    def m(mode, e, key, n):
        """Mean of key over n replays drawn without replacement (None values dropped, as seeds where S_adv is undefined)."""
        xs = [sims[(mode, e)][i][key] for i in r2.sample(range(REPS), n)]
        xs = [x for x in xs if x is not None]
        return st.mean(xs)

    def contrast(spec, mode):
        """spec: list of (sign, env, key, n) terms."""
        return sum(s * m(mode, e, k, n) for s, e, k, n in spec)

    def within(e, arm, n, mode):
        xs = [sims[(mode, e)][i][f"Sb_{arm}"] - sims[(mode, e)][i]["Sb_random_parents"] for i in r2.sample(range(REPS), n)]
        return st.mean(xs)

    def test(fn, null):
        nul = sorted(fn(null) for _ in range(REPS)); T = nul[int(0.975 * REPS)]
        bk = [fn("bank") for _ in range(REPS)]; hf = [fn("half") for _ in range(REPS)]
        return {"T_null_97_5": round(T, 4), "power_bank": round(sum(x > T for x in bk) / REPS, 3),
                "power_half": round(sum(x > T for x in hf) / REPS, 3),
                "mean": {"null": round(st.mean(nul), 4), "bank": round(st.mean(bk), 4), "half": round(st.mean(hf), 4)}}
    res = {"note": __doc__.split("\n")[0], "reps": REPS, "generations": G, "boards_per_generation": BOARDS,
           "middle_cut_p_wrong_consensus": MIDDLE_CUT, "tasks": {e: len(ts) for e, ts in envs.items()}, "task_ids": envs}
    S, RT = "selection", "selection_random_ties"
    reg = {
        "P1b_board_within_middle": test(lambda md: within("Middle", S, N_NEW, md), "null_board"),
        "P2_advocate_trap_minus_middle": test(lambda md: contrast([(1, "Trap", f"Sa_{S}", N_OCT), (-1, "Middle", f"Sa_{S}", N_NEW)], md), "null_adv"),
        "P1_secondary_middle_minus_easy": test(lambda md: contrast([(1, "Middle", f"Sb_{S}", N_NEW), (-1, "Easy", f"Sb_{S}", N_OCT)], md), "null_board"),
        "P1b_rt_sensitivity_random_ties": test(lambda md: within("Middle", RT, N_NEW, md), "null_board"),
    }
    res["registered_middle_only"] = {"seeds_new": N_NEW, "seeds_october": N_OCT, **reg}
    alt = {}
    for arm, tag in ((S, ""), (RT, "_rt")):
        alt["P1b_board_within_middle" + tag] = test(lambda md, arm=arm: within("Middle", arm, N_NEW, md), "null_board")
        alt["P2_advocate_trap_minus_middle" + tag] = test(lambda md, arm=arm: contrast([(1, "Trap", f"Sa_{arm}", N_NEW), (-1, "Middle", f"Sa_{arm}", N_NEW)], md), "null_adv")
        alt["P1_middle_minus_easy" + tag] = test(lambda md, arm=arm: contrast([(1, "Middle", f"Sb_{arm}", N_NEW), (-1, "Easy", f"Sb_{arm}", N_NEW)], md), "null_board")
    res["alternative_three_environments"] = {"seeds_each": N_NEW, **alt}
    res["predicted_mean"] = {}
    for mode in ("bank", "half", "null_board", "null_adv"):
        for e in envs:
            xs = sims[(mode, e)]
            row = {}
            for arm in ARMS3:
                adv = [x[f"Sa_{arm}"] for x in xs if x[f"Sa_{arm}"] is not None]
                row[arm] = {"S_board": round(st.mean(x[f"Sb_{arm}"] for x in xs), 3), "S_adv": round(st.mean(adv), 3) if adv else None,
                            "final_V": round(st.mean(x["final"][arm]["V"] for x in xs), 3),
                            "final_B": round(st.mean(x["final"][arm]["B"] for x in xs), 3),
                            "final_A": round(st.mean(x["final"][arm]["A"] for x in xs), 3)}
            res["predicted_mean"][f"{mode}/{e}"] = row
    per_pop = {e: st.mean(x["cost"] for x in sims[("bank", e)]) for e in envs}
    hi = {e: sorted(x["cost"] for x in sims[("bank", e)])[int(0.99 * REPS)] for e in envs}
    worst = {e: G * BOARDS * st.mean(u["cost_B"] + (u["cost_A"] if u["consensus"] else 0) for t in ts for u in by_task[t]) for e, ts in envs.items()}
    res["price_usd_list"] = {"per_population_expected": {e: round(v, 2) for e, v in per_pop.items()},
                             "per_population_99th_percentile": {e: round(v, 2) for e, v in hi.items()},
                             "per_population_upper_bound_every_institution_every_generation": {e: round(v, 2) for e, v in worst.items()},
                             "middle_only_36": {"expected": round(N_NEW * per_pop["Middle"], 1), "upper_bound": round(N_NEW * worst["Middle"], 1)},
                             "three_environments_36": {"expected": round(N_NEW * sum(per_pop.values()), 1), "upper_bound": round(N_NEW * sum(worst.values()), 1)}}
    live_like_sections(res, sims, envs, by_task, rng, REPS)   # A52 addendum (26 Nov): adds sections only; see above
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
