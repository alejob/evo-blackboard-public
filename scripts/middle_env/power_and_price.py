"""Luna middle-environment power and price (offline, no calls; computed before any registration, 22 Nov 2026).

Question (Alejandro's briefing of 22 Nov, test 1): beside A28's Easy and Trap environments, add a MIDDLE environment where
the plain board pays and the devil's advocate adds little. Prediction: Easy stays voting, Middle evolves the plain board and
stops there, Trap evolves board + advocate.

Everything is A28's machinery (scripts/a28/power_and_price.py and scripts/a28/common.py), unchanged, with three additions:
  1. Middle cells defined from PROPOSER answers only (no board outcome is used to define them): A28's Hill band (Luna solo
     rate 0.05 to 0.5, trap tasks excluded) restricted by A25's p_wrong_consensus (the chance that 3 or more of 5 posted
     answers agree on the same WRONG grid; docs/a25_data/tasks.json). The advocate acts only on consensus boards and can
     rescue only a wrong one, so a low p_wrong_consensus bounds how much it can add. Primary cut: p_wrong_consensus <= 0.05,
     fixed before any board outcome on these cells was looked at. Sensitivity: 0.02, 0.10, and A28's whole Hill band.
  2. A tie-rule option: 'incumbent' (A11/A28: ties to the genotype with more evaluations, then index) or 'random' (ties
     broken at random), because a near-silent advocate gene ties the plain board often and A11's rule favors the
     incumbent (A28: 88 of 126 B-vs-A generations tied on Easy).
  3. Seeds per environment N in {24, 36, 48}, and a price for each design, plus the pre-launch payoff check on fresh pools.
Primaries (two, so each threshold is the null's 97.5th percentile at that N):
  P1, the board evolves where it pays:          N-seed mean of S_board(Middle) - S_board(Easy); null null_board.
  P2, the advocate evolves only where it pays:  N-seed mean of S_adv(Trap) - S_adv(Middle);     null null_adv.
  P1b (candidate replacement for P1, robust to the tie rule): N-seed mean, in Middle, of S_board(selection) - S_board(random
      parents); null null_board.
Usage: power_and_price.py [--reps 2000] [--out FILE]"""
from __future__ import annotations
import argparse, collections, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a28.common import S_advocate_given_board, S_board, phenotype, shares, ARMS, PHENOTYPES
from scripts.a28.power_and_price import environments, pools, BOARDS

ROOT = pathlib.Path(__file__).resolve().parents[2]
NS = (24, 36, 48)
CUTS = {"Middle05": 0.05, "Middle02": 0.02, "Middle10": 0.10, "Hill": 1.01}
PRIMARY = "Middle05"


def next_population(P, acc, evals, arm, rng, survivors, flip, tie):
    pop = len(P)
    if arm == "selection":
        if tie == "incumbent":
            order = sorted(range(pop), key=lambda i: (-acc[phenotype(P[i])], -evals[P[i]], i))
        else:
            idx = list(range(pop)); rng.shuffle(idx)
            order = sorted(idx, key=lambda i: -acc[phenotype(P[i])])
        parents = [P[i] for i in order[:survivors]]
        elites = list(parents)
    else:
        parents = [rng.choice(P) for _ in range(survivors)]
        elites = [rng.choice(P) for _ in range(survivors)]
    kids = []
    while len(kids) < pop - survivors:
        p1, p2 = rng.choice(parents), rng.choice(parents)
        c = tuple(rng.choice((p1[j], p2[j])) for j in range(2))
        c = tuple(1 - x if rng.random() < flip else x for x in c)
        kids.append(c)
    return elites + kids


def evolve(evaluate, sample, rng, tie, generations=12, population=12, survivors=4, flip=0.1):
    """scripts/a28/common.evolve2 with the tie option (identical to it when tie == 'incumbent')."""
    arms = {a: [(0, 0)] * population for a in ARMS}
    evals = {a: {} for a in ARMS}
    history = []
    for g in range(generations):
        boards = sample(g)
        need = sorted({phenotype(x) for a in ARMS for x in arms[a]}, key=PHENOTYPES.index)
        out = evaluate(g, boards, need)
        acc = {ph: sum(v) / len(v) for ph, v in out.items()}
        history.append({"gen": g, "share": {a: shares(P) for a, P in arms.items()}})
        for a, P in arms.items():
            for gt in set(P):
                evals[a][gt] = evals[a].get(gt, 0) + len(boards) * P.count(gt)
        if g < generations - 1:
            for a in ARMS:
                arms[a] = next_population(arms[a], acc, evals[a], a, rng, survivors, flip, tie)
    return history


def replay(by_task, tasks, mode, rng, tie, generations=12):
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
    h = evolve(evaluate, sample, rng, tie, generations)
    return {"S_board": S_board(h), "S_adv": S_advocate_given_board(h),
            "S_board_ctrl": st.mean(x["share"]["random_parents"]["board"] for x in h[1:]),
            "S_adv_ctrl": (lambda xs: st.mean(xs) if xs else None)([x["share"]["random_parents"]["advocate_given_board"] for x in h[1:] if x["share"]["random_parents"]["advocate_given_board"] is not None]),
            "final_board": h[-1]["share"]["selection"]["board"], "final_A": h[-1]["share"]["selection"]["A"],
            "final_B": h[-1]["share"]["selection"]["B"], "cost": cost[0],
            "S_board_sel_minus_ctrl": S_board(h) - st.mean(x["share"]["random_parents"]["board"] for x in h[1:])}


def cluster_ci(tasks, by_task, f, rng, draws=4000):
    """Task-clustered bootstrap of the pool mean of f(u)."""
    def est(ts):
        xs = [f(u) for t in ts for u in by_task[t]]
        return st.mean(xs)
    pt = est(tasks)
    bs = sorted(est([rng.choice(tasks) for _ in tasks]) for _ in range(draws))
    return [round(100 * pt, 1), round(100 * bs[int(0.025 * draws)], 1), round(100 * bs[int(0.975 * draws)], 1)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=2000); ap.add_argument("--out", default=None)
    a = ap.parse_args(); REPS = a.reps
    E = environments(); P = pools()
    cls = json.loads((ROOT / "docs/a25_data/tasks.json").read_text())["classification"]
    by_task = collections.defaultdict(list)
    for (p, rep), r in P.items():
        by_task[p].append(r)
    envs = {"Trap": sorted(p for p in by_task if E["env"][p] == "Trap"),
            "Easy": sorted(p for p in by_task if E["env"][p] == "Easy")}
    for name, cut in CUTS.items():
        envs[name] = sorted(p for p in by_task if E["env"][p] == "Hill" and cls[p]["p_wrong_consensus"] <= cut)
    rb = random.Random(20261122)
    res = {"note": __doc__.split("\n")[0], "primary_middle": PRIMARY, "cuts_p_wrong_consensus": CUTS,
           "tasks": {e: len(ts) for e, ts in envs.items()}, "task_ids": envs,
           "proposer_stats": {e: {"solo": round(st.mean(E["solo"][p] for p in ts), 3),
                                  "p_consensus": round(st.mean(cls[p]["p_consensus"] for p in ts), 3),
                                  "p_wrong_consensus": round(st.mean(cls[p]["p_wrong_consensus"] for p in ts), 3)} for e, ts in envs.items()},
           "bank_pp_task_clustered_95": {}}
    for e, ts in envs.items():
        res["bank_pp_task_clustered_95"][e] = {
            "V": cluster_ci(ts, by_task, lambda u: u["V"], rb), "B": cluster_ci(ts, by_task, lambda u: u["B"], rb),
            "A": cluster_ci(ts, by_task, lambda u: u["A"], rb),
            "B_minus_V": cluster_ci(ts, by_task, lambda u: u["B"] - u["V"], rb),
            "A_minus_B": cluster_ci(ts, by_task, lambda u: u["A"] - u["B"], rb),
            "share_consensus_pools": round(st.mean(u["consensus"] for t in ts for u in by_task[t]), 3)}
    rng = random.Random(20261123)
    sims = {}
    for tie in ("incumbent", "random"):
        for mode in ("bank", "null_board", "null_adv", "half"):
            for e, ts in envs.items():
                sims[(tie, mode, e)] = [replay(by_task, ts, mode, rng, tie) for _ in range(REPS)]
        print("done tie", tie, file=sys.stderr)
    r2 = random.Random(20261124)

    def sets(tie, key, mode, e1, e2, n):
        out = []
        for _ in range(REPS):
            i1, i2 = r2.sample(range(REPS), n), r2.sample(range(REPS), n)
            pairs = [(sims[(tie, mode, e1)][i][key], sims[(tie, mode, e2)][j][key]) for i, j in zip(i1, i2)]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            out.append(st.mean(x - y for x, y in pairs))
        return out
    def sets1(tie, key, mode, e, n):
        return [st.mean(sims[(tie, mode, e)][i][key] for i in r2.sample(range(REPS), n)) for _ in range(REPS)]
    power = {}
    for tie in ("incumbent", "random"):
        for mid in CUTS:
            for n in NS:
                row = {}
                for name, key, null, e1, e2 in (("P1_board", "S_board", "null_board", mid, "Easy"),
                                                ("P2_advocate", "S_adv", "null_adv", "Trap", mid)):
                    nul = sorted(sets(tie, key, null, e1, e2, n)); T = nul[int(0.975 * len(nul))]
                    bk, hf = sets(tie, key, "bank", e1, e2, n), sets(tie, key, "half", e1, e2, n)
                    row[name] = {"contrast": f"{e1} - {e2}", "T": round(T, 4), "power_bank": round(sum(x > T for x in bk) / REPS, 3),
                                 "power_half": round(sum(x > T for x in hf) / REPS, 3),
                                 "mean": {"null": round(st.mean(nul), 4), "bank": round(st.mean(bk), 4), "half": round(st.mean(hf), 4)}}
                nul = sorted(sets1(tie, "S_board_sel_minus_ctrl", "null_board", mid, n)); T = nul[int(0.975 * len(nul))]
                bk, hf = sets1(tie, "S_board_sel_minus_ctrl", "bank", mid, n), sets1(tie, "S_board_sel_minus_ctrl", "half", mid, n)
                row["P1b_board_within_middle"] = {"contrast": f"{mid}: selection - random parents", "T": round(T, 4),
                                                  "power_bank": round(sum(x > T for x in bk) / REPS, 3), "power_half": round(sum(x > T for x in hf) / REPS, 3),
                                                  "mean": {"null": round(st.mean(nul), 4), "bank": round(st.mean(bk), 4), "half": round(st.mean(hf), 4)}}
                power[f"{tie}/{mid}/N{n}"] = row
    res["power"] = power
    res["mean_S"] = {}
    for tie in ("incumbent", "random"):
        for mode in ("bank", "null_adv", "null_board", "half"):
            for e in envs:
                xs = sims[(tie, mode, e)]
                adv = [x["S_adv"] for x in xs if x["S_adv"] is not None]
                advc = [x["S_adv_ctrl"] for x in xs if x["S_adv_ctrl"] is not None]
                res["mean_S"][f"{tie}/{mode}/{e}"] = {"S_board": round(st.mean(x["S_board"] for x in xs), 3),
                                                      "S_board_control": round(st.mean(x["S_board_ctrl"] for x in xs), 3),
                                                      "S_adv": round(st.mean(adv), 3) if adv else None,
                                                      "S_adv_control": round(st.mean(advc), 3) if advc else None,
                                                      "final_V": round(st.mean(1 - x["final_board"] for x in xs), 3),
                                                      "final_B": round(st.mean(x["final_B"] for x in xs), 3),
                                                      "final_A": round(st.mean(x["final_A"] for x in xs), 3)}
    # price: per-population list price by environment (bank mode, incumbent ties: the registered rule), and designs
    per_pop = {e: st.mean(x["cost"] for x in sims[("incumbent", "bank", e)]) for e in envs}
    per_pop_rand = {e: st.mean(x["cost"] for x in sims[("random", "bank", e)]) for e in envs}
    designs = {}
    for n in NS:
        designs[f"middle_only_N{n}"] = round(n * per_pop[PRIMARY], 1)
        designs[f"three_envs_N{n}"] = round(n * (per_pop["Trap"] + per_pop["Easy"] + per_pop[PRIMARY]), 1)
    worst = {e: 12 * BOARDS * st.mean(u["cost_B"] + (u["cost_A"] if u["consensus"] else 0) for t in ts for u in by_task[t]) for e, ts in envs.items()}
    res["price_usd_list"] = {"per_population_incumbent_ties": {e: round(v, 2) for e, v in per_pop.items()},
                             "per_population_random_ties": {e: round(v, 2) for e, v in per_pop_rand.items()},
                             "designs_expected": designs,
                             "upper_bound_per_population": {e: round(v, 2) for e, v in worst.items()},
                             "key_usage_to_list_ratio_A25_A27": 0.96,
                             "A28_check": "A28 bank predicted $6.04 Trap and $3.20 Easy per population ($222 for 24+24); the live run cost $221.62 at list price"}
    # pre-launch payoff check on fresh pools: cost per pool (plain board on every pool, advocate board on consensus pools)
    pc = {}
    for e in envs:
        us = [u for t in envs[e] for u in by_task[t]]
        per_pool = st.mean(u["cost_B"] + (u["cost_A"] if u["consensus"] else 0) for u in us)
        pc[e] = {"usd_per_pool": round(per_pool, 4)}
        for k in (6, 10, 20):
            pc[e][f"pools_{k}_per_task_usd"] = round(k * len(envs[e]) * per_pool, 2)
    res["prelaunch_payoff_check_price"] = pc
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
