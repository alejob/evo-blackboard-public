"""A28 power and price (offline, no calls; computed before any registration): the three-role evolution replayed on
banked natural pools, with A28's two-gene rules (scripts/a28/common.evolve2).

The bank: A10's 474 natural curve pools (158 tasks x 3; each pool is 10 of Luna's blind answers, the first 5 posted).
For each pool: voting (plurality of the 10), the plain board (5 + 5 with reasons and confidence; A10) and the triggered
advocate board (A22's advocate and 4 deciders where 3 or more of the 5 posted answers agree, the plain board elsewhere);
and the tokens the plain board's 5 deliberator calls and the advocate board's 5 calls used.
Environments, by Luna's solve rate over all its banked proposer answers on the task (about 400 per task): Trap = A25's 13
trap tasks; Easy = solve rate above 0.5; Hill = 0.05 to 0.5; Hard = below 0.05 (not used); Trap tasks excluded from the
others. Each generation's 36 boards: a task drawn uniformly from the environment, then one of its 3 pools.
Modes: bank (as measured); null_board (B and A take V's outcome on an independently drawn pool of the same task: no
institution pays, with the pool-to-pool noise a live run has); null_adv (A takes B's outcome on an independently drawn
pool of the same task: the advocate adds nothing, the board pays as measured); half (each of B and A takes V's outcome on
the same pool with probability 0.5, independently: both increments halved).
Primaries (as proposed for registration; two, so each threshold is the null's 97.5th percentile):
  P1, the board evolves where it pays: 24-seed mean of S_board(Hill) - S_board(Easy); null null_board.
  P2, the adversary evolves on top of it where it pays: 24-seed mean of S_adv(Trap) - S_adv(Hill), where S_adv is the
      advocate's mean share among the selection arm's board groups (generations with any board group); null null_adv.
Price: for every replayed population, the calls its generations need (the plain board on every board when B is present,
or when A is present and the board has no consensus; the advocate board on consensus boards when A is present; voting
needs none), priced at Luna's list price from the banked tokens. 2,000 replays per environment and mode (seed
20261006), 2,000 resampled 24-seed sets (seed 20261007).
Usage: power_and_price.py [--out FILE] [--generations 12]"""
from __future__ import annotations
import argparse, collections, json, pathlib, random, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.a17.planted_board import load_proposals
from scripts.a28.common import S_advocate_given_board, S_board, evolve2

ROOT = pathlib.Path(__file__).resolve().parents[2]
BOARDS, N, REPS = 36, 24, 2000
PRICE_IN, PRICE_OUT = 0.10, 0.50


def environments() -> dict:
    atlas = json.loads((ROOT / "docs/a10_data/a10_task_atlas.json").read_text())
    ids = {t["problem_id"] for b, v in atlas.items() for t in v["tasks"]}
    props = load_proposals(ids)
    trap = set(json.loads((ROOT / "docs/a25_data/tasks.json").read_text())["trap"])
    solo = {p: sum(q["exact"] for q in ps) / len(ps) for p, ps in props.items()}
    env = {p: "Trap" if p in trap else ("Easy" if solo[p] > 0.5 else ("Hill" if solo[p] >= 0.05 else "Hard")) for p in ids}
    return {"env": env, "solo": solo}


def pools() -> dict:
    """(task, rep) -> outcomes, consensus flag and list-price costs."""
    rows = {}
    for f in sorted((ROOT / "docs/a10_data/curve_rows").glob("curve_*_rows.jsonl")):
        for l in open(f):
            r = json.loads(l); rows[(r["problem_id"], r["rep"])] = {"task": r["problem_id"], "V": int(r["pure_sampling_10"]), "B": int(r["5+5_all_prc"])}
    for l in open(ROOT / "docs/a22_data/curve_rows.jsonl"):
        r = json.loads(l); k = (r["problem_id"], r["rep"])
        cons = r["lead_count"] >= 3
        rows[k].update(consensus=cons, A=int(r["DA"]["board_correct"]) if cons else rows[k]["B"])
    tok = collections.defaultdict(lambda: [0, 0])
    for run in ("a10_curve_arc1_luna6", "a10_curve_arc1_mid_luna6", "a10_curve_arc2_luna6"):
        for l in open(ROOT / "runs/probes" / run / "calls.jsonl"):
            c = json.loads(l)
            if c.get("phase") == "5+5_all_prc" and not c.get("is_retry_source"):
                t = tok[("B", c["problem_id"], c["rep"])]; t[0] += c.get("prompt_tokens") or 0; t[1] += c.get("completion_tokens") or 0
    for l in open(ROOT / "runs/a22/curve/calls.jsonl"):
        c = json.loads(l)
        if c.get("role") in ("advocate", "decider") and not c.get("is_retry_source"):
            t = tok[("A", c["problem_id"], c["rep"])]; t[0] += c.get("prompt_tokens") or 0; t[1] += c.get("completion_tokens") or 0
    for k, r in rows.items():
        r["cost_B"] = (tok[("B",) + k][0] * PRICE_IN + tok[("B",) + k][1] * PRICE_OUT) / 1e6
        r["cost_A"] = (tok[("A",) + k][0] * PRICE_IN + tok[("A",) + k][1] * PRICE_OUT) / 1e6
    return rows


def replay(units_by_task: dict, tasks: list, mode: str, rng: random.Random, generations: int):
    cost = [0.0]

    def sample(g):
        out = []
        for _ in range(BOARDS):
            t = rng.choice(tasks)
            out.append(rng.choice(units_by_task[t]))
        return out

    def outcome(ph, u):
        if ph == "V":
            return u["V"]
        if mode == "null_board":
            return rng.choice(units_by_task[u["task"]])["V"]
        if mode == "half" and rng.random() < 0.5:
            return u["V"]
        if ph == "A" and mode == "null_adv":
            return rng.choice(units_by_task[u["task"]])["B"]
        return u[ph]

    def evaluate(g, boards, need):
        for u in boards:   # the calls this generation needs
            if "B" in need or ("A" in need and not u["consensus"]):
                cost[0] += u["cost_B"]
            if "A" in need and u["consensus"]:
                cost[0] += u["cost_A"]
        return {ph: [outcome(ph, u) for u in boards] for ph in need}
    h = evolve2(evaluate, sample, lambda g, arm: rng, generations=generations)
    return h, cost[0]


def first_gen(h, key, arm="selection", level=0.5):
    for x in h:
        v = x["share"][arm][key]
        if v is not None and v >= level:
            return x["gen"]
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); ap.add_argument("--generations", type=int, default=12)
    a = ap.parse_args()
    E = environments(); P = pools()
    by_task = collections.defaultdict(list)
    for (p, rep), r in P.items():
        by_task[p].append(r)
    envs = {e: sorted(p for p in by_task if E["env"][p] == e) for e in ("Trap", "Hill", "Easy")}
    rng = random.Random(20261006)
    sims = {}
    for mode in ("bank", "null_board", "null_adv", "half"):
        for e, ts in envs.items():
            sims[(mode, e)] = [replay(by_task, ts, mode, rng, a.generations) for _ in range(REPS)]
    r2 = random.Random(20261007)

    def sets(stat, mode, e1, e2):
        out = []
        for _ in range(REPS):
            i1, i2 = r2.sample(range(REPS), N), r2.sample(range(REPS), N)
            pairs = [(stat(sims[(mode, e1)][i][0]), stat(sims[(mode, e2)][j][0])) for i, j in zip(i1, i2)]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            out.append(st.mean(x - y for x, y in pairs))
        return out
    res = {"note": __doc__.split("\n")[0], "generations": a.generations, "tasks": {e: len(ts) for e, ts in envs.items()},
           "bank_means_by_environment": {e: {ph: round(st.mean(u[ph] for t in ts for u in by_task[t]), 3) for ph in ("V", "B", "A")}
                                         for e, ts in envs.items()}}
    for name, stat, null, e1, e2 in (("P1_board", S_board, "null_board", "Hill", "Easy"),
                                     ("P2_advocate", S_advocate_given_board, "null_adv", "Trap", "Hill")):
        nul = sorted(sets(stat, null, e1, e2)); T = nul[int(0.975 * len(nul))]
        bk, hf = sets(stat, "bank", e1, e2), sets(stat, "half", e1, e2)
        res[name] = {"contrast": f"{e1} - {e2}", "null_mode": null, "T_null_97_5": round(T, 4),
                     "power_bank": round(sum(x > T for x in bk) / REPS, 3), "power_half": round(sum(x > T for x in hf) / REPS, 3),
                     "mean_contrast": {"null": round(st.mean(nul), 4), "bank": round(st.mean(bk), 4), "half": round(st.mean(hf), 4)}}
    res["mean_S"] = {}
    for mode in ("bank", "half", "null_board", "null_adv"):
        for e in envs:
            hs = [h for h, _ in sims[(mode, e)]]
            adv = [S_advocate_given_board(h) for h in hs]
            adv = [x for x in adv if x is not None]
            res["mean_S"][f"{mode}/{e}"] = {"board": round(st.mean(S_board(h) for h in hs), 3),
                                            "advocate_given_board": round(st.mean(adv), 3) if adv else None,
                                            "final_board": round(st.mean(h[-1]["share"]["selection"]["board"] for h in hs), 3),
                                            "final_A": round(st.mean(h[-1]["share"]["selection"]["A"] for h in hs), 3)}
    for e in envs:   # timing (bank): first generation at which the board, then the advocate among boards, reach half
        hs = [h for h, _ in sims[("bank", e)]]
        fb = [first_gen(h, "board") for h in hs]; fa = [first_gen(h, "advocate_given_board") for h in hs]
        res.setdefault("timing_bank", {})[e] = {"board_reaches_half_share": round(sum(x is not None for x in fb) / len(fb), 3),
                                                "median_gen_board_half": st.median([x for x in fb if x is not None]) if any(x is not None for x in fb) else None,
                                                "advocate_reaches_half_of_boards": round(sum(x is not None for x in fa) / len(fa), 3),
                                                "median_gen_advocate_half": st.median([x for x in fa if x is not None]) if any(x is not None for x in fa) else None}
    price = {}
    for mode in ("bank", "half"):
        per_env = {e: [c for _, c in sims[(mode, e)]] for e in envs}
        tot = []
        rngp = random.Random(20261008)
        for _ in range(REPS):
            tot.append(sum(sum(rngp.choice(per_env[e]) for _ in range(N)) for e in envs))
        tot.sort()
        price[mode] = {"mean_per_population_usd_list": {e: round(st.mean(v), 2) for e, v in per_env.items()},
                       "total_24_seeds_3_envs_usd_list": {"mean": round(st.mean(tot), 1), "p95": round(tot[int(0.95 * len(tot))], 1)}}
    worst = {e: a.generations * BOARDS * st.mean(u["cost_B"] + (u["cost_A"] if u["consensus"] else 0) for t in ts for u in by_task[t])
             for e, ts in envs.items()}
    price["upper_bound_all_phenotypes_every_generation_usd_list"] = round(N * sum(worst.values()), 1)
    price["key_usage_to_list_ratio_A25_A27"] = 0.96
    res["price"] = price
    txt = json.dumps(res, indent=1)
    if a.out:
        (ROOT / a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
