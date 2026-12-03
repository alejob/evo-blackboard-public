"""A45 step 4 (offline replay, no calls; 27 October 2026): a contract-choice gene under the market. The plan, measures and
stop rule were fixed before any result: docs/a45_contract_replay_plan_2026-10-27.md.

The gene: 12 bits, one per contract (the seed's 12 puzzles); a voting group delivers on a puzzle only if its bit is on
and it has a readable answer. Payoffs, evolution, answers and seeds as in step 3 (scripts/a45/bid_replay.py), with
uniform crossover per bit and a mutation that flips one bit (one of 17 genes: the registered genome's 5, inert here,
and the 12 bits).

    python scripts/a45/contract_replay.py [--n 4000] [--variants primary,all_bid,half_penalty]"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from scripts.a45.bid_replay import DATA, OTHER, TABLE, build, nanmean, shared_pools  # noqa: E402

K = 12
VARIANTS = {"primary": dict(c=1.0, start="half"), "all_bid": dict(c=1.0, start="all"), "half_penalty": dict(c=0.5, start="half")}


def outcomes(pop, shared, tasks):
    """Per group [(task, delivered, right)]: voters share the firm's pool, so only the bit decides delivery."""
    return [[(t, bool(bits >> i & 1) and shared[t][1] >= 1, bool(bits >> i & 1) and shared[t][1] >= 1 and shared[t][0])
             for i, t in enumerate(tasks)] for bits in pop]


def value(rule, q):
    return 1.0 if rule == "isolated" else 1.0 - (q / 2 if rule == "split" else q)


def payoffs(rows, rule, q, c):
    return [[0.0 if not d else (value(rule, q[t]) if r else -c) for t, d, r in row] for row in rows]


def q_right(rows, tasks):
    return {t: sum(row[i][2] for row in rows) / len(rows) for i, t in enumerate(tasks)}


def ranks(pop, pay, memory):
    by = defaultdict(list)
    for g, p in zip(pop, pay):
        by[g].extend(p)
    for g, xs in by.items():
        memory[g] += len(xs)
    r = [0] * len(pop)
    for pos, (_, _, i) in enumerate(sorted((-st.mean(by[g]), -memory[g], i) for i, g in enumerate(pop))):
        r[i] = pos
    return r


def breed(pop, r, rng, control=False, survivors=4, mutation_prob=0.6):
    n = len(pop)
    if control:
        parents = [rng.choice(pop) for _ in range(survivors)]; elites = [rng.choice(pop) for _ in range(survivors)]
    else:
        parents = [pop[i] for i in sorted(range(n), key=lambda i: r[i])[:survivors]]; elites = list(parents)
    kids = []
    while len(kids) < n - survivors:
        a, b = rng.choice(parents), rng.choice(parents)
        child = sum((rng.choice((a, b)) >> i & 1) << i for i in range(K))
        if rng.random() < mutation_prob:
            gene = rng.randrange(5 + K)          # 0-4 the registered genome's genes (inert here), 5-16 the bits
            if gene >= 5:
                child ^= 1 << (gene - 5)
        kids.append(child)
    return elites + kids


def bid_share(pop, i):
    return sum(g >> i & 1 for g in pop) / len(pop)


def run(seed, focal, rival_model, rule, mode, c, start, gens=8, n=12):
    trng = random.Random(seed * 7919 + 3); tasks = trng.sample(sorted(DATA[focal]["vote"]), K)
    irng = random.Random(seed * 7919 + 5)
    init = lambda: [(1 << K) - 1 if start == "all" else sum((irng.random() < .5) << i for i in range(K)) for _ in range(n)]  # noqa: E731
    pops = {"selection": init()}; pops["control"] = list(pops["selection"])
    rpop = init() if mode == "coevolve" else [(1 << K) - 1] * n
    frng, rrng = random.Random(seed * 7919 + 17), random.Random(seed * 7919 + 29)
    mem = {a: defaultdict(int) for a in pops}; rmem = defaultdict(int); rec = defaultdict(list)
    for gen in range(gens):
        fs, rs = shared_pools(frng, focal, tasks), shared_pools(rrng, rival_model, tasks)
        rows = {a: outcomes(pops[a], fs, tasks) for a in pops}; rrows = outcomes(rpop, rs, tasks)
        qr, qf = q_right(rrows, tasks), q_right(rows["selection"], tasks)
        pay = {a: payoffs(rows[a], rule, qr, c) for a in pops}; rpay = payoffs(rrows, rule, qf, c)
        sel = rows["selection"]
        rights = [t for row in sel for t, d, r in row if r]
        rec["size"].append(st.mean(bin(g).count("1") for g in pops["selection"]) / K)
        rec["size_control"].append(st.mean(bin(g).count("1") for g in pops["control"]) / K)
        rec["size_rival"].append(st.mean(bin(g).count("1") for g in rpop) / K)
        rec["capability_overlap"].append(st.mean(float(rs[t][0] and rs[t][1] >= 1) for t in rights) if rights else float("nan"))
        rec["delivery_overlap"].append(st.mean(qr[t] for t in rights) if rights else float("nan"))
        bf = [bid_share(pops["selection"], i) for i in range(K)]; br = [bid_share(rpop, i) for i in range(K)]
        rec["portfolio_overlap"].append(sum(x * y for x, y in zip(bf, br)) / sum(bf) if sum(bf) else float("nan"))
        # added after the 100-seed test, descriptive: M3 over the rival's mean bid share (1 = bids unrelated; below 1 = the
        # firms bid on different contracts; above 1 = on the same ones), so a rival that simply bids less does not lower it
        rec["portfolio_alignment"].append(rec["portfolio_overlap"][-1] / st.mean(br) if sum(bf) and sum(br) else float("nan"))
        rec["net"].append(st.mean(x for p in pay["selection"] for x in p))
        rev_f = sum(x for p in pay["selection"] for x in p if x > 0); rev_r = sum(x for p in rpay for x in p if x > 0)
        rec["market_share"].append(rev_f / (rev_f + rev_r) if rev_f + rev_r > 0 else float("nan"))
        if gen + 1 < gens:
            for a in pops:
                r = ranks(pops[a], pay[a], mem[a]) if a == "selection" else None
                pops[a] = breed(pops[a], r, random.Random(seed * 1000003 + gen * 101 + (1 if a == "selection" else 2)), control=(a == "control"))
            if mode == "coevolve":
                rpop = breed(rpop, ranks(rpop, rpay, rmem), random.Random(seed * 1000003 + gen * 101 + 3))
    return rec


KEYS = ("size", "size_control", "size_rival", "capability_overlap", "delivery_overlap", "portfolio_overlap", "portfolio_alignment", "net", "market_share")


def _init(data):
    DATA.update(data)


def _job(job):
    variant, focal, who, mode, rule, n = job
    v = VARIANTS[variant]; rival = focal if who == "same" else OTHER[focal]
    recs = [run(130000 + i, focal, rival, rule, mode, v["c"], v["start"]) for i in range(n)]
    per = {k: [nanmean(r[k][1:8]) for r in recs] for k in KEYS}
    per["sel_minus_control_size"] = [a - b for a, b in zip(per["size"], per["size_control"])]
    return job, per


def ceiling(c=1.0):
    """Payoff-maximizing portfolio over the 158 tasks against the other model's voters bidding on everything: bid on t iff
    its expected payoff is positive. Reports the share bid on and the capability overlap of its right deliveries."""
    out = {}
    for m in DATA:
        V, R = DATA[m]["vote"], DATA[OTHER[m]]["vote"]
        p = {t: sum(r for r, k in V[t] if k >= 1) / TABLE for t in V}; w = {t: sum((not r) for r, k in V[t] if k >= 1) / TABLE for t in V}
        q = {t: sum(r for r, k in R[t] if k >= 1) / TABLE for t in V}
        out[m] = {}
        for rule in ("isolated", "split", "exclusive"):
            val = {t: 1.0 if rule == "isolated" else 1.0 - (q[t] / 2 if rule == "split" else q[t]) for t in V}
            bid = [t for t in V if p[t] * val[t] - c * w[t] > 0]
            out[m][rule] = {"share_bid": round(len(bid) / len(V), 3),
                            "capability_overlap": round(sum(p[t] * q[t] for t in bid) / sum(p[t] for t in bid), 3) if bid else None,
                            "expected_net_per_puzzle": round(sum(p[t] * val[t] - c * w[t] for t in bid) / len(V), 4)}
    return out


def main() -> None:
    import multiprocessing as mp
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--variants", default="primary,all_bid,half_penalty"); ap.add_argument("--out", default="docs/a45_data/contract_replay.json")
    a = ap.parse_args()
    DATA.update(build())
    res = {"note": __doc__.split("\n")[0], "ceiling_c1": ceiling(1.0), "ceiling_c05": ceiling(0.5), "arms": []}
    print(json.dumps(res["ceiling_c1"]), flush=True)
    jobs = [(v, f, who, mode, rule, a.n) for v in a.variants.split(",") for f in ("luna", "haiku")
            for who, mode in (("other", "frozen"), ("other", "coevolve"), ("same", "coevolve"))
            for rule in ("isolated", "split", "exclusive")]
    with mp.Pool(min(len(jobs), max(1, mp.cpu_count() - 2)), initializer=_init, initargs=(DATA,)) as pool:
        done = dict(pool.imap_unordered(_job, jobs))
    for job, per in done.items():
        v, f, who, mode, rule, n = job
        row = {"variant": v, "focal": f, "rival": ("second " + f) if who == "same" else OTHER[f], "rival_mode": mode, "rule": rule,
               "seeds": n, **{k: round(nanmean(x), 4) for k, x in per.items()}}
        if rule != "isolated":
            base = done[(v, f, who, mode, "isolated", n)]
            for k in ("size", "capability_overlap", "portfolio_overlap", "portfolio_alignment", "delivery_overlap", "size_rival"):
                pairs = [(x, y) for x, y in zip(per[k], base[k]) if x == x and y == y]
                d = [x - y for x, y in pairs]
                paired8 = st.stdev(d) / 8 ** .5
                unpaired8 = ((st.pvariance([x for x, _ in pairs]) + st.pvariance([y for _, y in pairs])) / 8) ** .5
                row[f"{k}_change"] = round(st.mean(d), 4)
                row[f"{k}_change_paired_eight_seed_sd"] = round(paired8, 4)
                row[f"{k}_change_unpaired_eight_seed_sd"] = round(unpaired8, 4)
                row[f"{k}_detectable"] = paired8 > 0 and abs(st.mean(d)) >= 2 * paired8
                row[f"{k}_detectable_unpaired"] = unpaired8 > 0 and abs(st.mean(d)) >= 2 * unpaired8
        res["arms"].append(row)
    res["arms"].sort(key=lambda r: (r["variant"], r["focal"], r["rival"], r["rival_mode"], ["isolated", "split", "exclusive"].index(r["rule"])))
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    for r in res["arms"]:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
