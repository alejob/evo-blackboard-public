"""A45 step 3 (offline replay, no calls; 27 October 2026): a bid-threshold gene under the market. The plan, measures and
stop rule were fixed before any result: docs/a45_bid_replay_plan_2026-10-27.md.

The gene: theta in {0, .1, ..., 1}; a group delivers only if the share of its deciding agents backing its answer is at
least theta (voting: winner's votes / 10; board: winner's votes among its 5 deliberators / 5); no readable answer, no
delivery. Payoff per puzzle: none 0; wrong -c; right 1 (isolated), 1 - q/2 (split), 1 - q (exclusive), q = share of the
rival's groups delivering right on that puzzle that generation.
Evolution: the registered algorithm (best 4 kept, 8 uniform crossovers of two survivors, mutation with probability 0.6
on one of six genes, so 0.1 per gene; control draws parents and elites at random; ranking on the current generation's
mean payoff per genotype, ties to more history then index). Answers: per firm, puzzle and generation the voting groups
share one pool of ten proposals bootstrapped from the task's logged proposals; each board group draws one logged board.
Each simulated seed draws 12 of the 158 tasks, the same for both firms, kept for its 8 generations.

    python scripts/a45/bid_replay.py [--n 4000] [--variants primary,zero_start,half_penalty,two_gene]"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics as st
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[2]
OTHER = {"luna": "haiku", "haiku": "luna"}
LEVELS = list(range(11))                  # theta = level / 10
TABLE = 2048                              # bootstrapped voting pools per task
VARIANTS = {"primary": dict(two_gene=False, c=1.0, start="uniform"),
            "zero_start": dict(two_gene=False, c=1.0, start="zero"),
            "half_penalty": dict(two_gene=False, c=0.5, start="uniform"),
            "two_gene": dict(two_gene=True, c=1.0, start="uniform")}

DATA: dict = {}


def plurality(ids):
    """plurality_vote on answer ids (None abstains), ties to the earliest: (winner id or None, winner's votes)."""
    tally, first = {}, {}
    for i, a in enumerate(ids):
        if a is not None:
            tally[a] = tally.get(a, 0) + 1; first.setdefault(a, i)
    if not tally:
        return None, 0
    best = max(tally.values())
    return min((a for a in tally if tally[a] == best), key=first.get), best


def decide(pairs):
    """A group's decision from its deciding agents' (answer id, exact) pairs: (right, winner's votes)."""
    w, k = plurality([a for a, _ in pairs])
    return bool(w is not None and dict((a, e) for a, e in pairs if a is not None)[w]), k


def build(pools_path=ROOT / "docs/a45_data/bid_pools.json"):
    """Per model and task: TABLE bootstrapped voting pools and the logged boards, each as (right, votes)."""
    raw = json.loads(pathlib.Path(pools_path).read_text()); rng = random.Random(20261027); out = {}
    for m, tasks in raw.items():
        vote, board, logged = {}, {}, {}
        for t, reps in tasks.items():
            props = [tuple(x) for r in reps for x in r["propose"]]
            vote[t] = [decide([rng.choice(props) for _ in range(10)]) for _ in range(TABLE)]
            board[t] = [decide([tuple(x) for x in r["board"]]) for r in reps]
            logged[t] = st.mean(float(decide([tuple(x) for x in r["propose"]])[0]) for r in reps)
        out[m] = {"vote": vote, "board": board, "logged_voting": logged}
    return out


def delivers(inst, k, level):
    """Agreement share >= theta, and something readable to deliver."""
    return k >= 1 and (k >= level if inst == "vote" else k * 2 >= level)


def shared_pools(rng, model, tasks):
    """One generation's voting pool per task for one firm, shared by all its voting groups (both arms)."""
    return {t: DATA[model]["vote"][t][rng.randrange(TABLE)] for t in tasks}


def draw(rng, model, tasks, pop, shared):
    """One generation's answers for one population: per group [(task, delivered, right)]. Each board draws a logged board."""
    B = DATA[model]["board"]; out = []
    for inst, level in pop:
        row = []
        for t in tasks:
            right, k = shared[t] if inst == "vote" else rng.choice(B[t])
            d = delivers(inst, k, level)
            row.append((t, d, d and right))
        out.append(row)
    return out


def q_right(rows, tasks):
    n = len(rows)
    return {t: sum(r[i][2] for r in rows) / n for i, t in enumerate(tasks)}


def payoffs(rows, rule, q, c):
    pay = []
    for row in rows:
        p = []
        for t, d, right in row:
            if not d:
                p.append(0.0)
            elif not right:
                p.append(-c)
            else:
                p.append(1.0 if rule == "isolated" else 1.0 - (q[t] / 2 if rule == "split" else q[t]))
        pay.append(p)
    return pay


def ranks(pop, pay, memory):
    by = defaultdict(list)
    for g, p in zip(pop, pay):
        by[g].extend(p)
    for g, xs in by.items():
        memory[g] += len(xs)
    stats = sorted((-st.mean(by[g]), -memory[g], i) for i, g in enumerate(pop))
    r = [0] * len(pop)
    for pos, (_, _, i) in enumerate(stats):
        r[i] = pos
    return r


def breed(pop, r, rng, two_gene, control=False, survivors=4, mutation_prob=0.6):
    n = len(pop)
    if control:
        parents = [rng.choice(pop) for _ in range(survivors)]; elites = [rng.choice(pop) for _ in range(survivors)]
    else:
        parents = [pop[i] for i in sorted(range(n), key=lambda i: r[i])[:survivors]]; elites = list(parents)
    kids = []
    while len(kids) < n - survivors:
        a, b = rng.choice(parents), rng.choice(parents)
        inst, level = rng.choice((a, b))[0], rng.choice((a, b))[1]
        if rng.random() < mutation_prob:
            gene = rng.randrange(6)        # 0 institution, 5 bid, 1-4 the registered genome's other genes (inert here)
            if gene == 0 and two_gene:
                inst = "board" if inst == "vote" else "vote"
            elif gene == 5:
                level = rng.choice([x for x in LEVELS if x != level])
        kids.append((inst, level))
    return elites + kids


def run(seed, focal, rival_model, rule, mode, two_gene, c, start, gens=8, n=12):
    """One seed. mode: frozen (rival voters at theta 0) or coevolve. Returns per-generation focal measures."""
    trng = random.Random(seed * 7919 + 3); tasks = trng.sample(sorted(DATA[focal]["vote"]), 12)
    irng = random.Random(seed * 7919 + 5)
    init = lambda: [("vote", irng.choice(LEVELS) if start == "uniform" else 0) for _ in range(n)]  # noqa: E731
    pops = {"selection": init(), "control": None}; pops["control"] = list(pops["selection"])
    rpop = init() if mode == "coevolve" else [("vote", 0)] * n
    frng, rrng = random.Random(seed * 7919 + 17), random.Random(seed * 7919 + 29)
    mem = {a: defaultdict(int) for a in pops}; rmem = defaultdict(int)
    rec = defaultdict(list)
    for gen in range(gens):
        fs = shared_pools(frng, focal, tasks)
        rows = {a: draw(frng, focal, tasks, pops[a], fs) for a in pops}
        rs = shared_pools(rrng, rival_model, tasks)
        rrows = draw(rrng, rival_model, tasks, rpop, rs)
        qr, qf = q_right(rrows, tasks), q_right(rows["selection"], tasks)
        pay = {a: payoffs(rows[a], rule, qr, c) for a in pops}
        rpay = payoffs(rrows, rule, qf, c)
        sel = rows["selection"]
        rights = [qr[t] for row in sel for t, d, right in row if right]
        rec["theta"].append(st.mean(l for _, l in pops["selection"]) / 10)
        rec["theta_control"].append(st.mean(l for _, l in pops["control"]) / 10)
        rec["theta_rival"].append(st.mean(l for _, l in rpop) / 10)
        rec["overlap"].append(st.mean(rights) if rights else float("nan"))
        # added after the 100-seed test, descriptive: was the rival's voting pool right where the focal firm delivered right
        caps = [float(rs[t][0]) for row in sel for t, d, right in row if right]
        rec["overlap_rival_capable"].append(st.mean(caps) if caps else float("nan"))
        rec["board"].append(sum(i == "board" for i, _ in pops["selection"]) / n)
        rec["net"].append(st.mean(x for p in pay["selection"] for x in p))
        rec["delivered"].append(st.mean(d for row in sel for _, d, _ in row))
        rev_f = sum(x for p in pay["selection"] for x in p if x > 0); rev_r = sum(x for p in rpay for x in p if x > 0)
        rec["market_share"].append(rev_f / (rev_f + rev_r) if rev_f + rev_r > 0 else float("nan"))
        if gen + 1 < gens:
            for a in pops:
                r = ranks(pops[a], pay[a], mem[a]) if a == "selection" else None
                pops[a] = breed(pops[a], r, random.Random(seed * 1000003 + gen * 101 + (1 if a == "selection" else 2)), two_gene, control=(a == "control"))
            if mode == "coevolve":
                rpop = breed(rpop, ranks(rpop, rpay, rmem), random.Random(seed * 1000003 + gen * 101 + 3), two_gene)
    return rec


def nanmean(xs):
    xs = [x for x in xs if x == x]
    return st.mean(xs) if xs else float("nan")


def summarize(recs):
    """Per seed: generations 1 to 7 averaged; then across seeds."""
    keys = ("theta", "theta_control", "theta_rival", "overlap", "overlap_rival_capable", "board", "net", "delivered", "market_share")
    per = {k: [nanmean(r[k][1:8]) for r in recs] for k in keys}
    per["theta_final"] = [r["theta"][-1] for r in recs]
    per["sel_minus_control"] = [a - b for a, b in zip(per["theta"], per["theta_control"])]
    return per


def _init(data):
    DATA.update(data)


def _job(job):
    variant, focal, who, mode, rule, n = job
    v = VARIANTS[variant]; rival = focal if who == "same" else OTHER[focal]
    recs = [run(130000 + i, focal, rival, rule, mode, v["two_gene"], v["c"], v["start"]) for i in range(n)]
    return job, summarize(recs)


def static_curves(c=1.0):
    """Expected payoff per puzzle by theta for a voting firm over the 158 tasks, against the other model's voters at theta 0."""
    out = {}
    for m in DATA:
        V = DATA[m]["vote"]; R = DATA[OTHER[m]]["vote"]
        qr = {t: sum(r for r, k in R[t] if k >= 1) / TABLE for t in V}
        out[m] = {}
        for rule in ("isolated", "split", "exclusive"):
            curve = []
            for lv in LEVELS:
                e = 0.0
                for t, tab in V.items():
                    val = 1.0 if rule == "isolated" else 1.0 - (qr[t] / 2 if rule == "split" else qr[t])
                    e += sum((val if r else -c) for r, k in tab if delivers("vote", k, lv)) / TABLE
                curve.append(round(e / len(V), 4))
            out[m][rule] = {"payoff_by_theta": curve, "best_theta": LEVELS[max(LEVELS, key=lambda i: curve[i])] / 10}
    return out


def main() -> None:
    import multiprocessing as mp
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--variants", default="primary,zero_start,half_penalty,two_gene"); ap.add_argument("--out", default="docs/a45_data/bid_replay.json")
    a = ap.parse_args()
    DATA.update(build())
    check = {m: round(st.mean(abs(sum(r for r, _ in DATA[m]["vote"][t]) / TABLE - DATA[m]["logged_voting"][t]) for t in DATA[m]["vote"]), 4) for m in DATA}
    print("bootstrap voting accuracy vs logged pools, mean |difference| per task:", check, flush=True)
    res = {"note": __doc__.split("\n")[0], "bootstrap_check_mean_abs_diff": check, "static_curves_c1": static_curves(1.0),
           "static_curves_c05": static_curves(0.5), "arms": []}
    print(json.dumps(res["static_curves_c1"]), flush=True)
    jobs = [(v, f, who, mode, rule, a.n) for v in a.variants.split(",") for f in ("luna", "haiku")
            for who, mode in (("other", "frozen"), ("other", "coevolve"), ("same", "coevolve"))
            for rule in ("isolated", "split", "exclusive")]
    with mp.Pool(min(len(jobs), max(1, mp.cpu_count() - 2)), initializer=_init, initargs=(DATA,)) as pool:
        done = dict(pool.imap_unordered(_job, jobs))
    for job, per in done.items():
        v, f, who, mode, rule, n = job
        row = {"variant": v, "focal": f, "rival": ("second " + f) if who == "same" else OTHER[f], "rival_mode": mode, "rule": rule,
               "seeds": n, **{k: round(nanmean(x), 4) for k, x in per.items()}, "theta_seed_sd": round(st.stdev(per["theta"]), 4)}
        if rule != "isolated":
            base = done[(v, f, who, mode, "isolated", n)]
            for k in ("theta", "overlap", "board", "theta_rival", "overlap_rival_capable"):
                d = [x - y for x, y in zip(per[k], base[k]) if x == x and y == y]
                xs = [x for x in per[k] if x == x]; ys = [y for y in base[k] if y == y]
                unpaired8 = ((st.pvariance(xs) + st.pvariance(ys)) / 8) ** .5
                row[f"{k}_change"] = round(st.mean(d), 4)
                row[f"{k}_change_unpaired_eight_seed_sd"] = round(unpaired8, 4)
                row[f"{k}_change_paired_eight_seed_sd"] = round(st.stdev(d) / 8 ** .5, 4)
                row[f"{k}_detectable"] = unpaired8 > 0 and abs(st.mean(d)) >= 2 * unpaired8
        res["arms"].append(row)
    res["arms"].sort(key=lambda r: (r["variant"], r["focal"], r["rival"], r["rival_mode"], ["isolated", "split", "exclusive"].index(r["rule"])))
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1))
    for r in res["arms"]:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
