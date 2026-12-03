"""A8: separate reward-driven selection from the ranking rule's reward-blind removal of pure voting.
Adds (i) G_delib = selection minus control accuracy among DELIBERATING members only, and (ii) a 'blind'
condition in which the selection arm ranks on outcomes that ignore genotype (same distinct-first rule),
while accuracy is scored on the real DeepSeek landscape."""
import random, statistics as st, sys
from collections import defaultdict
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts/a8')
import sim_a8 as A
from evo_blackboard.experiments.group_structure import ConstructorInput, construct_next_generation, initial_population, genotype_key
from scripts.group_structure_evolution import ranks_from_memory, stable_seed
print('ratios', {k: round(v, 2) for k, v in A.R.items()}, '| DS hill', round(st.mean(A.hillD(t) for t in A.CELL), 3), '| Luna H', round(st.mean(A.luna_H(t)[0] for t in A.CELL), 3))

def run(seed, pfun, rankfun=None, gens=6, pop=12, rho=0.3, fail=0.0):
    rng = random.Random(seed * 104729 + 3)
    pops = {a: initial_population(seed, pop) for a in ('selection', 'random_parents')}
    mem = {a: defaultdict(list) for a in pops}; blindmem = defaultdict(list)
    acc = {a: [] for a in pops}; accd = {a: [] for a in pops}
    for gen in range(gens):
        pools = [(t, rng.random()) for t in A.CELL]
        for a in pops:
            outs, outd = [], []
            for g in pops[a]:
                for t, u in pools:
                    pr = pfun(g, t) * (1 - fail if g['proposers'] != '10' else 1.0)
                    o = (u < pr) if rng.random() < rho else (rng.random() < pr)
                    mem[a][genotype_key(g)].append(o); outs.append(o)
                    if g['proposers'] != '10': outd.append(o)
                    if a == 'selection' and rankfun == 'blind': blindmem[genotype_key(g)].append(rng.random() < 0.5)
            acc[a].append(st.mean(outs)); accd[a].append(st.mean(outd) if outd else None)
        if gen + 1 < gens:
            for a in pops:
                m = blindmem if (a == 'selection' and rankfun == 'blind') else mem[a]
                ranks, _ = ranks_from_memory(pops[a], m)
                pops[a] = construct_next_generation(ConstructorInput(pops[a], ranks), seed=stable_seed('constructor', seed, a, gen),
                                                    control=None if a == 'selection' else 'random_parents')
    G = st.mean(acc['selection'][g] - acc['random_parents'][g] for g in range(1, gens))
    d = [accd['selection'][g] - accd['random_parents'][g] for g in range(1, gens) if accd['selection'][g] is not None and accd['random_parents'][g] is not None]
    return G, (st.mean(d) if d else 0.0)

N = 400
conds = {'null': (A.make_p('ds', flat=True), A.make_p('lu', flat=True), None),
         'blind_selection_on_real_DS': (A.make_p('ds'), A.make_p('lu'), 'blind'),
         'base': (A.make_p('ds'), A.make_p('lu'), None),
         'ds_half': (A.make_p('ds', scale=0.5), A.make_p('lu'), None),
         'base_no_read_verify_pen': (A.make_p('ds', read_penalty=False, verify_penalty=False), A.make_p('lu'), None)}
res = {}
for name, (pd, pl, rk) in conds.items():
    rows = []
    for i in range(N):
        s = 97000 + i
        gd = run(s, pd, rankfun=rk, fail=0.04 if name != 'null' else 0.0)
        gl = run(s, pl, rankfun=rk)
        rows.append((gd[0] - gl[0], gd[1] - gl[1], gd[0], gd[1]))
    res[name] = rows
for idx, label in ((0, 'C_G  (whole-population gap, DS minus Luna)'), (1, 'C_Gd (gap among deliberating members, DS minus Luna)')):
    print('\n' + label)
    for k in (2, 3):
        grp = lambda xs: [xs[i*k:(i+1)*k] for i in range(len(xs)//k)]
        for ref in ('null', 'blind_selection_on_real_DS'):
            nul = sorted(st.mean(g) for g in grp([r[idx] for r in res[ref]])); q = nul[int(.95 * len(nul))]
            line = f"  S={k} vs {ref:28s} q95 {q:+.3f}:"
            for n in ('base', 'ds_half', 'base_no_read_verify_pen', 'blind_selection_on_real_DS'):
                pw = st.mean(1.0 if (st.mean(g) >= q and all(x > 0 for x in g)) else 0.0 for g in grp([r[idx] for r in res[n]]))
                line += f" {n} {pw:.2f} |"
            print(line)
    for n in res: print(f"     mean {n}: {st.mean(r[idx] for r in res[n]):+.3f}")
