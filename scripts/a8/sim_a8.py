"""A8 offline surrogate: DeepSeek and Luna on the same DeepSeek-hill tasks, runner unchanged (default start,
distinct-first ranking, repo constructor), paired seeds across models. DeepSeek fitness from the re-aggregated
A5 arms (scripts/a8/reward_map_a8.py); Luna fitness from the A6 atlas (H_comb_eb) or A5 premiums x the Luna gene model."""
import json, random, statistics as st, sys
from collections import defaultdict
sys.path.insert(0, '.')
from evo_blackboard.experiments.group_structure import ConstructorInput, construct_next_generation, initial_population, genotype_key
from scripts.group_structure_evolution import ranks_from_memory, stable_seed

RM = json.load(open('runs/probes/a8_reward_map.json'))
ATLAS = json.load(open('analysis_scratch/a6/e1_hill.json'))['tasks']
LCOEF = json.load(open('analysis_scratch/a6/e1_genes.json'))['B_evolution_fe']['HILL']['coef']
CELL = json.load(open('scripts/a8/split_a8_hill.json'))['evolution_pool']
DS, LU = RM['dsv41']['tasks'], RM['luna']['tasks']
hillD = lambda t: (DS[t]['prem_5+5_grid|D'] + DS[t]['prem_5+5_prc|D']) / 2

def ratio(num, den):
    n = [DS[t][num] for t in CELL if den in DS[t] and num in DS[t]]; d = [DS[t][den] for t in CELL if den in DS[t] and num in DS[t]]
    return sum(n) / sum(d)
R = {'8D': ratio('prem_8+2_prc|D', 'prem_5+5_prc|D'), '8E': ratio('prem_8+2_prc|E', 'prem_5+5_prc|D'), '5E': ratio('prem_5+5_prc|E', 'prem_5+5_prc|D')}

def q_ds(g, read_penalty=True, verify_penalty=True):
    if g['proposers'] == '10': return 0.0
    p = int(g['proposers'])
    if g['final_vote'] == 'deliberators': q = 1.0 if p <= 5 else R['8D'] if p == 8 else (1.0 + R['8D']) / 2
    else: q = {8: R['8E'], 6: (R['8E'] + R['5E']) / 2, 5: R['5E'], 4: (R['5E'] + 1.0) / 2, 2: 1.0}[p]
    if read_penalty: q += {'all': 0.0, 'half': LCOEF['read_half'], 'two': LCOEF['read_two']}[g['read_scope']] / LCOEF['board']
    if verify_penalty and g['adopt_policy'] == 'verify_first': q += LCOEF['adopt_verify'] / LCOEF['board']
    return max(0.0, q)

def f_lu(g):
    if g['proposers'] == '10': return 0.0
    x = LCOEF['board'] + {'8': LCOEF['prop8'], '6': LCOEF['prop6'], '5': 0.0, '4': LCOEF['prop4'], '2': LCOEF['prop2']}[g['proposers']]
    x += {'all': 0.0, 'half': LCOEF['read_half'], 'two': LCOEF['read_two']}[g['read_scope']]
    x += LCOEF['vote_everyone'] if g['final_vote'] == 'everyone' else 0.0
    x += LCOEF['post_prc'] if g['post_content'] == 'proposal_rationale_confidence' else 0.0
    x += LCOEF['adopt_verify'] if g['adopt_policy'] == 'verify_first' else 0.0
    return x / LCOEF['board']

def luna_H(t):
    if t in ATLAS and ATLAS[t].get('H_comb_eb') is not None: return ATLAS[t]['H_comb_eb'], ATLAS[t]['vote10']
    if t in LU: return (LU[t].get('prem_5+5_grid|D', 0) + LU[t].get('prem_5+5_prc|D', 0)) / 2, LU[t]['vote10']
    return 0.0, 0.8

def make_p(model, scale=1.0, flat=False, **kw):
    def p(g, t):
        if model == 'ds': v, h, q = DS[t]['vote10'], hillD(t), q_ds(g, **kw)
        else:
            h, v = luna_H(t); q = f_lu(g)
        return min(0.99, max(0.01, v + (0.0 if flat else scale * h * q)))
    return p

def decisive(g): return g['proposers'] != '10' and (g['final_vote'] == 'deliberators' or int(g['proposers']) <= 4)

def run(seed, pfun, gens=6, pop=12, rho=0.3, fail=0.0):
    rng = random.Random(seed * 104729 + 3)
    pops = {a: initial_population(seed, pop) for a in ('selection', 'random_parents')}
    mem = {a: defaultdict(list) for a in pops}; acc = {a: [] for a in pops}; dec = {a: [] for a in pops}
    for gen in range(gens):
        pools = [(t, rng.random()) for t in CELL]
        for a in pops:
            outs = []
            for g in pops[a]:
                for t, u in pools:
                    pr = pfun(g, t) * (1 - fail if g['proposers'] != '10' else 1.0)
                    o = (u < pr) if rng.random() < rho else (rng.random() < pr)
                    mem[a][genotype_key(g)].append(o); outs.append(o)
            acc[a].append(sum(outs) / len(outs))
            dl = [g for g in pops[a] if g['proposers'] != '10']
            dec[a].append(sum(decisive(g) for g in dl) / len(dl) if dl else 0.0)
        if gen + 1 < gens:
            for a in pops:
                ranks, _ = ranks_from_memory(pops[a], mem[a])
                pops[a] = construct_next_generation(ConstructorInput(pops[a], ranks), seed=stable_seed('constructor', seed, a, gen),
                                                    control=None if a == 'selection' else 'random_parents')
    G = st.mean(acc['selection'][g] - acc['random_parents'][g] for g in range(1, gens))
    S = st.mean(dec['selection'][g] - dec['random_parents'][g] for g in range(max(1, gens - 3), gens))
    return G, S

def study(N=400, **kw):
    out = {}
    for name, pd, pl in (('null', make_p('ds', flat=True), make_p('lu', flat=True)),
                         ('base', make_p('ds', **kw), make_p('lu')),
                         ('ds_half', make_p('ds', scale=0.5, **kw), make_p('lu'))):
        rows = []
        for i in range(N):
            s = 97000 + i
            gd, sd = run(s, pd, fail=0.04 if name != 'null' else 0.0); gl, sl = run(s, pl)
            rows.append((gd, gl, sd, sl))
        out[name] = rows
    return out

if __name__ == '__main__':
    print('DeepSeek structure ratios (relative to 5+5 prc deliberators-decide):', {k: round(v, 2) for k, v in R.items()})
    print('cell mean DeepSeek hill', round(st.mean(hillD(t) for t in CELL), 3), '| Luna H', round(st.mean(luna_H(t)[0] for t in CELL), 3))
    for label, kw in (('base (Luna-proportional read/verify penalties)', {}), ('no read/verify penalties', {'read_penalty': False, 'verify_penalty': False})):
        res = study(**kw)
        print('\n==', label)
        for stat_i, stat in ((0, 'G accuracy gap gens 1-5'), (2, 'S decisive-board share gens 3-5')):
            C = {n: [r[stat_i] - r[stat_i + 1] for r in rows] for n, rows in res.items()}
            for k in (2, 3):
                grp = lambda xs: [xs[i*k:(i+1)*k] for i in range(len(xs)//k)]
                null = sorted(st.mean(g) for g in grp(C['null'])); q = null[int(.95 * len(null))]
                pw = {n: st.mean(1.0 if (st.mean(g) >= q and all(x > 0 for x in g)) else 0.0 for g in grp(C[n])) for n in ('base', 'ds_half')}
                fp = st.mean(1.0 if (st.mean(g) >= q and all(x > 0 for x in g)) else 0.0 for g in grp(C['null']))
                print(f"  {stat}, S={k}: null q95 {q:.3f}  power base {pw['base']:.2f} half {pw['ds_half']:.2f}  false-pos {fp:.2f}")
            for n in res: print(f"     {n}: mean DS {st.mean(r[stat_i] for r in res[n]):+.3f}  Luna {st.mean(r[stat_i+1] for r in res[n]):+.3f}")
