"""Offline surrogate of an A7 run (voters-only start), using the runner's REAL ranking (ranks_from_memory),
constructor (construct_next_generation), initial population (start='voters'), genotype keys and seed
derivation. Fitness surrogate from the A6 evidence atlas: per-task voting accuracy (vote10) and a
per-task hill height (H_eb, shrunk) scaling the additive gene model fitted on HILL evolution data."""
import json, random, statistics as st, sys, pathlib
sys.path.insert(0, '.')
from evo_blackboard.experiments.group_structure import (ConstructorInput, construct_next_generation,
    initial_population, genotype_key, Structure)
from scripts.group_structure_evolution import ranks_from_memory, stable_seed

H = json.load(open('analysis_scratch/a6/e1_hill.json'))['tasks']
COEF = json.load(open('analysis_scratch/a6/e1_genes.json'))['B_evolution_fe']['HILL']['coef']
CELLS = {c: json.load(open(f'scripts/a6/split_{c}12.json'))['evolution_pool'] for c in ('hill', 'noreward')}

def f_board(g):
    if g['proposers'] == '10': return 0.0
    x = COEF['board']
    x += {'8': COEF['prop8'], '6': COEF['prop6'], '5': 0.0, '4': COEF['prop4'], '2': COEF['prop2']}[g['proposers']]
    x += {'all': 0.0, 'half': COEF['read_half'], 'two': COEF['read_two']}[g['read_scope']]
    x += COEF['vote_everyone'] if g['final_vote'] == 'everyone' else 0.0
    x += COEF['post_prc'] if g['post_content'] == 'proposal_rationale_confidence' else 0.0
    x += COEF['adopt_verify'] if g['adopt_policy'] == 'verify_first' else 0.0
    return x

def landscape(cell, scale, flat_override=False, eps_sd=0.03, rng=None):
    tasks = CELLS[cell]; out = {}
    for t in tasks:
        v = H[t]['vote10']; h = 0.0 if flat_override else H[t]['H_comb_eb'] * scale
        out[t] = (v, h)
    return out

def p_of(g, t, land, eps):
    v, h = land[t]
    prem = h / COEF['board'] * f_board(g) if g['proposers'] != '10' else 0.0
    prem += eps.get((genotype_key(g), t), 0.0) if g['proposers'] != '10' else 0.0
    return min(0.99, max(0.01, v + prem))

def run(seed, land, gens=8, pop=12, rho=0.3, eps_sd=0.03):
    rng = random.Random(seed * 7919 + 17)
    eps = {}
    def ep(key, t):
        if (key, t) not in eps: eps[(key, t)] = rng.gauss(0, eps_sd)
        return eps[(key, t)]
    pops = {a: initial_population(seed, pop, start='voters') for a in ('selection', 'random_parents')}
    mem = {a: {} for a in pops}
    share = {a: [] for a in pops}; acc = {a: [] for a in pops}
    for gen in range(gens):
        pools = [(t, rng.random()) for t in land]
        for a in pops:
            outs = []
            for g in pops[a]:
                k = genotype_key(g)
                for t, u in pools:
                    if g['proposers'] != '10': ep(k, t)
                    p = p_of(g, t, land, eps)
                    o = (u < p) if rng.random() < rho else (rng.random() < p)
                    mem[a].setdefault(k, []).append(o); outs.append(o)
            acc[a].append(sum(outs) / len(outs))
            share[a].append(sum(g['proposers'] != '10' for g in pops[a]) / pop)
        for a in pops:
            from collections import defaultdict
            m = defaultdict(list, mem[a])
            ranks, _ = ranks_from_memory(pops[a], m)
            if gen + 1 < gens:
                pops[a] = construct_next_generation(ConstructorInput(pops[a], ranks), seed=stable_seed('constructor', seed, a, gen),
                                                    control=None if a == 'selection' else 'random_parents')
    return share, acc

def endpoints(seed, lands):
    out = {}
    for cell, land in lands.items():
        sh, ac = run(seed, land)
        D = st.mean(sh['selection'][g] - sh['random_parents'][g] for g in range(1, 8))
        G = st.mean(ac['selection'][g] - ac['random_parents'][g] for g in range(1, 8))
        out[cell] = {'D': D, 'G': G, 'final_sel_share': sh['selection'][-1], 'final_ctl_share': sh['random_parents'][-1],
                     'sel_share_traj': sh['selection'], 'ctl_share_traj': sh['random_parents']}
    return out

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    res = {}
    for name, lands in (('null_both_flat', lambda: {'hill': landscape('hill', 1, True), 'noreward': landscape('noreward', 1)}),
                        ('alt_full', lambda: {'hill': landscape('hill', 1.0), 'noreward': landscape('noreward', 1.0)}),
                        ('alt_half', lambda: {'hill': landscape('hill', 0.5), 'noreward': landscape('noreward', 1.0)})):
        rows = [endpoints(94000 + i, lands()) for i in range(N)]
        CD = [r['hill']['D'] - r['noreward']['D'] for r in rows]; CG = [r['hill']['G'] - r['noreward']['G'] for r in rows]
        res[name] = {'CD': CD, 'CG': CG, 'D_hill': [r['hill']['D'] for r in rows], 'D_noreward': [r['noreward']['D'] for r in rows],
                     'G_hill': [r['hill']['G'] for r in rows], 'G_noreward': [r['noreward']['G'] for r in rows],
                     'traj_hill_sel': [st.mean(r['hill']['sel_share_traj'][g] for r in rows) for g in range(8)],
                     'traj_hill_ctl': [st.mean(r['hill']['ctl_share_traj'][g] for r in rows) for g in range(8)],
                     'traj_nor_sel': [st.mean(r['noreward']['sel_share_traj'][g] for r in rows) for g in range(8)],
                     'traj_nor_ctl': [st.mean(r['noreward']['ctl_share_traj'][g] for r in rows) for g in range(8)]}
        print(name, 'done', flush=True)
    json.dump(res, open('scripts/a7/sim_a7_results.json', 'w'))
    # two-seed mean statistics, pairing seeds 2k, 2k+1
    def two(xs): return [(xs[2*i] + xs[2*i+1]) / 2 for i in range(len(xs) // 2)]
    def both_pos(xs): return [xs[2*i] > 0 and xs[2*i+1] > 0 for i in range(len(xs) // 2)]
    for stat in ('CD', 'CG'):
        null2 = sorted(two(res['null_both_flat'][stat])); q95 = null2[int(.95 * len(null2))]; q99 = null2[int(.99 * len(null2))]
        print(f"\n{stat}: two-seed mean null q95 {q95:.3f} q99 {q99:.3f}; single-seed null mean {st.mean(res['null_both_flat'][stat]):.3f} sd {st.pstdev(res['null_both_flat'][stat]):.3f}")
        for alt in ('alt_full', 'alt_half'):
            a2 = two(res[alt][stat]); bp = both_pos(res[alt][stat])
            thr = q95
            pw = st.mean(1.0 if (m >= thr and b) else 0.0 for m, b in zip(a2, bp))
            fp = st.mean(1.0 if (m >= thr and b) else 0.0 for m, b in zip(two(res['null_both_flat'][stat]), both_pos(res['null_both_flat'][stat])))
            print(f"  {alt}: single-seed mean {st.mean(res[alt][stat]):.3f} sd {st.pstdev(res[alt][stat]):.3f}; power(mean>=null q95 & both>0) {pw:.3f}; false-positive {fp:.3f}")
    for name in res:
        r = res[name]
        print(f"\n{name}: D_hill {st.mean(r['D_hill']):.3f}  D_noreward {st.mean(r['D_noreward']):.3f}  G_hill {st.mean(r['G_hill']):.3f}  G_noreward {st.mean(r['G_noreward']):.3f}")
        print('  hill sel share', [round(x, 2) for x in r['traj_hill_sel']]); print('  hill ctl share', [round(x, 2) for x in r['traj_hill_ctl']])
        print('  nor  sel share', [round(x, 2) for x in r['traj_nor_sel']]); print('  nor  ctl share', [round(x, 2) for x in r['traj_nor_ctl']])
