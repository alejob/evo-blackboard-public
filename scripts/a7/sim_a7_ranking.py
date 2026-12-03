"""Same surrogate as sim_a7.py, comparing the runner's ranking (distinct genotypes first) with a
fitness-only ranking (all members ranked by their genotype's pooled accuracy, ties by evaluations)."""
import json, random, statistics as st, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts/a7')
import sim_a7 as S
from scripts.group_structure_evolution import ranks_from_memory
from evo_blackboard.experiments.group_structure import genotype_key

def ranks_fitness_only(genomes, memory):
    stats = []
    for i, g in enumerate(genomes):
        m = memory[genotype_key(g)]
        stats.append((-(sum(m) / len(m) if m else 0.0), -len(m), i))
    order = sorted(stats)
    ranks = [0] * len(genomes)
    for pos, (_, _, i) in enumerate(order): ranks[i] = pos
    return ranks, None

def study(rankfn, N=300):
    S.ranks_from_memory = rankfn
    out = {}
    for name, mk in (('flat', lambda: {'hill': S.landscape('hill', 1, True), 'noreward': S.landscape('noreward', 1)}),
                     ('full', lambda: {'hill': S.landscape('hill', 1.0), 'noreward': S.landscape('noreward', 1.0)}),
                     ('half', lambda: {'hill': S.landscape('hill', 0.5), 'noreward': S.landscape('noreward', 1.0)})):
        rows = [S.endpoints(94000 + i, mk()) for i in range(N)]
        # selection-arm share of deliberating groups, gens 1-7, hill minus noreward (paired seeds)
        A = [st.mean(r['hill']['sel_share_traj'][1:]) - st.mean(r['noreward']['sel_share_traj'][1:]) for r in rows]
        out[name] = {'A': A, 'hill_sel': [st.mean(r['hill']['sel_share_traj'][g] for r in rows) for g in range(8)],
                     'nor_sel': [st.mean(r['noreward']['sel_share_traj'][g] for r in rows) for g in range(8)],
                     'ctl': [st.mean(r['noreward']['ctl_share_traj'][g] for r in rows) for g in range(8)],
                     'CG': [r['hill']['G'] - r['noreward']['G'] for r in rows]}
    two = lambda xs: [(xs[2*i] + xs[2*i+1]) / 2 for i in range(len(xs)//2)]
    bp = lambda xs: [xs[2*i] > 0 and xs[2*i+1] > 0 for i in range(len(xs)//2)]
    for stat in ('A', 'CG'):
        null2 = sorted(two(out['flat'][stat])); q = null2[int(.95*len(null2))]
        line = f"  {stat}: null two-seed q95 {q:.3f}"
        for alt in ('full', 'half'):
            pw = st.mean(1.0 if (m >= q and b) else 0.0 for m, b in zip(two(out[alt][stat]), bp(out[alt][stat])))
            line += f" | {alt}: mean {st.mean(out[alt][stat]):.3f} power {pw:.2f}"
        print(line)
    for name in out:
        print(f"  {name}: hill sel {[round(x,2) for x in out[name]['hill_sel']]}\n        nor  sel {[round(x,2) for x in out[name]['nor_sel']]}\n        ctl      {[round(x,2) for x in out[name]['ctl']]}")

print('RUNNER RANKING (distinct genotypes first):'); study(ranks_from_memory)
print('FITNESS-ONLY RANKING:'); study(ranks_fitness_only)
