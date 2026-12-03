"""Power of the adoption contrast (selection-arm share of deliberating groups, gens 1-7, HILL minus
comparison cell, paired seeds) for 2, 4, 6 seeds; runner vs fitness-only ranking; comparison cell =
NO-REWARD or REVERSED. Success = mean over seeds >= null q95 and all seeds positive."""
import json, statistics as st, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts/a7')
import sim_a7 as S
from sim_a7_ranking import ranks_fitness_only
from scripts.group_structure_evolution import ranks_from_memory
S.CELLS['reversed'] = [t['problem_id'] if isinstance(t, dict) else t for t in json.load(open('analysis_scratch/a6/e1_cells.json'))['REVERSED_optional']['tasks']]
N = 480
def grp(xs, k): return [xs[i*k:(i+1)*k] for i in range(len(xs)//k)]
out = {}
for rlabel, rk in (('runner', ranks_from_memory), ('fitness_only', ranks_fitness_only)):
    S.ranks_from_memory = rk
    for comp in ('noreward', 'reversed'):
        A = {}
        for name, scale, flat in (('null', 1, True), ('real', 1.0, False), ('half', 0.5, False)):
            rows = [S.endpoints(96000 + i, {'hill': S.landscape('hill', scale, flat), comp: S.landscape(comp, scale if comp == 'reversed' else 1.0, flat)}) for i in range(N)]
            A[name] = [st.mean(r['hill']['sel_share_traj'][1:]) - st.mean(r[comp]['sel_share_traj'][1:]) for r in rows]
        line = f"{rlabel:13s} vs {comp:9s}:"
        for k in (2, 4, 6):
            nullm = sorted(st.mean(g) for g in grp(A['null'], k)); q = nullm[int(.95*len(nullm))]
            pw = {a: st.mean(1.0 if (st.mean(g) >= q and all(x > 0 for x in g)) else 0.0 for g in grp(A[a], k)) for a in ('real', 'half')}
            line += f"  S={k}: q95 {q:.2f} power real {pw['real']:.2f} half {pw['half']:.2f} |"
        print(line, flush=True)
