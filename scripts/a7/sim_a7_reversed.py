"""Does a REVERSED cell (tasks where boards hurt, shrunk H about -.08) make adoption diagnostic?
Selection-arm share of deliberating groups, HILL vs REVERSED, under both rankings."""
import json, statistics as st, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts/a7')
import sim_a7 as S
from sim_a7_ranking import ranks_fitness_only
from scripts.group_structure_evolution import ranks_from_memory
rev = [t['problem_id'] if isinstance(t, dict) else t for t in json.load(open('analysis_scratch/a6/e1_cells.json'))['REVERSED_optional']['tasks']]
S.CELLS['reversed'] = rev
print('reversed tasks', len(rev), [round(S.H[t]['H_comb_eb'], 3) for t in rev], 'vote10', [S.H[t]['vote10'] for t in rev])
two = lambda xs: [(xs[2*i] + xs[2*i+1]) / 2 for i in range(len(xs)//2)]
bp = lambda xs: [xs[2*i] > 0 and xs[2*i+1] > 0 for i in range(len(xs)//2)]
for label, rk in (('runner ranking', ranks_from_memory), ('fitness-only ranking', ranks_fitness_only)):
    S.ranks_from_memory = rk
    res = {}
    for name, mk in (('flat', lambda: {'hill': S.landscape('hill', 1, True), 'reversed': S.landscape('reversed', 1, True)}),
                     ('real', lambda: {'hill': S.landscape('hill', 1.0), 'reversed': S.landscape('reversed', 1.0)}),
                     ('half', lambda: {'hill': S.landscape('hill', 0.5), 'reversed': S.landscape('reversed', 0.5)})):
        rows = [S.endpoints(95000 + i, mk()) for i in range(300)]
        A = [st.mean(r['hill']['sel_share_traj'][1:]) - st.mean(r['reversed']['sel_share_traj'][1:]) for r in rows]
        res[name] = (A, [st.mean(r['hill']['sel_share_traj'][g] for r in rows) for g in range(8)], [st.mean(r['reversed']['sel_share_traj'][g] for r in rows) for g in range(8)])
    null2 = sorted(two(res['flat'][0])); q = null2[int(.95*len(null2))]
    print(f"{label}: null two-seed q95 {q:.3f}", end='')
    for alt in ('real', 'half'):
        pw = st.mean(1.0 if (m >= q and b) else 0.0 for m, b in zip(two(res[alt][0]), bp(res[alt][0])))
        print(f" | {alt}: mean A {st.mean(res[alt][0]):.3f} power {pw:.2f}", end='')
    print()
    for n in res: print(f"   {n}: hill sel {[round(x,2) for x in res[n][1]]}  reversed sel {[round(x,2) for x in res[n][2]]}")
