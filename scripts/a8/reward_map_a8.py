"""A8 offline reward map: DeepSeek V4.1 Flash and Luna on the same tasks (A5 recognition-sweep pools, 20 per task).
Measured arms are re-aggregated exactly from the saved deliberator and proposer grids (final_vote never
reaches a prompt), giving 5+5 and 8+2 under both vote rules. Writes runs/probes/a8_reward_map.json."""
import json, glob, statistics as st, sys
from collections import defaultdict
sys.path.insert(0, '.')
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks, plurality_vote
TRUTH = {t.problem_id: t.test_output for t in load_arc_tasks('evaluation')}
PRICES = {'dsv41_mix': (None, None), 'dsv41_deepinfra': (0.14, 0.42), 'luna': (0.20, 1.20)}

def load(model):
    P = defaultdict(dict); D = defaultdict(lambda: defaultdict(dict)); tok = []
    for f in glob.glob(f'runs/probes/a5/{model}_chunk_*/calls.jsonl'):
        if not glob.glob(f.replace('calls.jsonl', 'summary.json')): continue
        for l in open(f):
            c = json.loads(l)
            if c.get('is_retry_source'): continue
            tok.append((c.get('prompt_tokens') or 0, c.get('completion_tokens') or 0, c.get('call_failed')))
            key = (c['problem_id'], c['rep'])
            if c['phase'] == 'propose': P[key][c['slot']] = c['grid']
            else: D[key][c['arm']][c['slot']] = c['grid']
    return P, D, tok

def arms(P, D):
    out = defaultdict(lambda: defaultdict(list))
    for key, props in P.items():
        pid, rep = key; t = TRUTH[pid]
        if len(props) < 10: continue
        pr = [props[s] for s in range(10)]
        out[pid]['vote10'].append(plurality_vote(pr)[0] == t)
        for arm, n_d, n_p in (('5+5_grid', 5, 5), ('5+5_prc', 5, 5), ('8+2_everyone_prc', 2, 8)):
            d = D[key].get(arm, {})
            if len(d) < n_d: continue
            dl = [d[s] for s in range(n_d)]
            base = arm.replace('_everyone', '')
            out[pid][base + '|D'].append(plurality_vote(dl)[0] == t)
            out[pid][base + '|E'].append(plurality_vote(dl + pr[:n_p])[0] == t)
        out[pid]['_k5'].append(sum(g == t for g in pr[:5]))
        out[pid]['_blind'].append(sum(g == t for g in pr) / 10)
    return out

res = {}
for model in ('dsv41', 'luna'):
    P, D, tok = load(model)
    A = arms(P, D)
    rows = {}
    for pid, a in A.items():
        v = st.mean(a['vote10'])
        r = {'p_blind': round(st.mean(a['_blind']), 3), 'vote10': round(v, 3), 'pools': len(a['vote10'])}
        for k in ('5+5_grid|D', '5+5_grid|E', '5+5_prc|D', '5+5_prc|E', '8+2_prc|D', '8+2_prc|E'):
            if a.get(k): r['prem_' + k] = round(st.mean(a[k]) - v, 3)
        rows[pid] = r
    ok = [t for t in tok if not t[2]]
    res[model] = {'tasks': rows, 'calls': len(tok), 'failed_rate': round(sum(1 for t in tok if t[2]) / max(1, len(tok)), 4),
                  'mean_prompt_tokens': round(st.mean(t[0] for t in ok)), 'mean_completion_tokens': round(st.mean(t[1] for t in ok))}
json.dump(res, open('runs/probes/a8_reward_map.json', 'w'), indent=1)
for m in res:
    print(m, {k: v for k, v in res[m].items() if k != 'tasks'})
ds = res['dsv41']['tasks']; lu = res['luna']['tasks']
print(f"{'task':12} {'DS blind':>8} {'vote':>5} {'5+5gD':>6} {'5+5pD':>6} {'5+5pE':>6} {'8+2pD':>6} {'8+2pE':>6} | {'Lu blind':>8} {'vote':>5} {'5+5gD':>6} {'5+5pD':>6} {'8+2pE':>6}")
for pid in sorted(ds, key=lambda p: -max(ds[p].get('prem_5+5_grid|D', 0), ds[p].get('prem_5+5_prc|D', 0))):
    d = ds[pid]; l = lu.get(pid, {})
    g = lambda r, k: f"{r[k]:+.2f}" if k in r else '   -'
    print(f"{pid:12} {d['p_blind']:8.2f} {d['vote10']:5.2f} {g(d,'prem_5+5_grid|D'):>6} {g(d,'prem_5+5_prc|D'):>6} {g(d,'prem_5+5_prc|E'):>6} {g(d,'prem_8+2_prc|D'):>6} {g(d,'prem_8+2_prc|E'):>6} | "
          + (f"{l['p_blind']:8.2f} {l['vote10']:5.2f} {g(l,'prem_5+5_grid|D'):>6} {g(l,'prem_5+5_prc|D'):>6} {g(l,'prem_8+2_prc|E'):>6}" if l else '   (no Luna A5 data)'))
