"""A46 motivation (post hoc, not registered; run on 2026-10-29 before A46 was registered): where does A43's deep board
beat A41's long judge? By trap tasks (A25's list for Luna, A32's for Haiku) against the rest, and by how "stuck" the long
judge is on a task: the share of the task's boards on which it gave its most common answer, and whether that answer is
right. Task-clustered bootstrap (4,000 draws) and a permutation test of a Spearman correlation (4,000 permutations).

    python scripts/a46/a43_posthoc_look.py   ->  docs/a46_data/a43_posthoc_look.txt and .json"""
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
import json, random, collections, statistics as st
A43=str(ROOT/'docs/a43_data')+'/'
A41=str(ROOT/'runs/a41')+'/'
A45=str(ROOT/'docs')+'/'
def rows(p): return [json.loads(l) for l in open(p) if l.strip()]
luna_trap=set(json.load(open(A45+'a25_data/tasks.json'))['trap'])
hk=json.load(open(A45+'a32_data/haiku_task_classes.json')); haiku_trap=set(hk['trap'])
def longgrids(run):
    g=collections.defaultdict(list)
    for c in rows(A41+run+'/calls.jsonl'):
        if c.get('role')!='long_judge' or c.get('call_failed') or c.get('grid') is None: continue
        g[(c['part'],c['problem_id'],c['board'])]=json.dumps(c['grid'])  # last attempt wins
    return g
def boot(tasks, f, n=4000, seed=1):
    r=random.Random(seed); ks=list(tasks); out=[]
    for _ in range(n):
        s=[tasks[r.choice(ks)] for _ in ks]; out.append(f(s))
    out.sort(); return out[int(.025*n)], out[int(.975*n)]
OUT={}; LINES=[]
_print=print
def print(*a):
    s=' '.join(str(x) for x in a); LINES.append(s); _print(s)
for model,run,trap in [('luna','luna_xhigh',luna_trap),('haiku','haiku_high',haiku_trap)]:
    R=[x for x in rows(A43+model+'_rows.jsonl') if x['part']=='natural']
    G=longgrids(run)
    by=collections.defaultdict(list)
    for x in R: by[x['problem_id']].append(x)
    print(f'== {model}: {len(R)} boards, {len(by)} tasks, trap tasks among them: {sum(t in trap for t in by)}')
    def edge(rs): return 100*st.mean(int(r['deep_board_correct'])-int(r['long_correct']) for r in rs)
    def acc(rs,k): return 100*st.mean(int(r[k]) for r in rs)
    for name,sel in [('trap',lambda t:t in trap),('not trap',lambda t:t not in trap)]:
        T={t:v for t,v in by.items() if sel(t)}
        allr=[r for v in T.values() for r in v]
        if not allr: continue
        lo,hi=boot(T,lambda s:edge([r for v in s for r in v]))
        print(f'  {name:9s} tasks {len(T):3d} boards {len(allr):4d}  deep {acc(allr,"deep_board_correct"):.1f}  long {acc(allr,"long_correct"):.1f}  edge {edge(allr):+.1f} [{lo:+.1f},{hi:+.1f}]')
    # long-judge stuckness per task
    stats=[]
    for t,v in by.items():
        gs=[G.get(('natural',t,r['board'])) for r in v]; gs=[g for g in gs if g]
        if len(gs)<3: continue
        top,cnt=collections.Counter(gs).most_common(1)[0]
        share=cnt/len(gs)
        topright=any(r['long_correct'] and G.get(('natural',t,r['board']))==top for r in v)
        stats.append((t,share,topright,acc(v,'long_correct'),acc(v,'deep_board_correct'),edge(v),v))
    def grp(name,S):
        T={s[0]:s[6] for s in S}; allr=[r for v in T.values() for r in v]
        if not allr: print(f'  {name}: none'); return
        lo,hi=boot(T,lambda s:edge([r for v in s for r in v]))
        print(f'  {name:38s} tasks {len(T):3d}  long {acc(allr,"long_correct"):5.1f}  deep {acc(allr,"deep_board_correct"):5.1f}  edge {edge(allr):+5.1f} [{lo:+.1f},{hi:+.1f}]')
    grp('long judge stuck on a WRONG answer',[s for s in stats if s[1]>=.6 and not s[2]])
    grp('long judge stuck on the RIGHT answer',[s for s in stats if s[1]>=.6 and s[2]])
    grp('long judge varies (modal share < .6)',[s for s in stats if s[1]<.6])
    # rank correlation: modal share of a wrong answer vs edge
    xs=[(s[1] if not s[2] else 0.0) for s in stats]; ys=[s[5] for s in stats]
    def rank(a):
        o=sorted(range(len(a)),key=lambda i:a[i]); r=[0]*len(a); i=0
        while i<len(a):
            j=i
            while j+1<len(a) and a[o[j+1]]==a[o[i]]: j+=1
            for k in range(i,j+1): r[o[k]]=(i+j)/2
            i=j+1
        return r
    rx,ry=rank(xs),rank(ys); mx,my=st.mean(rx),st.mean(ry)
    rho=sum((a-mx)*(b-my) for a,b in zip(rx,ry))/((sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))**.5)
    rr=random.Random(7); perm=[]
    for _ in range(4000):
        p=ry[:]; rr.shuffle(p); perm.append(sum((a-mx)*(b-my) for a,b in zip(rx,p))/((sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in p))**.5))
    pv=sum(abs(q)>=abs(rho) for q in perm)/len(perm)
    print(f'  Spearman(stuck-on-wrong share, edge) = {rho:+.2f}, permutation p = {pv:.3f}, tasks {len(stats)}')

(ROOT/'docs/a46_data').mkdir(parents=True, exist_ok=True)
(ROOT/'docs/a46_data/a43_posthoc_look.txt').write_text("\n".join(LINES)+"\n")
(ROOT/'docs/a46_data/a43_posthoc_look.json').write_text(json.dumps({"lines": LINES, "note": "post hoc, not registered; see the docstring of scripts/a46/a43_posthoc_look.py"}, indent=1))
