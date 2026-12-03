"""A9 step 2: choose curve tasks from step 1 and write per-source split files.
Rule (fixed before step 1 results were read): keep every task whose pinned solo rate is strictly between 0 and 1;
add up to 6 'never' and 4 'always' tasks per source as anchors, chosen by seeded sampling;
ARC-AGI-1 and ARC-AGI-2 stay in separate splits.
One change, made after step 1 and stated openly: the solo rate is exact / attempts, so an attempt that exhausts
the 65,536-token cap without answering (after its one retry) counts as a miss. The original rule divided by
answered attempts only, written on the assumption that failures were rare transport errors. In step 1 they were
258 of 474 records, all finish_reason='length', concentrated on hard tasks; dropping them would call a task
'always solved' when DeepSeek answered 2 of 4 and timed out on 2. In the group arms a length-out is an agent
with no answer (it abstains from the vote and shows as unreadable on the board), so the solo rate is defined the same way."""
import json, random, sys, pathlib
root = pathlib.Path(__file__).resolve().parents[2]
per = json.loads((root / 'runs/probes/a9_solo_dsv41_coreweave/per_task.json').read_text())
rng = random.Random(990002)
for src in ('arc1', 'arc2'):
    xs = [x for x in per if x['source'] == src and x['attempts'] > 0]
    mid = [x['problem_id'] for x in xs if 0 < x['exact'] < x['attempts']]
    never = sorted(x['problem_id'] for x in xs if x['exact'] == 0)
    always = sorted(x['problem_id'] for x in xs if x['exact'] == x['attempts'])
    pick = mid + rng.sample(never, min(6, len(never))) + rng.sample(always, min(4, len(always)))
    json.dump({'evolution_pool': sorted(pick), 'note': f'A9 curve tasks, {src}: {len(mid)} in-between + anchors'},
              open(root / f'scripts/a9/curve_{src}.json', 'w'), indent=1)
    print(src, 'in-between', len(mid), 'never', len(never), 'always', len(always), '-> picked', len(pick))
