"""A10 step 2: choose Luna 6 reward-curve tasks from the step-1 calibration. Rule fixed and committed BEFORE any
step-1 result was read (2026-09-23 ~23:40 EDT). Per source (ARC-AGI-1 and ARC-AGI-2 never pooled):
  - every task solved on 1 to 3 of 4 solo attempts (in-between);
  - up to 30 tasks solved on 0 of 4, seeded sample: 0 of 4 is common for tasks with solo rates of .05 to .15,
    which is where Luna 5.6's board premium peaked, so the low tail must be sampled, not dropped;
  - up to 4 tasks solved on 4 of 4, seeded sample, as the easy anchor.
Solo rate = exact / attempts (a no-answer attempt is a miss)."""
import json, pathlib, random
root = pathlib.Path(__file__).resolve().parents[2]
per = json.loads((root / 'runs/probes/a10_solo_luna6/per_task.json').read_text())
rng = random.Random(100002)
for src in ('arc1', 'arc2'):
    xs = [x for x in per if x['source'] == src]
    mid = sorted(x['problem_id'] for x in xs if 0 < x['exact'] < x['attempts'])
    never = sorted(x['problem_id'] for x in xs if x['exact'] == 0)
    always = sorted(x['problem_id'] for x in xs if x['exact'] == x['attempts'])
    pick = sorted(mid + rng.sample(never, min(30, len(never))) + rng.sample(always, min(4, len(always))))
    json.dump({'evolution_pool': pick, 'note': f'A10 Luna 6 curve, {src}: {len(mid)} in-between + up to 30 of {len(never)} never + up to 4 of {len(always)} always'},
              open(root / f'scripts/a10/curve_{src}.json', 'w'), indent=1)
    print(src, 'in-between', len(mid), 'never', len(never), 'always', len(always), '-> picked', len(pick))
