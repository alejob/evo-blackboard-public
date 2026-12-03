import collections
import csv
import json
import pathlib
import sys

root = pathlib.Path('/home/tperezacle/gemma_a40_20261028_v1/checkpoints')
files = {k: {p.stem: p for p in (root / k).rglob('*.json')} for k in ('requests', 'responses', 'calls')}
assert all(len(v) == 5328 for v in files.values())
assert files['requests'].keys() == files['responses'].keys()
requests = {}
for key in files['requests']:
    req = json.loads(files['requests'][key].read_text())['payload']
    res = json.loads(files['responses'][key].read_text())['payload']
    seed = req['request']['payload']['seed']
    assert seed not in requests and req['request_hash'] == res['request_hash']
    requests[seed] = (req, res)
rows = []
for path in files['calls'].values():
    call = json.loads(path.read_text())['payload']
    v = call['value']
    req, res = requests.pop(v['seed'])
    assert call['namespace'].split('/')[1:3] == [v['problem_id'], str(v['seed'])]
    assert v['prompt_tokens'] == res['response']['prompt_tokens']
    assert v['completion_tokens'] == res['response']['completion_tokens']
    assert 0 <= abs((res['received_unix'] - req['started_unix']) - res['seconds']) < 1
    rows.append({k: v[k] for k in ('problem_id', 'board', 'role', 'slot', 'attempt', 'seed', 'prompt_tokens', 'completion_tokens')} | {'started_unix': req['started_unix'], 'received_unix': res['received_unix'], 'duration_seconds': res['seconds']})
assert not requests and len(rows) == 5328
groups = collections.Counter((r['problem_id'], r['board'], r['role']) for r in rows)
assert len(groups) == 1184 and all(n == (5 if role == 'judge' else 4) for (_, _, role), n in groups.items())
assert len({(r['problem_id'], r['board']) for r in rows}) == 592
assert len({(r['problem_id'], r['board'], r['role'], r['slot'], r['attempt']) for r in rows}) == 5328
rows.sort(key=lambda r: (r['problem_id'], r['board'], r['role'], r['slot'], r['attempt']))
w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
w.writeheader()
w.writerows(rows)
