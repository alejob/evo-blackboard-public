"""Prospective Kevin reviewer control; no live calls on import."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dataclasses import dataclass
import json
import random
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace
from collections import defaultdict

from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments.checkpoint import read_checkpoint, PauseRequested, content_hash
from evo_blackboard.experiments.group_structure import render_deliberator_prompt, deliberator_schema, select_visible
from scripts.a16_cerberos.curve import Call, audit_saved_calls
from scripts.a16_cerberos.screen import invoke_http
from scripts.a23.common import STRUCTURE
from scripts.cerberos.confirm_from_bank import draw
from scripts.group_structure_evolution import stable_seed, one_call

SEED = 140001
PREVIOUS = '\n\nPrevious review (unverified; it may be wrong):\n'
INSTRUCTION = '\nReassess the original candidates and worked examples. You may keep or revise the previous verdict. Return the same JSON answer format, with a short rationale and confidence.'


@dataclass(frozen=True)
class ReviewCall(Call):
    output_cap: int = 32768
    token_ceiling: int = 0

    def payload(self, model):
        p = super().payload(model)
        p['max_tokens'] = self.output_cap
        return p


def prompt_tokens(tokenizer, prompt):
    return len(tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=True,
        add_generation_prompt=True, return_dict=False, enable_thinking=True))


def make_call(task, posted, label, rep, arm, slot, previous, tokenizer, model):
    if arm not in ('parallel', 'sequential'):
        raise ValueError('Unknown arm')
    shown = [{'slot': i, **{k: q.get(k) for k in ('grid', 'rationale', 'confidence')}}
             for i, q in enumerate(posted)]
    visible = select_visible(shown, STRUCTURE, random.Random(stable_seed('a40view', SEED, label, task.problem_id, rep, slot)))
    base = render_deliberator_prompt(task, visible, STRUCTURE)
    prompt = base
    if arm == 'sequential' and slot > 0:
        if previous is None:
            raise ValueError('Previous durable verdict required')
        verdict = {'output': previous.get('grid'), 'rationale': str(previous.get('rationale') or '')[:300],
                   'confidence': previous.get('confidence')}
        prompt += PREVIOUS + json.dumps(verdict, separators=(',', ':')) + INSTRUCTION
    base_n, actual_n = prompt_tokens(tokenizer, base), prompt_tokens(tokenizer, prompt)
    # Each corresponding pass has the same input+output allowance. Sequential
    # context overhead consumes output allowance; unused credit is not recycled.
    cap = min(32768, base_n + 32768 - actual_n)
    if cap <= 0 or actual_n + cap > 65536:
        raise ValueError('Context/budget overflow; no request admitted')
    return ReviewCall(task=task, source=label, phase='review', rep=rep, slot=slot,
        seed=stable_seed('a40review', SEED, label, task.problem_id, rep, arm, slot),
        prompt=prompt, schema=deliberator_schema(task, STRUCTURE), arm=arm, output_cap=cap,
        token_ceiling=base_n+32768)


def read_saved(cp, call, model):
    identity = call.identity(model)
    exists = cp.validate_call(call.namespace, 'completion', request=identity)
    row = cp.load_value(call.namespace, 'calls', identity=identity)
    if row is not None and not exists:
        raise RuntimeError('Scored call without durable response')
    if row is not None or not exists:
        return row
    saved = cp.call(call.namespace, 'completion', request=identity, invoke=lambda: None, required_seconds=0)
    return save_score(cp, call, model, saved)


def save_score(cp, call, model, saved):
    body = json.loads(saved.response.text)
    if body.get('error') or not body.get('choices'):
        raise RuntimeError('Known server error retained; audit required, no resampling')
    if saved.response.completion_tokens > call.output_cap or saved.response.prompt_tokens + saved.response.completion_tokens > call.token_ceiling:
        raise RuntimeError('Provider exceeded registered token allowance; durable response retained for audit')
    client = OpenAICompatibleAPIClient(endpoint='http://127.0.0.1:1/v1/chat/completions')
    class Replay:
        def complete(self, *args):
            return client._extract_text(body), saved.response.prompt_tokens, saved.response.completion_tokens
    row = one_call(Replay(), call.task, call.prompt, call.schema, 'medium', call.seed,
        {'part': 'reviewer_control', 'rep': call.rep, 'role': call.arm, 'slot': call.slot}, [], retries=0)
    row.update(prompt_tokens=saved.response.prompt_tokens, completion_tokens=saved.response.completion_tokens,
        length_out=body['choices'][0].get('finish_reason') == 'length', seconds=round(saved.seconds, 3),
        output_cap=call.output_cap, token_ceiling=call.token_ceiling)
    cp.save_value(call.namespace, 'calls', row, identity=call.identity(model))
    return row


def execute_arm(cp, unit, arm, pool, tokenizer, model, publish, invoke=invoke_http, *, slots=5):
    label, task, rep, posted = unit
    rows = []
    for slot in range(slots):
        call = make_call(task, posted, label, rep, arm, slot, rows[-1] if rows else None, tokenizer, model)
        row = read_saved(cp, call, model)
        if row is None:
            with pool.lease() as replica:
                cp.control.check()
                def send():
                    cp.save_value(call.namespace, 'routes', {'uuid': replica.uuid, 'endpoint': replica.endpoint,
                        'sent_unix': time.time()}, identity=call.identity(model))
                    return invoke(SimpleNamespace(endpoint=replica.endpoint, payload=call.payload(model)), timeout=None)
                saved = cp.call(call.namespace, 'completion', request=call.identity(model), invoke=send, required_seconds=0)
            row = save_score(cp, call, model, saved)
        rows.append(row)
        publish(call.namespace)
    return rows


def audit(cp, units, tokenizer, model):
    audit_saved_calls(cp)
    seen = set()
    for unit in units:
        label, task, rep, posted = unit
        for arm in ('parallel', 'sequential'):
            previous = None
            missing = False
            for slot in range(5):
                namespace = f'{label}/{task.problem_id}/{rep}/review/{arm}/{slot}'
                if missing and arm == 'sequential':
                    # A chain can have no downstream intent before its predecessor.
                    continue
                call = make_call(task, posted, label, rep, arm, slot, previous, tokenizer, model)
                row = read_saved(cp, call, model)
                if row is not None:
                    seen.add(namespace)
                    previous = row
                else:
                    missing = True
    for path in (cp.root/'requests').glob('*/*.json'):
        namespace = read_checkpoint(path)['request']['namespace']
        if namespace not in seen:
            raise RuntimeError('Unexpected or non-prefix durable request')
    for path in (cp.root/'calls').glob('*/*.json'):
        if read_checkpoint(path)['namespace'] not in seen:
            raise RuntimeError('Unexpected scored call')


def run(cp, units, pool, tokenizer, model, publish, invoke=invoke_http):
    audit(cp, units, tokenizer, model)
    work = [(u, arm) for u in units for arm in ('parallel', 'sequential')]
    random.Random(SEED).shuffle(work)
    saved = set(); lock = threading.Lock()
    def tick(namespace):
        with lock:
            saved.add(namespace)
            if len(saved) % 10 == 0:
                publish({'stage': 'reviewing', 'saved_calls': len(saved), 'planned_calls': len(units)*10})
    def one(item):
        unit, arm = item
        try:
            rows = execute_arm(cp, unit, arm, pool, tokenizer, model, tick, invoke)
            return (unit[0], unit[1].problem_id, unit[2], arm), rows
        except BaseException:
            cp.control.request_stop('drain_after_stop_or_error')
            raise
    with ThreadPoolExecutor(max_workers=96) as ex:
        return dict(ex.map(one, work))


def units_from(bank, tasks):
    return [(label, task, rep, draw(bank, task.problem_id, 10, 139001, rep)[:5])
            for label, ts in tasks.items() for task in ts for rep in range(10)]


def difference_ci(rows, draws):
    per = defaultdict(list)
    for r in rows:
        per[r['problem_id']].append(int(r['sequential_final']) - int(r['parallel_plurality']))
    means = [sum(v)/len(v) for _, v in sorted(per.items())]
    if not means:
        return None
    rng = random.Random(20261026)
    samples = sorted(sum(rng.choice(means) for _ in means)/len(means) for _ in range(draws))
    return [round(sum(means)/len(means), 6), round(samples[int(.025*draws)], 6),
            round(samples[min(draws-1, int(.975*draws))], 6)]


def summarize(units, results, draws=10000):
    rows = []; tokens = {'parallel': 0, 'sequential': 0}
    calls = failures = lengths = 0
    for label, task, rep, posted in units:
        p = results[(label, task.problem_id, rep, 'parallel')]
        s = results[(label, task.problem_id, rep, 'sequential')]
        row = {'label': label, 'benchmark': 'arc2' if label == 'arc2' else 'arc1',
            'problem_id': task.problem_id, 'rep': rep,
            'k_posted': sum(q['grid'] == task.test_output for q in posted),
            'posted_vote': plurality_vote([q['grid'] for q in posted])[0] == task.test_output,
            'parallel_plurality': plurality_vote([q['grid'] for q in p])[0] == task.test_output,
            'sequential_final': bool(s[-1]['exact']),
            'sequential_plurality': plurality_vote([q['grid'] for q in s])[0] == task.test_output,
            'parallel_single_mean': sum(bool(q['exact']) for q in p)/5,
            'tokens': {a: sum(q['prompt_tokens']+q['completion_tokens'] for q in rs)
                      for a, rs in (('parallel', p), ('sequential', s))}}
        rows.append(row)
        for a in tokens:
            tokens[a] += row['tokens'][a]
        calls += len(p)+len(s)
        failures += sum(q['call_failed'] for q in p+s)
        lengths += sum(q['length_out'] for q in p+s)
    def group(rs):
        return {'tasks': len({r['problem_id'] for r in rs}), 'pools': len(rs),
            'sequential_final': sum(r['sequential_final'] for r in rs)/len(rs) if rs else None,
            'parallel_plurality': sum(r['parallel_plurality'] for r in rs)/len(rs) if rs else None,
            'difference_ci': difference_ci(rs, draws)}
    summary = {'calls': calls, 'pools': len(rows), 'tasks': len({r['problem_id'] for r in rows}),
        'primary': group([r for r in rows if r['benchmark'] == 'arc1']),
        'secondary_arc2': group([r for r in rows if r['benchmark'] == 'arc2']),
        'secondary_all': group(rows),
        'secondary_k_one': group([r for r in rows if r['k_posted'] == 1]),
        'tokens': tokens, 'failed_calls': failures, 'length_outs': lengths,
        'budget_note': 'Matched five calls and paired input+output token ceilings, not equal realized token expenditure.',
        'scope_note': 'A39-selected tasks and reused proposals; new reviewer outcomes. Not held-out evolution or the planted-board population.'}
    return rows, summary


def preflight(units, tokenizer, model):
    calls = [make_call(t,p,l,r,a,s,None,tokenizer,model)
             for l,t,r,p in units for a in ('parallel','sequential')
             for s in (range(5) if a == 'parallel' else range(1))]
    return {'planned_calls': len(units)*10, 'pools': len(units),
        'tasks': len({t.problem_id for _,t,_,_ in units}),
        'fixed_calls_checked': len(calls), 'max_model_len': 65536, 'max_output_tokens': 32768,
        'max_prompt_tokens': max(prompt_tokens(tokenizer,c.prompt) for c in calls),
        'overflows': [], 'dynamic_context_guard': 'Exact input+output admission before every sequential request.',
        'plan_sha256': content_hash({'units': [(l,t.model_dump(),r,p) for l,t,r,p in units],
            'fixed_calls': [c.identity(model) for c in calls], 'seed': SEED,
            'previous_marker': PREVIOUS, 'previous_instruction': INSTRUCTION,
            'previous_rationale_char_cap': 300, 'token_policy': 'paired pass base_input + 32768; overhead charged to output'})}


def load_units(root):
    from scripts.cerberos.bank import read
    from scripts.a32.common import arc_tasks
    bank, _ = read(root/'source/runs/a16/cerberos/kevin_handoff_20261020')
    arc = arc_tasks(); tasks = {}
    for label in ('arc1','arc1_mid','arc2'):
        ids = json.loads((root/f'source/scripts/a39/confirm_{label}.json').read_text())['evolution_pool']
        tasks[label] = [arc['arc2' if label == 'arc2' else 'arc1'][pid] for pid in ids]
    return units_from(bank, tasks)


def main():
    import argparse
    import getpass
    import os
    import subprocess
    import urllib.request
    from evo_blackboard.experiments.checkpoint import CheckpointSession, atomic_json, atomic_bytes
    from evo_blackboard.genomes.checkpoint import CheckpointConfig
    from scripts.a16_cerberos.runtime import verify_files, sha256
    from scripts.cerberos.a39_durable import Pool, assigned_specs, start_server, stop_server, helper, ready_helpers
    ap = argparse.ArgumentParser(); ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--helper', type=int); ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--resume', action='store_true'); args = ap.parse_args()
    root = args.root.resolve(); m = json.loads((root/'manifest.json').read_text())
    verify_files(root, m, full_weights=False)
    bank = root/'source/runs/a16/cerberos/kevin_handoff_20261020'
    for name, digest in m['bank_sha256'].items():
        if sha256(bank/name) != digest: raise RuntimeError('Frozen proposal bank changed')
    if not args.preflight and time.time() >= m['deadline_unix'] - 7200:
        raise RuntimeError('Admission cutoff expired; no GPU server started')
    if args.helper is not None:
        return helper(root, m, args.helper)
    units = load_units(root)
    if len(units) != 370: raise RuntimeError('Expected 370 fixed A39 boards')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(m['model_path'], local_files_only=True)
    report = preflight(units, tokenizer, m['served_model'])
    if args.preflight:
        atomic_json(root/'preflight.json', report); print(json.dumps(report), flush=True); return 0
    if report != json.loads((root/'preflight.json').read_text()):
        raise RuntimeError('Frozen preflight changed')
    specs = assigned_specs(); status = {'source_host': 'cerberos', 'artifact_root': str(root),
        'controller_pid': os.getpid(), 'job_id': os.environ['SLURM_JOB_ID'], 'planned_calls': 3700,
        'transport_timeout_seconds': None, 'gpus': specs, 'deadline': m['deadline']}
    def publish(change):
        status.update(change, observed_unix=time.time()); atomic_json(root/'status.json', status, replace=True)
    processes = []; logs = []
    try:
        with CheckpointSession(root/'checkpoints', fingerprint=content_hash(m), phase='review', seed=SEED,
                config=CheckpointConfig(wall_time_seconds=int(m['deadline_unix']-time.time()),
                    safety_margin_seconds=7200), resume=args.resume) as cp:
            audit(cp, units, tokenizer, m['served_model'])
            for spec in specs:
                cp.control.check(); proc, log = start_server(root, m, spec)
                processes.append(proc); logs.append(log)
            publish({'stage': 'loading_models', 'server_pids': [p.pid for p in processes]})
            end = time.time()+1200
            while True:
                cp.control.check()
                if any(p.poll() is not None for p in processes): raise RuntimeError('Master server exited')
                healthy = True
                for spec in specs:
                    try:
                        with urllib.request.urlopen(spec['endpoint'].replace('/v1/chat/completions','/health'), timeout=2) as r:
                            healthy = healthy and r.status == 200
                    except OSError: healthy = False
                helpers = ready_helpers(root)
                if healthy and helpers is not None: break
                if time.time() > end: raise RuntimeError('Six replicas not ready within startup limit')
                time.sleep(2)
            for slot,h in helpers.items():
                status.setdefault('helper_launches',{})[slot]=h['launch_token']
                specs.append({k: h[k] for k in ('uuid','port','endpoint')})
            if len({s['uuid'] for s in specs}) != 6: raise RuntimeError('Six distinct allocated GPUs required')
            publish({'stage':'ready','gpus':specs,'ready_replicas':6,'max_inflight':96})
            results = run(cp, units, Pool(specs), tokenizer, m['served_model'], publish)
            rows, summary = summarize(units, results)
            summary.update(source_host='cerberos', artifact_root=str(root),
                registration_sha256=sha256(root/'registration.json'), model=m['served_model'])
            out = root/'source/runs/reviewer_control/gemma'
            atomic_bytes(out/'rows.jsonl', ''.join(json.dumps(r)+'\n' for r in rows).encode())
            atomic_json(out/'summary.json', summary)
            cp.completed = True
            publish({'stage':'completed','saved_calls':summary['calls'],'pools':len(rows),'unknown_outcomes':0})
    except PauseRequested as exc:
        publish({'stage':'paused','reason':str(exc)}); return 75
    except BaseException as exc:
        publish({'stage':'blocked','reason':f'{type(exc).__name__}: {exc}'}); raise
    finally:
        for proc in processes: stop_server(proc)
        for log in logs: log.close()
        publish({'master_server_released':True})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
