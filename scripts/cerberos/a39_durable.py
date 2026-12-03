"""A39 operational adapter: unchanged bank draws/prompts/seeds, durable bounded execution."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import getpass
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import urllib.request
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
from evo_blackboard.benchmarks.arc_agi import plurality_vote
from evo_blackboard.experiments.checkpoint import (CheckpointSession, PauseRequested, atomic_bytes,
    atomic_json, content_hash, read_checkpoint)
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos.context import ContextGuard
from scripts.a16_cerberos.curve import Call, audit_saved_calls
from scripts.a16_cerberos.runtime import server_command
from scripts.a16_cerberos.screen import Job, invoke_http
from scripts.a23.common import plain_board
from scripts.a32.common import arc_tasks
from scripts.cerberos.bank import read as read_bank
from scripts.cerberos.confirm_from_bank import draw
from scripts.group_structure_evolution import one_call


def plan(bank, tasks):
    """Compile through the registered plain_board itself; no model or transport call."""
    jobs, pools = [], []
    for label, ts in tasks.items():
        for task in ts:
            for rep in range(10):
                answers = draw(bank, task.problem_id, 10, 139001, rep)
                posted = answers[:5]
                class Capture:
                    def complete(self, t, prompt, seed, schema, effort):
                        jobs.append(Call(t, label, 'deliberator', rep, len(jobs) % 5,
                                         seed, prompt, schema))
                        return json.dumps({'output': t.test_output}), 0, 0
                plain_board(Capture(), task, posted, (139000, task.problem_id, rep),
                            {'part': 'bank_confirm', 'rep': rep}, 'medium', [], parallel=False)
                pools.append((label, task, rep, answers))
    return jobs, pools


def score(call, saved):
    body = json.loads(saved.response.text)
    if body.get('error') or not body.get('choices'):
        raise RuntimeError('Known server error saved; stop for audit, never resample')
    client = OpenAICompatibleAPIClient(endpoint='http://127.0.0.1:1/v1/chat/completions')
    class Replay:
        def complete(self, *args):
            return client._extract_text(body), saved.response.prompt_tokens, saved.response.completion_tokens
    return one_call(Replay(), call.task, call.prompt, call.schema, 'medium', call.seed,
        {'part': 'bank_confirm', 'rep': call.rep, 'role': 'deliberator', 'slot': call.slot}, [], retries=0)


def rows_for(pools, records):
    rows = {}
    for label, task, rep, answers in pools:
        ds = [records[(label, task.problem_id, rep, j)] for j in range(5)]
        rows.setdefault(label, []).append({'problem_id': task.problem_id, 'rep': rep, 'agents': 10,
            'k_all': sum(bool(q['exact']) for q in answers),
            'voting': plurality_vote([q['grid'] for q in answers])[0] == task.test_output,
            'half_all_prc': plurality_vote([r['grid'] for r in ds])[0] == task.test_output,
            'board_failed_calls': sum(r['call_failed'] for r in ds),
            'tokens': {'prompt': sum(r['prompt_tokens'] for r in ds),
                       'completion': sum(r['completion_tokens'] for r in ds), 'calls': 5},
            'answers': [[q['source'], q['seed']] for q in answers]})
    return rows


def source_summary(tasks, rows, calls, manifest, root):
    return {'mode':'live','model':manifest['served_model'],
        'tasks':len(tasks),'pools':len(rows),'calls':len(calls),
        'voting':sum(r['voting'] for r in rows)/len(rows),
        'half_all_prc':sum(r['half_all_prc'] for r in rows)/len(rows),
        'failed_after_retry':sum(c['call_failed'] for c in calls),
        'source_host':'cerberos','artifact_root':str(root),'adapter':'a39_durable_v1',
        'recovery':manifest.get('recovery')}


class Pool:
    def __init__(self, specs):
        import queue
        self.q = queue.Queue()
        for spec in specs:
            for _ in range(16):
                self.q.put(SimpleNamespace(**spec))
    @contextmanager
    def lease(self):
        replica = self.q.get()
        try:
            yield replica
        finally:
            self.q.put(replica)


def execute(cp, jobs, pool, model, publish, invoke=invoke_http):
    records = {}
    lock = threading.Lock()
    def one(call):
        identity = call.identity(model)
        rec = cp.load_value(call.namespace, 'calls', identity=identity)
        if rec is None:
            if cp.validate_call(call.namespace, 'completion', request=identity):
                saved = cp.call(call.namespace, 'completion', request=identity,
                    invoke=lambda: None, required_seconds=0)
            else:
                with pool.lease() as replica:
                    cp.control.check()
                    def send():
                        cp.save_value(call.namespace, 'routes', {'uuid': replica.uuid,
                            'endpoint': replica.endpoint, 'sent_unix': time.time()}, identity=identity)
                        # AllocationControl closes admission and Slurm bounds
                        # GPU ownership. A slow/preempted call must not lose its
                        # response merely because a socket timer elapsed.
                        return invoke(Job(call.task, call.slot, replica.endpoint, call.payload(model)), timeout=None)
                    saved = cp.call(call.namespace, 'completion', request=identity, invoke=send, required_seconds=0)
            rec = score(call, saved)
            replacement = cp.load_value(call.namespace, 'replacement_authorizations', identity=identity)
            if replacement is not None:
                rec['replacement_of_unknown_attempt'] = replacement
            cp.save_value(call.namespace, 'calls', rec, identity=identity)
        with lock:
            records[(call.source, call.task.problem_id, call.rep, call.slot)] = rec
            if len(records) % 5 == 0:
                publish({'stage': 'confirming', 'saved_calls': len(records), 'planned_calls': len(jobs)})
        return rec
    # Audit every planned request and all historical records before first dispatch.
    audit_saved_calls(cp)
    for call in jobs:
        cp.validate_call(call.namespace, 'completion', request=call.identity(model))
    def safe(call):
        try:
            return one(call)
        except BaseException:
            cp.control.request_stop('stop_or_error_drain')
            raise
    with ThreadPoolExecutor(max_workers=96) as ex:
        list(ex.map(safe, jobs))
    return records


def stop_server(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def assigned_specs():
    jobid = os.environ['SLURM_JOB_ID']
    alloc = subprocess.check_output(['scontrol', 'show', 'job', jobid, '-o'], text=True)
    if f'UserId={getpass.getuser()}(' not in alloc or 'JobState=RUNNING' not in alloc or 'NodeList=cerberos' not in alloc:
        raise RuntimeError('Not an owned running Cerberos allocation')
    indices = [int(v) for v in os.environ['SLURM_JOB_GPUS'].split(',')]
    info = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    gpus = {int(v[0]): v for line in info.splitlines() if (v := [s.strip() for s in line.split(',')])}
    specs = []
    for idx in indices:
        # Slurm's physical id is not NVML's cgroup-local index. A one-GPU
        # allocation exposes only its assigned UUID, locally numbered zero.
        visible = next(iter(gpus.values())) if len(indices)==len(gpus)==1 else gpus[idx]
        _, uuid, memory, util = visible
        if int(memory) > 100 or int(util) != 0:
            raise RuntimeError(f'Allocated GPU {idx} is occupied; refusing')
        specs.append({'uuid': uuid, 'port': 18510+idx,
                      'endpoint': f'http://127.0.0.1:{18510+idx}/v1/chat/completions'})
    return specs


def start_server(root,m,spec):
    log=(root/'logs'/f'server_{os.environ["SLURM_JOB_ID"]}_{spec["port"]}.log').open('x')
    env = os.environ | {'CUDA_VISIBLE_DEVICES': spec['uuid'], 'OMP_NUM_THREADS':'4',
        'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1', 'VLLM_NO_USAGE_STATS':'1',
        'PATH':str(root/'.venv/bin')+':'+os.environ.get('PATH','')}
    proc=subprocess.Popen(server_command(root,m,spec['port']),env=env,
        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    return proc,log


def ready_helpers(root, slots=5):
    """Select live, unreleased launches; old resume receipts remain pending."""
    ready={}
    for slot in range(slots):
        path=root/'helpers'/f'{slot}.json'
        if not path.exists():return None
        h=json.loads(path.read_text())
        if not h.get('launch_token'):return None
        released=root/'helpers'/f'{slot}_released.json'
        if released.exists() and json.loads(released.read_text()).get('launch_token')==h['launch_token']:
            return None
        try:
            alloc=subprocess.check_output(['scontrol','show','job',h['job_id'],'-o'],text=True)
        except subprocess.CalledProcessError:
            return None
        if (f'UserId={getpass.getuser()}(' not in alloc or 'JobState=RUNNING' not in alloc
                or 'NodeList=cerberos' not in alloc):return None
        ready[str(slot)]=h
    return ready


def helper(root,m,slot):
    launch_token=uuid.uuid4().hex
    specs=assigned_specs()
    assert len(specs)==1
    proc,log=start_server(root,m,specs[0])
    # The master stops admission at the warning and drains requests. Helpers
    # retain servers through that drain, not killing them on the same USR1.
    signal.signal(signal.SIGUSR1,lambda *args:None)
    def terminate(*args):
        raise SystemExit('allocation terminated')
    signal.signal(signal.SIGTERM,terminate)
    try:
        end=min(time.time()+1200,m['deadline_unix']-60)
        ready=False
        while time.time()<end:
            if proc.poll() is not None: raise RuntimeError('Helper server failed')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{specs[0]["port"]}/health',timeout=2) as r:
                    ready=r.status==200
            except OSError: pass
            if ready: break
            time.sleep(2)
        if not ready: raise RuntimeError('Helper startup deadline')
        atomic_json(root/'helpers'/f'{slot}.json',{'job_id':os.environ['SLURM_JOB_ID'],
                    'launch_token':launch_token,'server_pid':proc.pid,'ready_unix':time.time(),**specs[0]},replace=True)
        acknowledgement_deadline=time.time()+1200
        acknowledged=False
        while time.time()<m['deadline_unix']-60:
            if proc.poll() is not None: raise RuntimeError('Helper server exited')
            status=root/'status.json'
            if status.exists():
                current=json.loads(status.read_text())
                # A resumed root retains the previous master's terminal status.
                # Stop only for a master that acknowledged this server launch.
                if current.get('helper_launches',{}).get(str(slot))==launch_token:
                    acknowledged=True
                    if current.get('stage') in ('completed','blocked','paused'):break
            # A new master can fail before registering any helper. Do not
            # retain an unclaimed GPU for the full allocation in that case.
            if not acknowledged and time.time()>=acknowledgement_deadline:break
            time.sleep(2)
    finally:
        stop_server(proc)
        log.close()
        atomic_json(root/'helpers'/f'{slot}_released.json',{'job_id':os.environ['SLURM_JOB_ID'],
                    'launch_token':launch_token,'released_unix':time.time(),'server_returncode':proc.returncode},replace=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--preflight', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--helper',type=int)
    args = ap.parse_args()
    root = args.root.resolve()
    m = json.loads((root/'manifest.json').read_text())
    for name, digest in m['source_sha256'].items():
        if hashlib.sha256((root/'source'/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Source changed: {name}')
    bank_dir = root/'source/runs/a16/cerberos/kevin_handoff_20261020'
    for name, digest in m['bank_sha256'].items():
        if hashlib.sha256((bank_dir/name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Bank bytes changed')
    if args.helper is not None:
        return helper(root,m,args.helper)
    bank, _ = read_bank(bank_dir)
    arc = arc_tasks()
    tasks = {}
    for label in ('arc1', 'arc1_mid', 'arc2'):
        ids = json.loads((root/f'source/scripts/a39/confirm_{label}.json').read_text())['evolution_pool']
        tasks[label] = [arc['arc2' if label == 'arc2' else 'arc1'][p] for p in ids]
    jobs, pools = plan(bank, tasks)
    assert len(jobs) == 1850 and len(pools) == 370
    from transformers import AutoTokenizer
    guard = ContextGuard(AutoTokenizer.from_pretrained(m['model_path'], local_files_only=True), 65536)
    report = guard.check(jobs, m['served_model'])
    report.update(plan_sha256=content_hash([j.identity(m['served_model']) for j in jobs]),
                  task_fingerprints={t.problem_id: content_hash(t.model_dump()) for ts in tasks.values() for t in ts})
    if report['overflows']:
        raise RuntimeError('Registered context would overflow; no inference started')
    if args.preflight:
        atomic_json(root/'preflight.json', report)
        print(json.dumps(report), flush=True)
        return 0
    if report != json.loads((root/'preflight.json').read_text()):
        raise RuntimeError('Preflight identity changed')
    jobid = os.environ['SLURM_JOB_ID']
    specs = assigned_specs()
    status = {'source_host': socket.gethostname(), 'artifact_root': str(root), 'job_id': jobid,
        'controller_pid': os.getpid(), 'gpus': specs, 'deadline': m['deadline'], 'planned_calls':1850}
    def publish(changes):
        status.update(changes, observed_unix=time.time())
        atomic_json(root/'status.json', status, replace=True)
    processes, logs = [], []
    try:
        remaining = int(m['deadline_unix']-time.time())
        config = CheckpointConfig(wall_time_seconds=remaining, safety_margin_seconds=7200)
        with CheckpointSession(root/'checkpoints', fingerprint=content_hash(m), phase='confirm',
                               seed=139001, config=config, resume=args.resume) as cp:
            cp.save_progress(transport_timeout_seconds=None,
                             operational_adapter='a39_timeout_v2')
            audit_saved_calls(cp)
            for spec in specs:
                cp.control.check()
                proc,log=start_server(root,m,spec)
                logs.append(log)
                processes.append(proc)
            publish({'stage':'loading_models', 'server_pids':[p.pid for p in processes]})
            pending = set(range(len(specs)))
            while pending:
                cp.control.check()
                for i in list(pending):
                    if processes[i].poll() is not None:
                        raise RuntimeError(f'Server exited on {specs[i]["port"]}')
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{specs[i]["port"]}/health',timeout=2) as r:
                            if r.status==200: pending.remove(i)
                    except OSError:
                        pass
                if pending: time.sleep(2)
            helper_deadline=time.time()+1200
            while True:
                cp.control.check()
                helpers=ready_helpers(root)
                if helpers is not None: break
                if time.time()>helper_deadline: raise RuntimeError('Helpers not ready within 20 minutes')
                time.sleep(2)
            for slot,h in helpers.items():
                status.setdefault('helper_launches',{})[slot]=h['launch_token']
                specs.append({k:h[k] for k in ('uuid','port','endpoint')})
            assert len({s['uuid'] for s in specs})==6
            publish({'stage':'ready','gpus':specs, 'ready_replicas':len(specs), 'max_inflight':16*len(specs)})
            records = execute(cp,jobs,Pool(specs),m['served_model'],publish)
            rows = rows_for(pools,records)
            for label, rs in rows.items():
                out = root/'source/runs/a39'/f'confirm10_{label}'
                atomic_bytes(out/'rows.jsonl', ''.join(json.dumps(r)+'\n' for r in rs).encode())
                cs=[r for (src,*_),r in records.items() if src==label]
                atomic_bytes(out/'calls.jsonl', ''.join(json.dumps(c)+'\n' for c in cs).encode())
                atomic_json(out/'summary.json', source_summary(tasks[label],rs,cs,m,root))
            subprocess.run([str(root/'.venv/bin/python'),'scripts/a39/atlas_and_cells.py','--write-cells'],
                cwd=root/'source',stdout=(root/'logs/analysis.log').open('x'),check=True)
            cp.completed=True
            publish({'stage':'completed','saved_calls':len(records),'pools':370,'unknown_outcomes':0,
                     'original_unknown_attempts':m.get('recovery',{}).get('original_unknown_attempts',0)})
    except PauseRequested as exc:
        publish({'stage':'paused','reason':str(exc)})
        return 75
    except BaseException as exc:
        publish({'stage':'blocked','reason':f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        for proc in processes: stop_server(proc)
        for log in logs: log.close()
        publish({'master_server_released':True})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
