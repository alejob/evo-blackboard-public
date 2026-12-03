"""Durable Gemma A41/A42-1 arms; native thinking, 65536 output, no A40 calls."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dataclasses import dataclass
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from types import SimpleNamespace

from evo_blackboard.experiments.checkpoint import content_hash,read_checkpoint
from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
from scripts.a16_cerberos.curve import Call,audit_saved_calls
from scripts.a16_cerberos.screen import invoke_http
from scripts.a40.sequential import seed_parts
from scripts.a41.long_judge import long_prompt
from scripts.a42.three_tests import one_context_prompt,one_context_schema,_assessments
from evo_blackboard.experiments.group_structure import deliberator_schema
from scripts.a23.common import STRUCTURE
from scripts.group_structure_evolution import stable_seed,one_call


@dataclass(frozen=True)
class LongCall(Call):
    def payload(self,model):
        p=super().payload(model);p['max_tokens']=65536;return p


def plan(units,tasks):
    jobs=[]
    for u in units:
        t=tasks[u['problem_id']];parts=seed_parts(u)
        jobs.append(LongCall(t,u['source'],'a41',u['board'],0,
            stable_seed('a41long',*parts,'thinking_65536'),long_prompt(t,u['posted'],parts),deliberator_schema(t,STRUCTURE)))
        jobs.append(LongCall(t,u['source'],'a42_one_context',u['board'],0,
            stable_seed('a42one',*parts),one_context_prompt(t,u['posted'],parts),one_context_schema(t)))
    return jobs


class ScheduledPool:
    def __init__(self,specs,clock=time.time,per_gpu=16):
        self.specs=specs;self.clock=clock;self.cap=per_gpu
        self.active={s['uuid']:0 for s in specs};self.cv=threading.Condition()
    def accepting_gpus(self):
        return sum(self.clock()<s.get('admission_until',float('inf')) for s in self.specs)
    @contextmanager
    def lease(self):
        from types import SimpleNamespace
        with self.cv:
            while True:
                eligible=[s for s in self.specs if self.clock()<s.get('admission_until',float('inf'))]
                if not eligible:raise RuntimeError('No replica accepts new work')
                free=[s for s in eligible if self.active[s['uuid']]<self.cap]
                if free:
                    spec=min(free,key=lambda s:self.active[s['uuid']]);self.active[spec['uuid']]+=1;break
                self.cv.wait(timeout=1)
        try:yield SimpleNamespace(**spec)
        finally:
            with self.cv:
                self.active[spec['uuid']]-=1;self.cv.notify_all()


def run(cp,jobs,pool,model,publish,invoke=invoke_http):
    audit_saved_calls(cp)
    expected={j.namespace:j.identity(model) for j in jobs}
    for p in (cp.root/'requests').glob('*/*.json'):
        request=read_checkpoint(p)['request']
        if expected.get(request['namespace'])!=request:raise RuntimeError('Saved request outside frozen long plan')
    for j in jobs:
        exists=cp.validate_call(j.namespace,'completion',request=j.identity(model))
        if cp.load_value(j.namespace,'calls',identity=j.identity(model)) is not None and not exists:
            raise RuntimeError('Scored call without saved response')
    result={};lock=threading.Lock()
    def one(j):
        identity=j.identity(model);row=cp.load_value(j.namespace,'calls',identity=identity)
        if row is None:
            if cp.validate_call(j.namespace,'completion',request=identity):
                saved=cp.call(j.namespace,'completion',request=identity,invoke=lambda:None,required_seconds=0)
            else:
                with pool.lease() as spec:
                    cp.control.check()
                    def send():
                        cp.save_value(j.namespace,'routes',{'uuid':spec.uuid,'endpoint':spec.endpoint,'sent_unix':time.time()},identity=identity)
                        return invoke(SimpleNamespace(endpoint=spec.endpoint,payload=j.payload(model)),timeout=None)
                    saved=cp.call(j.namespace,'completion',request=identity,invoke=send,required_seconds=0)
            body=json.loads(saved.response.text)
            if body.get('error') or not body.get('choices'):raise RuntimeError('Known server error saved; audit required')
            client=OpenAICompatibleAPIClient(endpoint='http://127.0.0.1:1/v1/chat/completions')
            holder={}
            class Replay:
                def complete(self,*a):
                    if body['choices'][0].get('finish_reason')=='length':
                        raise ValueError("Completion stopped with finish_reason 'length'")
                    holder['text']=client._extract_text(body)
                    return holder['text'],saved.response.prompt_tokens,saved.response.completion_tokens
            row=one_call(Replay(),j.task,j.prompt,j.schema,'medium',j.seed,
                {'part':'natural','board':j.rep,'role':j.phase,'setting':'thinking_65536'},[],retries=0)
            row.update(prompt_tokens=saved.response.prompt_tokens,completion_tokens=saved.response.completion_tokens,
                seconds=round(saved.seconds,3),length_out=body['choices'][0].get('finish_reason')=='length',
                namespace=j.namespace,source=j.source)
            if j.phase=='a42_one_context':
                row['assessment_grids']=_assessments(holder.get('text','')) if not row['call_failed'] else [None]*5
            cp.save_value(j.namespace,'calls',row,identity=identity)
        with lock:
            result[j.namespace]=row
            if len(result)%2==0:
                publish({'stage':'long_context','saved_calls':len(result),'planned_calls':len(jobs),
                    'gpus_accepting_new_work':pool.accepting_gpus()})
        return row
    def safe(j):
        try:return one(j)
        except BaseException:
            cp.control.request_stop('drain_after_stop_or_error');raise
    with ThreadPoolExecutor(max_workers=112) as ex:list(ex.map(safe,jobs))
    return result


def preflight(jobs,tokenizer,model,context):
    from scripts.a16_cerberos.context import ContextGuard
    report=ContextGuard(tokenizer,context).check(jobs,model)
    report.update(output_budget=65536,plan_sha256=content_hash([j.identity(model) for j in jobs]))
    return report


def startup_helpers(manifest,now):
    return 6 if now<manifest['night_admission_until'] else 5


def main():
    import argparse,os,random,urllib.request
    from evo_blackboard.experiments.checkpoint import CheckpointSession,PauseRequested,atomic_json,atomic_bytes
    from evo_blackboard.genomes.checkpoint import CheckpointConfig
    from evo_blackboard.benchmarks.arc_agi import plurality_vote
    from scripts.a16_cerberos.runtime import verify_files,sha256
    from scripts.a40.sequential import natural_units
    from scripts.cerberos.a39_durable import assigned_specs,start_server,stop_server,helper,ready_helpers
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--helper',type=int);ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--resume',action='store_true');a=ap.parse_args();root=a.root.resolve()
    m=json.loads((root/'manifest.json').read_text());verify_files(root,m,full_weights=False)
    bank=root/'source/runs/a16/cerberos/kevin_handoff_20261020'
    for name,digest in m['bank_sha256'].items():
        if sha256(bank/name)!=digest:raise RuntimeError('Proposal bank changed')
    if not a.preflight and time.time()>=m['deadline_unix']-7200:raise RuntimeError('Allocation admission deadline expired')
    if a.helper is not None:
        h=dict(m)
        if a.helper==5:
            if time.time()>=m['night_admission_until']:raise RuntimeError('Night GPU startup/admission window expired')
            h['deadline_unix']=m['reduce_at_unix']+60
        return helper(root,h,a.helper)
    units,tasks=natural_units('gemma',16);jobs=plan(units,tasks)
    if len(units)!=592 or len(jobs)!=1184:raise RuntimeError('Expected 592 fixed A40 Gemma boards and two arms')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(m['model_path'],local_files_only=True)
    report=preflight(jobs,tokenizer,m['served_model'],m['max_model_len'])
    report.update(boards_sha256=content_hash(units),boards=592,tasks=37)
    if report['overflows']:raise RuntimeError('Full 65536 output allowance does not fit; no inference')
    if a.preflight:
        atomic_json(root/'preflight.json',report)
        atomic_json(root/'boards.json',units)
        print(json.dumps(report),flush=True);return 0
    if report!=json.loads((root/'preflight.json').read_text()):raise RuntimeError('Frozen preflight changed')
    if units!=json.loads((root/'boards.json').read_text()):raise RuntimeError('Frozen boards changed')
    specs=assigned_specs();status={'source_host':'cerberos','artifact_root':str(root),
        'job_id':os.environ['SLURM_JOB_ID'],'controller_pid':os.getpid(),'planned_calls':1184,
        'comparison_status':'Exact A40 baseline not run; do not claim board contrast yet',
        'reduce_at':m['reduce_at'],'night_admission_until':m['night_admission_until'],
        'transport_timeout_seconds':None,'max_output_tokens':65536,'max_model_len':m['max_model_len']}
    def publish(change):
        status.update(change,observed_unix=time.time());atomic_json(root/'status.json',status,replace=True)
    processes=[];logs=[]
    try:
        with CheckpointSession(root/'checkpoints',fingerprint=content_hash(m),phase='long',seed=140001,
                config=CheckpointConfig(wall_time_seconds=int(m['deadline_unix']-time.time()),safety_margin_seconds=7200),resume=a.resume) as cp:
            audit_saved_calls(cp)
            for j in jobs:cp.validate_call(j.namespace,'completion',request=j.identity(m['served_model']))
            for s in specs:
                cp.control.check();p,l=start_server(root,m,s);processes.append(p);logs.append(l)
            publish({'stage':'loading_models','server_pids':[p.pid for p in processes]})
            startup=time.time()+1200
            while True:
                cp.control.check()
                if any(p.poll() is not None for p in processes):raise RuntimeError('Master server exited')
                healthy=True
                for s in specs:
                    try:
                        with urllib.request.urlopen(s['endpoint'].replace('/v1/chat/completions','/health'),timeout=2) as r:
                            healthy=healthy and r.status==200
                    except OSError:healthy=False
                helper_count=startup_helpers(m,time.time())
                hs=ready_helpers(root,slots=helper_count)
                if healthy and hs is not None:break
                if time.time()>startup:raise RuntimeError('Seven replicas not ready within startup window')
                time.sleep(2)
            for slot,h in hs.items():
                status.setdefault('helper_launches',{})[slot]=h['launch_token']
                s={k:h[k] for k in ('uuid','port','endpoint')}
                if slot=='5':s.update(admission_until=m['night_admission_until'],release_at=m['reduce_at_unix'],night_only=True)
                specs.append(s)
            if len({s['uuid'] for s in specs})!=helper_count+1:raise RuntimeError('Distinct owned GPUs required')
            publish({'stage':'ready','gpus':specs,'ready_replicas':len(specs),'max_inflight':16*len(specs)})
            random.Random(141041).shuffle(jobs)
            records=run(cp,jobs,ScheduledPool(specs),m['served_model'],publish)
            summaries={}
            for arm in ('a41','a42_one_context'):
                js=[j for j in jobs if j.phase==arm];rs=[records[j.namespace] for j in js]
                rows=[{'problem_id':j.task.problem_id,'source':j.source,'board':j.rep,'correct':r['exact'],
                    'failed':r['call_failed'],'tokens':r['prompt_tokens']+r['completion_tokens'],
                    **({'plurality_correct':plurality_vote(r['assessment_grids'])[0]==j.task.test_output,
                        'readable_assessments':sum(g is not None for g in r['assessment_grids'])} if arm=='a42_one_context' else {})}
                    for j,r in zip(js,rs)]
                summary={'source_host':'cerberos','artifact_root':str(root),'arm':arm,'model':m['served_model'],
                    'setting':'thinking_65536','calls':len(rs),'boards':len(rows),'tasks':37,
                    'accuracy':sum(r['correct'] for r in rows)/len(rows),
                    'failed_calls':sum(r['call_failed'] for r in rs),'length_outs':sum(r['length_out'] for r in rs),
                    'prompt_tokens':sum(r['prompt_tokens'] for r in rs),'completion_tokens':sum(r['completion_tokens'] for r in rs),
                    'comparison_status':status['comparison_status']}
                if arm=='a42_one_context':summary['plurality_accuracy']=sum(r['plurality_correct'] for r in rows)/len(rows)
                out=root/'source/runs/long_context_gemma'/arm
                atomic_json(out/'summary.json',summary)
                atomic_bytes(out/'rows.jsonl',''.join(json.dumps(r)+'\n' for r in rows).encode());summaries[arm]=summary
            atomic_json(root/'summary.json',summaries)
            cp.completed=True;publish({'stage':'completed','saved_calls':len(records),'unknown_outcomes':0})
    except PauseRequested as exc:
        publish({'stage':'paused','reason':str(exc)});return 75
    except BaseException as exc:
        publish({'stage':'blocked','reason':f'{type(exc).__name__}: {exc}'});raise
    finally:
        for p in processes:stop_server(p)
        for l in logs:l.close()
        publish({'master_server_released':True})
    return 0


if __name__=='__main__':raise SystemExit(main())
