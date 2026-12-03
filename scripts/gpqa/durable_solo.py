"""Durable GPQA solo screen. Scientific prompts, shuffles and scoring reuse solo_gpqa."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from evo_blackboard.agents.local_model import OpenAICompatibleAPIClient
from evo_blackboard.agents.schema_translation import build_response_format
from evo_blackboard.experiments.checkpoint import (CheckpointSession,PauseRequested,atomic_bytes,
    atomic_json,content_hash,read_checkpoint)
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos.screen import invoke_http
from scripts.cerberos.a39_durable import Pool,assigned_specs,start_server,stop_server,helper,ready_helpers
from scripts.gpqa.solo_gpqa import (SCHEMA,load_questions,render,stable_seed,one_call,summarize)


@dataclass(frozen=True)
class SoloJob:
    question:dict
    slot:int
    payload:dict

    @property
    def namespace(self):return f'gpqa/{self.question["qid"]}/{self.slot}'

    @property
    def identity(self):
        return {'namespace':self.namespace,'payload':self.payload,
                'question_fingerprint':content_hash(self.question)}


def jobs_for(questions,model):
    schema=build_response_format(SCHEMA);schema.pop('_unenforced_server_side',None)
    return [SoloJob(q,k,{'model':model,'messages':[{'role':'user','content':render(q)}],
        'temperature':1.0,'top_p':1.0,'seed':stable_seed('gpqa-solo',131001,q['qid'],k),
        'max_tokens':32768,'response_format':schema,
        'chat_template_kwargs':{'enable_thinking':True},'stream':False})
        for q in questions for k in range(8)]


def audit(cp,jobs):
    expected={j.namespace:j.identity for j in jobs}
    for path in (cp.root/'requests').glob('*/*.json'):
        req=read_checkpoint(path)['request']
        if expected.get(req['namespace'])!=req:raise RuntimeError('Saved GPQA request changed')
        cp.validate_call(req['namespace'],'completion',request=req)
    for p in (cp.root/'responses').glob('*/*.json'):
        if not (cp.root/'requests'/p.relative_to(cp.root/'responses')).exists():raise RuntimeError('Orphan response')
        read_checkpoint(p)
    list(cp.values('calls'))


def run(cp,jobs,pool,publish,invoke=invoke_http):
    audit(cp,jobs)
    results={};lock=threading.Lock()
    def one(j):
        identity=j.identity
        row=cp.load_value(j.namespace,'calls',identity=identity)
        if row is None:
            if cp.validate_call(j.namespace,'completion',request=identity):
                saved=cp.call(j.namespace,'completion',request=identity,invoke=lambda:None,required_seconds=0)
            else:
                with pool.lease() as replica:
                    cp.control.check()
                    def send():
                        cp.save_value(j.namespace,'routes',{'uuid':replica.uuid,'endpoint':replica.endpoint,
                            'sent_unix':time.time()},identity=identity)
                        return invoke(SimpleNamespace(endpoint=replica.endpoint,payload=j.payload),timeout=None)
                    saved=cp.call(j.namespace,'completion',request=identity,invoke=send,required_seconds=0)
            body=json.loads(saved.response.text)
            if body.get('error') or not body.get('choices'):
                raise RuntimeError('Known server error saved; audit required, no resampling')
            client=OpenAICompatibleAPIClient(endpoint='http://127.0.0.1:1/v1/chat/completions')
            class Replay:
                def answer(self,*args):
                    if body['choices'][0].get('finish_reason')=='length':
                        raise ValueError("Completion stopped with finish_reason 'length'")
                    return client._extract_text(body),saved.response.prompt_tokens,saved.response.completion_tokens
            row=one_call(Replay(),j.question,j.payload['seed'],j.slot,[],retries=0)
            # Include known usage even if a length-out is not a valid answer.
            row.update(prompt_tokens=saved.response.prompt_tokens,completion_tokens=saved.response.completion_tokens,
                seconds=round(saved.seconds,1),length_out=body['choices'][0].get('finish_reason')=='length')
            cp.save_value(j.namespace,'calls',row,identity=identity)
        with lock:
            results[(j.question['qid'],j.slot)]=row
            if len(results)%8==0:publish({'stage':'screening','saved_calls':len(results),'planned_calls':len(jobs)})
    def safe(j):
        try:one(j)
        except BaseException:
            cp.control.request_stop('drain_after_stop_or_error');raise
    with ThreadPoolExecutor(max_workers=96) as ex:list(ex.map(safe,jobs))
    return results


def final_summary(questions,results,manifest):
    per,summary=summarize(questions,results,8)
    rows=list(results.values());ok=[r for r in rows if not r['call_failed']]
    summary.update(model=manifest['served_model'],mode='live',attempts=8,seed=131001,
        max_tokens=32768,temperature=1.0,top_p=1.0,enable_thinking=True,
        calls=len(rows),failed_after_retry=sum(r['call_failed'] for r in rows),retried=0,
        unreadable_answers=sum(bool(r.get('unreadable')) for r in rows),
        length_outs=sum(r.get('length_out',False) for r in rows),
        prompt_tokens=sum(r['prompt_tokens'] for r in rows),completion_tokens=sum(r['completion_tokens'] for r in rows),
        mean_completion_tokens=round(sum(r['completion_tokens'] for r in ok)/len(ok)) if ok else None,
        room_by_A37_rule=summary['all']['solo_rate']>=0.40 and
            summary['all']['in_between']+summary['all']['trap']>=50,
        data_sha256=manifest.get('dataset_sha256'),source_host='cerberos')
    return per,summary


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--helper',type=int);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--preflight',action='store_true');a=ap.parse_args();root=a.root.resolve()
    m=json.loads((root/'manifest.json').read_text())
    for name,digest in m['source_sha256'].items():
        if hashlib.sha256((root/'source'/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Source changed')
    data=root/'private/gpqa_diamond.csv'
    if hashlib.sha256(data.read_bytes()).hexdigest()!=m['dataset_sha256']:raise RuntimeError('Dataset changed')
    if a.helper is not None:return helper(root,m,a.helper)
    qs=load_questions(data,131001)
    if len(qs)!=198:raise RuntimeError('Expected 198 official Diamond questions')
    jobs=jobs_for(qs,m['served_model'])
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(m['model_path'],local_files_only=True)
    lengths=[len(tokenizer.apply_chat_template(j.payload['messages'],tokenize=True,
        add_generation_prompt=True,return_dict=False,enable_thinking=True)) for j in jobs[::8]]
    report={'questions':len(qs),'calls':len(jobs),'max_prompt_tokens':max(lengths),
        'max_model_len':65536,'output_budget':32768,'overflows':sum(n+32768>65536 for n in lengths),
        'plan_sha256':content_hash([j.identity for j in jobs]),'dataset_sha256':m['dataset_sha256']}
    if report['overflows']:raise RuntimeError('Context overflow before inference')
    if a.preflight:
        atomic_json(root/'preflight.json',report);print(json.dumps(report));return 0
    if report!=json.loads((root/'preflight.json').read_text()):raise RuntimeError('Preflight changed')
    specs=assigned_specs();status={'source_host':'cerberos','artifact_root':str(root),
        'controller_pid':os.getpid(),'job_id':os.environ['SLURM_JOB_ID'],'planned_calls':1584,
        'transport_timeout_seconds':None,'gpus':specs}
    def publish(change):
        status.update(change,observed_unix=time.time());atomic_json(root/'status.json',status,replace=True)
    processes=[];logs=[]
    try:
        remaining=int(m['deadline_unix']-time.time())
        with CheckpointSession(root/'checkpoints',fingerprint=content_hash(m),phase='solo',seed=131001,
                config=CheckpointConfig(wall_time_seconds=remaining,safety_margin_seconds=7200),resume=a.resume) as cp:
            audit(cp,jobs)
            for s in specs:
                p,l=start_server(root,m,s);processes.append(p);logs.append(l)
            publish({'stage':'loading_models','server_pids':[p.pid for p in processes]})
            end=time.time()+1200
            while True:
                cp.control.check()
                if any(p.poll() is not None for p in processes):raise RuntimeError('Master server exited')
                healthy=True
                for s in specs:
                    try:
                        with urllib.request.urlopen(s['endpoint'].replace('/v1/chat/completions','/health'),timeout=2) as r:
                            healthy=healthy and r.status==200
                    except OSError:healthy=False
                helpers=ready_helpers(root)
                if healthy and helpers is not None:break
                if time.time()>end:raise RuntimeError('Six replicas not ready within startup limit')
                time.sleep(2)
            for slot,h in helpers.items():
                status.setdefault('helper_launches',{})[slot]=h['launch_token']
                specs.append({k:h[k] for k in ('uuid','port','endpoint')})
            if len({s['uuid'] for s in specs})!=6:raise RuntimeError('Six distinct allocated GPUs required')
            publish({'stage':'ready','gpus':specs,'ready_replicas':6,'max_inflight':96})
            results=run(cp,jobs,Pool(specs),publish)
            per,summary=final_summary(qs,results,m);out=root/'source/runs/gpqa/solo_gemma'
            summary.update(artifact_root=str(root),dataset_provenance=m['dataset_provenance'])
            atomic_json(out/'per_question.json',per);atomic_json(out/'summary.json',summary)
            atomic_bytes(out/'calls.jsonl',''.join(json.dumps(results[k])+'\n' for k in sorted(results)).encode())
            cp.completed=True;publish({'stage':'completed','saved_calls':len(results),'unknown_outcomes':0})
    except PauseRequested as e:
        publish({'stage':'paused','reason':str(e)});return 75
    except BaseException as e:
        publish({'stage':'blocked','reason':f'{type(e).__name__}: {e}'});raise
    finally:
        for p in processes:stop_server(p)
        for l in logs:l.close()
        publish({'master_server_released':True})
    return 0


if __name__=='__main__':raise SystemExit(main())
