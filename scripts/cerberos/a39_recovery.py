"""CPU-only audited A39 recovery; known bytes stay exact, lost calls stay visible."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from evo_blackboard.experiments.checkpoint import (CheckpointSession,atomic_bytes,atomic_json,
    content_hash,read_checkpoint)
from evo_blackboard.genomes.checkpoint import CheckpointConfig


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(16*1024*1024),b''):h.update(data)
    return h.hexdigest()


def inspect_calls(cp_root:Path,expected_missing:set[str]):
    known,missing=[],[]
    requests={str(p.relative_to(cp_root/'requests')):p for p in (cp_root/'requests').glob('*/*.json')}
    responses={str(p.relative_to(cp_root/'responses')):p for p in (cp_root/'responses').glob('*/*.json')}
    if not set(responses)<=set(requests):raise RuntimeError('orphan response')
    for relative,p in sorted(requests.items()):
        req=read_checkpoint(p)
        if req['request_hash']!=content_hash(req['request']):raise RuntimeError('request hash changed')
        item={'relative':relative,'namespace':req['request']['namespace'],
              'request_hash':req['request_hash'],'request_file_sha256':sha(p)}
        if relative in responses:
            response=read_checkpoint(responses[relative])
            if response['request_hash']!=req['request_hash']:raise RuntimeError('response identity changed')
            item['response_file_sha256']=sha(responses[relative]);known.append(item)
        else:
            err=cp_root/'request_errors'/relative
            error=read_checkpoint(err)
            if error['request_hash']!=req['request_hash'] or error['error_type']!='TimeoutError':
                raise RuntimeError('unknown outcome differs from audited timeout')
            item.update(error_type=error['error_type'],error_file_sha256=sha(err),
                        original_usage=None,outcome='unrecoverable: socket timeout and owned servers released')
            missing.append(item)
    if {v['request_hash'] for v in missing}!=expected_missing:raise RuntimeError('audited missing set changed')
    for kind in ('calls','routes'):
        for p in (cp_root/kind).glob('*/*.json'):read_checkpoint(p)
    return {'known':known,'missing':missing}


def import_confirmed(parent:Path,cp,audit):
    by_namespace={v['namespace']:v for v in audit['known']}
    for item in audit['known']:
        for kind,key in (('requests','request_file_sha256'),('responses','response_file_sha256')):
            source=parent/kind/item['relative']
            if sha(source)!=item[key]:raise RuntimeError('parent changed during import')
            atomic_bytes(cp.root/kind/item['relative'],source.read_bytes())
        req=read_checkpoint(parent/'requests'/item['relative'])['request']
        cp.validate_call(item['namespace'],'completion',request=req)
        cp.save_value(item['namespace'],'origins',{'kind':'inherited_exact','parent_checkpoint':str(parent),**item},identity=req)
    for kind in ('calls','routes'):
        for p in (parent/kind).glob('*/*.json'):
            value=read_checkpoint(p)
            if value['namespace'] in by_namespace:
                req=read_checkpoint(parent/'requests'/by_namespace[value['namespace']]['relative'])['request']
                if value['identity']!=content_hash(req):raise RuntimeError('derived value changed')
                atomic_bytes(cp.root/kind/p.relative_to(parent/kind),p.read_bytes())
    for item in audit['missing']:
        req=read_checkpoint(parent/'requests'/item['relative'])['request']
        cp.save_value(item['namespace'],'replacement_authorizations',{
            'kind':'new_attempt_not_recovered_response','user_authorized_relaunch':True,**item},identity=req)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--adapter',type=Path,required=True)
    ap.add_argument('--expected-missing-hashes',nargs=3,required=True)
    args=ap.parse_args();parent=args.parent.resolve();root=args.root.resolve()
    if root.exists() or root==parent:raise RuntimeError('Recovery requires a fresh independent root')
    state=json.loads((parent/'status.json').read_text())
    if state.get('stage')!='blocked' or state.get('master_server_released') is not True:
        raise RuntimeError('Parent is not stopped and released')
    if len(list((parent/'helpers').glob('*_released.json')))!=5:raise RuntimeError('Helper release evidence missing')
    old=json.loads((parent/'manifest.json').read_text())
    for name,digest in old['source_sha256'].items():
        if sha(parent/'source'/name)!=digest:raise RuntimeError('Historical source changed')
    for name,digest in old['bank_sha256'].items():
        if sha(parent/'source/runs/a16/cerberos/kevin_handoff_20261020'/name)!=digest:
            raise RuntimeError('Original bank changed')
    with (parent/'checkpoints/writer.lock').open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        audit=inspect_calls(parent/'checkpoints',set(args.expected_missing_hashes))
        if len(audit['known'])!=895 or len(audit['missing'])!=3:raise RuntimeError('Unexpected recovery counts')
        snapshot={str(p.relative_to(parent/'checkpoints')):sha(p) for p in (parent/'checkpoints').rglob('*.json')}
        audit.update(parent_root=str(parent),parent_manifest_sha256=sha(parent/'manifest.json'),
            parent_snapshot_sha256=content_hash(snapshot),inherited_responses=895,original_unknown_attempts=3,
            original_unknown_completion_token_upper_bound=3*32768,original_unknown_usage=None,
            authorization='2026-10-26: user requested relaunch with 6 GPUs after the 3 unknown outcomes were reported',
            analysis_policy='Retain 895 exact responses. Three missing outputs are not recovered; new attempts retain same requests/seeds and explicit replacement provenance. Original unknown usage is separate from measured usage.')
        root.mkdir();(root/'logs').mkdir()
        shutil.copytree(parent/'source',root/'source',symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
        shutil.copyfile(args.adapter,root/'source/scripts/cerberos/a39_durable.py')
        shutil.copyfile(Path(__file__),root/'source/scripts/cerberos/a39_recovery.py')
        (root/'.venv').symlink_to((parent/'.venv').resolve(),target_is_directory=True)
        for name in ('weights_receipt.json','requirements.lock.txt'):
            shutil.copyfile(parent/name,root/name)
        m=deepcopy(old)
        deadline=datetime.now().astimezone()+timedelta(hours=48)
        m.update(condition='a39_bank_confirmation_timeout_recovery_20261026_v1',
            transport_timeout_seconds=None,deadline=deadline.isoformat(),deadline_unix=deadline.timestamp(),
            recovery=audit)
        m['source_sha256']['scripts/cerberos/a39_durable.py']=sha(root/'source/scripts/cerberos/a39_durable.py')
        m['source_sha256']['scripts/cerberos/a39_recovery.py']=sha(root/'source/scripts/cerberos/a39_recovery.py')
        atomic_json(root/'manifest.json',m)
        atomic_json(root/'interruption_audit.json',audit)
        shutil.copyfile(parent/'preflight.json',root/'preflight.json')
        # Original allocation metadata and raw response envelopes remain exact.
        for p in (parent/'checkpoints/allocations').glob('*.json'):
            atomic_bytes(root/'checkpoints/allocations'/p.name,p.read_bytes())
        with CheckpointSession(root/'checkpoints',fingerprint=content_hash(m),phase='confirm',seed=139001,
                config=CheckpointConfig(),handle_signals=False) as cp:
            import_confirmed(parent/'checkpoints',cp,audit)
            cp.save_progress(stage='recovery_prepared',inherited_responses=895,
                             original_unknown_attempts=3,remaining_calls=1850-895)
        if snapshot!={str(p.relative_to(parent/'checkpoints')):sha(p) for p in (parent/'checkpoints').rglob('*.json')}:
            raise RuntimeError('Original checkpoints changed')
        batch='''#!/bin/bash
#SBATCH --partition=cerberos
#SBATCH --nodelist=cerberos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@7200
#SBATCH --job-name=a39_recovery
#SBATCH --no-requeue
#SBATCH --output=@ROOT@/logs/job_%j.log
set -euo pipefail
ROOT=@ROOT@
cd "$ROOT/source"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$ROOT/.venv/bin:$PATH"
exec "$ROOT/.venv/bin/python" scripts/cerberos/a39_durable.py --root "$ROOT" --resume "$@"
'''.replace('@ROOT@',str(root))
        (root/'run.sbatch').write_text(batch)
        atomic_json(root/'recovery_ready.json',{'source_host':'cerberos','artifact_root':str(root),
            'manifest_sha256':sha(root/'manifest.json'),'inherited_responses':895,'remaining_calls':955,
            'original_unknown_attempts':3,'transport_timeout_seconds':None,'parent_unchanged':True,
            'inference_calls':0,'deadline':m['deadline']})
        print((root/'recovery_ready.json').read_text())


if __name__=='__main__':main()
