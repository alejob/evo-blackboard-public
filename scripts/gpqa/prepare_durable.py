"""CPU-only registration/preparation of the user-authorized Gemma GPQA screen."""
import argparse
from datetime import datetime,timedelta
import hashlib
import json
from pathlib import Path
import shutil
import sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--overlay',type=Path,required=True);ap.add_argument('--provenance',type=Path,required=True)
    a=ap.parse_args();parent=a.parent.resolve();root=a.root.resolve()
    # GPQA imports this dependency: never inherit a prior helper protocol.
    shared_helper=a.overlay/'a39_durable.py'
    if not shared_helper.is_file():raise RuntimeError('Overlay requires matching a39_durable.py shared helper')
    sys.path.insert(0,str(parent/'source'))
    from scripts.a16_cerberos.runtime import sha256,verify_files
    from evo_blackboard.experiments.checkpoint import atomic_json
    from scripts.gpqa.solo_gpqa import load_questions
    if root.exists():raise RuntimeError('Fresh GPQA root required')
    old=json.loads((parent/'manifest.json').read_text());verify_files(parent,old,full_weights=True)
    provenance=json.loads(a.provenance.read_text());actual=sha256(a.data)
    if actual!=provenance['sha256'] or actual!='41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305':
        raise RuntimeError('Not the verified official Diamond CSV')
    questions=load_questions(a.data,131001)
    if len(questions)!=198:raise RuntimeError('Expected all 198 questions')
    root.mkdir(mode=0o700);(root/'private').mkdir(mode=0o700);(root/'logs').mkdir(mode=0o700)
    shutil.copytree(parent/'source',root/'source',symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__','.pytest_cache'))
    for name in ('durable_solo.py','prepare_durable.py'):
        shutil.copyfile(a.overlay/name,root/'source/scripts/gpqa'/name)
    shutil.copyfile(shared_helper,root/'source/scripts/cerberos/a39_durable.py')
    shutil.copyfile(a.data,root/'private/gpqa_diamond.csv');(root/'private/gpqa_diamond.csv').chmod(0o600)
    (root/'.venv').symlink_to((parent/'.venv').resolve(),target_is_directory=True)
    for name in ('weights_receipt.json','requirements.lock.txt'):shutil.copyfile(parent/name,root/name)
    m={k:old[k] for k in ('model_repo','model_path','served_model','revision','vllm_version',
                         'server_args','max_model_len','decoding','runtime_sha256')}
    deadline=datetime.now().astimezone()+timedelta(hours=48)
    m.update(condition='gemma31b_gpqa_solo_bf16_durable_20261026_v1',
        dataset_sha256=actual,dataset_provenance=provenance,attempts=8,seed=131001,planned_calls=1584,
        transport_timeout_seconds=None,transport_retries=0,
        deadline=deadline.isoformat(),deadline_unix=deadline.timestamp(),admission_reserve_seconds=7200,
        scientific_protocol='docs/gpqa_solo_step.md and scripts/gpqa/solo_gpqa.py; no board/evolution calls',
        local_extra_body={'reasoning':None,'chat_template_kwargs':{'enable_thinking':True},'stream':False},
        output_policy='Never publish question/option text or raw thinking. Private CSV and checkpoints remain on Cerberos.',
        failure_policy='Unknown outcomes block resume; no silent retries. Known length-outs retain usage and count as failed answers.',
        comparison_criterion={'origin':'A37 solo screen rule','solo_rate_at_least':0.40,'in_between_plus_trap_at_least':50},
        parent_runtime_manifest_sha256=sha256(parent/'manifest.json'))
    m['source_sha256']={name:sha256(root/'source'/name) for name in old['source_sha256']}
    for name in ('durable_solo.py','prepare_durable.py'):
        key='scripts/gpqa/'+name;m['source_sha256'][key]=sha256(root/'source'/key)
    key='scripts/cerberos/a39_durable.py';m['source_sha256'][key]=sha256(root/'source'/key)
    atomic_json(root/'manifest.json',m)
    atomic_json(root/'registration.json',{'source_host':'cerberos','artifact_root':str(root),
        'manifest_sha256':sha256(root/'manifest.json'),'dataset_sha256':actual,'dataset_revision':provenance['revision'],
        'questions':198,'attempts':8,'calls':1584,'seed':131001,'temperature':1.0,'top_p':1.0,
        'thinking':True,'output_tokens':32768,'context':65536,'gpu_count':6,'per_gpu_concurrency':16,
        'inference_calls':0,'registered_before_inference':True,
        'endpoints':'GPQA solo accuracy/plurality; reliable >=7 of 8; trap >=6 on the same wrong option; rest in between',
        'room_rule':m['comparison_criterion'],'transport_timeout_seconds':None,'wall_deadline':m['deadline']})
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
#SBATCH --job-name=gpqa_gemma_solo
#SBATCH --no-requeue
#SBATCH --output=@ROOT@/logs/job_%j.log
set -euo pipefail
umask 077
ROOT=@ROOT@
cd "$ROOT/source"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$ROOT/.venv/bin:$PATH"
exec "$ROOT/.venv/bin/python" scripts/gpqa/durable_solo.py --root "$ROOT" "$@"
'''.replace('@ROOT@',str(root))
    (root/'run.sbatch').write_text(batch)
    print((root/'registration.json').read_text())


if __name__=='__main__':main()
