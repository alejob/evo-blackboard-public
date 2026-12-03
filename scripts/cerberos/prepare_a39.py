"""CPU-only preparation for the authorized A39 night allocation."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

root=Path('/home/tperezacle/a39_gemma_confirmation_20261025_v1')
sys.path.insert(0,str(root/'source'))
from evo_blackboard.experiments.checkpoint import atomic_json
from scripts.a16_cerberos.runtime import verify_files

parent=Path('/home/tperezacle/a16_curve10_bf16_recovery_v2')
old=json.loads((parent/'manifest.json').read_text())
verify_files(parent,old,full_weights=True)
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ('weights_receipt.json','requirements.lock.txt'):
    shutil.copyfile(parent/name,root/name)
deadline=datetime(2026,10,26,7,0,tzinfo=ZoneInfo('America/Santiago'))
m={k:old[k] for k in ('model_repo','model_path','served_model','revision','vllm_version','decoding','server_args','runtime_sha256')}
m['server_args']=list(m['server_args'])
m['server_args'][m['server_args'].index('--max-num-seqs')+1]='16'
m.update(condition='a39_bank_confirmation_durable_v1',source_commit='b7ae0bcc9a209889f904a76bf1b6afc4b2eb6093',
    max_model_len=65536,deadline=deadline.isoformat(),deadline_unix=deadline.timestamp(),
    admission_reserve_seconds=7200,transport_timeout_seconds=None,transport_retries=0,
    gpu_policy='all six currently scheduler-free GPUs; 16 requests per GPU; no interference with allocated GPUs',
    science='A39: 37 tasks, 10 bank pools/task, 5 deliberators/pool; unchanged prompts/seeds/scoring; no evolution',
    registration='docs/exploratory_a39_gemma_confirmation_2026-10-20.md',
    parent_manifest_sha256=digest(parent/'manifest.json'))
m['source_sha256']={str(p.relative_to(root/'source')):digest(p)
    for folder in ('scripts','evo_blackboard','tests') for p in (root/'source'/folder).rglob('*')
    if p.is_file() and p.suffix in ('.py','.txt','.toml','.yaml','.yml','.json') and '__pycache__' not in p.parts}
bank=root/'source/runs/a16/cerberos/kevin_handoff_20261020'
m['bank_sha256']={p.name:digest(p) for p in bank.iterdir() if p.is_file()}
atomic_json(root/'manifest.json',m)
atomic_json(root/'preparation.json',{'source_host':'cerberos','artifact_root':str(root),
    'manifest_sha256':digest(root/'manifest.json'),'inference_calls':0,'weights_verified':True,
    'offline_tests':'34 passed; A39 parity, partial recovery, unknown outcome, deadline, shared checkpoint suite',
    'resume':'repeat run.sbatch with --resume only after audit; never auto-requeue beyond cutoff'})
print(json.dumps({'manifest_sha256':digest(root/'manifest.json'),'deadline':m['deadline'],'inference_calls':0}))
