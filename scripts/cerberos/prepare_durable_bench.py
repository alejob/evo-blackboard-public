"""CPU-only registration of the authorized one-GPU benchmark; no model calls."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', required=True, type=Path)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--overlay', required=True, type=Path)
    args = parser.parse_args()
    parent, root = args.parent.resolve(), args.root.resolve()
    if root.exists() or root == parent:
        raise RuntimeError('Benchmark requires a fresh independent root')
    sys.path.insert(0, str(parent/'source'))
    from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
    from evo_blackboard.experiments.checkpoint import atomic_json, content_hash
    from scripts.a16_cerberos.runtime import sha256, verify_files
    old = json.loads((parent/'manifest.json').read_text())
    verify_files(parent, old, full_weights=False)
    root.mkdir()
    for name in ('logs', 'metrics'):
        (root/name).mkdir()
    for name in old['source_sha256']:
        target = root/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent/'source'/name, target)
    (root/'.venv').symlink_to((parent/'.venv').resolve(), target_is_directory=True)
    for name in set(old['runtime_sha256']) | {'requirements.lock.txt', 'weights_receipt.json'}:
        target = root/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent/name, target)
    manifest = {k: deepcopy(old[k]) for k in ('revision', 'model_path', 'served_model', 'server_args',
        'max_model_len', 'replicas', 'source_sha256', 'runtime_sha256')}
    for name in ('bench.py', 'vllm_metrics.py', 'durable_bench.py', 'run_durable_bench.py', 'prepare_durable_bench.py'):
        target = root/'source/scripts/cerberos'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.overlay/name, target)
        manifest['source_sha256'][str(target.relative_to(root/'source'))] = sha256(target)
    manifest['server_args'][manifest['server_args'].index('--max-num-seqs')+1] = '64'
    manifest.update(condition='gemma31b_single_gpu_concurrency_durable_v1_20261019',
        benchmark_port=18410, benchmark={'seed':136001,'levels':[8,16,32,64],
        'warmup_seconds':120,'window_seconds':480,'sample_seconds':15},
        checkpoint={'wall_time_seconds':172800,'safety_margin_seconds':7200},
        transport_timeout_seconds=None, transport_retries=0,
        scientific_scope='hardware throughput; separate serving condition; no quality/evolution claims',
        parent_artifact_root=str(parent), parent_manifest_sha256=sha256(parent/'manifest.json'))
    ids=json.loads((root/'source/scripts/a16/screen_pool.json').read_text())['arc1']
    tasks={t.problem_id:t for t in load_arc_tasks('evaluation',data_root=root/'source/data/arc_agi_1')}
    if len(ids)!=40 or len(set(ids))!=40:
        raise RuntimeError('Expected the registered 40-task screen')
    manifest['task_fingerprints']={i:content_hash(tasks[i].model_dump()) for i in ids}
    manifest['scientific_registration']={k:manifest[k] for k in ('condition','revision','served_model',
        'server_args','max_model_len','benchmark','task_fingerprints','source_sha256','transport_retries')}
    atomic_json(root/'manifest.json',manifest)
    verify_files(root,manifest,full_weights=False)
    batch='''#!/bin/bash
#SBATCH --partition=cerberos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@7200
#SBATCH --open-mode=append
#SBATCH --job-name=gemma31b_gpu_bench
#SBATCH --output=ROOT/logs/job_%j.log
set -euo pipefail
cd ROOT/source
exec ROOT/.venv/bin/python ROOT/source/scripts/cerberos/run_durable_bench.py --root ROOT --execute
'''.replace('ROOT',str(root))
    (root/'run.sbatch').write_text(batch)
    atomic_json(root/'preparation.json',{'source_host':'cerberos','artifact_root':str(root),
        'manifest_sha256':sha256(root/'manifest.json'),'inference_calls':0,'frozen_tasks':40,
        'measurement_seconds':2400,'resume_command':f'{root}/.venv/bin/python {root}/source/scripts/cerberos/run_durable_bench.py --root {root} --execute --resume'})
    print(json.dumps({'artifact_root':str(root),'inference_calls':0,'ready_for_offline_tests':True}))


if __name__=='__main__':
    main()
