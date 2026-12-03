"""Run one separately registered, checkpointed throughput study inside Slurm."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import getpass
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.experiments.checkpoint import (
    CheckpointSession, PauseRequested, atomic_json, content_hash,
)
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos.context import ContextGuard
from scripts.a16_cerberos.curve import Call
from scripts.a16_cerberos.runtime import reserve_ports, server_command, verify_files
from scripts.a16_cerberos.screen import Job, invoke_http
from scripts.cerberos import vllm_metrics
from scripts.cerberos.durable_bench import BenchmarkPlan, audit, run
from scripts.group_structure_evolution import stable_seed


def stop_owned_server(process: subprocess.Popen | None) -> None:
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    plan = BenchmarkPlan(**{**manifest['benchmark'], 'levels': tuple(manifest['benchmark']['levels'])})
    if not args.execute:
        print(json.dumps({'artifact_root': str(root), 'benchmark': asdict(plan), 'inference_calls': 0}))
        return 0
    job_id = os.environ.get('SLURM_JOB_ID', '')
    allocation = subprocess.check_output(['scontrol', 'show', 'job', job_id, '-o'], text=True, timeout=5)
    fields = dict(re.findall(r'(\w+)=([^\s]*)', allocation))
    if (fields.get('JobState') != 'RUNNING' or fields.get('NodeList') != 'cerberos'
            or fields.get('UserId', '').split('(')[0] != getpass.getuser()
            or not re.search(r'(?:^|,)gres/gpu=1(?:,|$)', fields.get('AllocTRES', ''))):
        raise RuntimeError('Requires one owned, running Cerberos GPU allocation')
    assigned = os.environ.get('SLURM_JOB_GPUS', '')
    if not assigned.isdigit():
        raise RuntimeError('One explicit allocated physical GPU index is required')
    spec = next(r for r in manifest['replicas'] if r['index_at_preparation'] == int(assigned))
    verify_files(root, manifest, full_weights=True)
    ids = json.loads((root/'source/scripts/a16/screen_pool.json').read_text())['arc1']
    tasks_by_id = {t.problem_id: t for t in load_arc_tasks('evaluation', data_root=root/'source/data/arc_agi_1')}
    tasks = [tasks_by_id[i] for i in ids]
    if {t.problem_id: content_hash(t.model_dump()) for t in tasks} != manifest['task_fingerprints']:
        raise RuntimeError('Benchmark task fingerprints changed')
    from evo_blackboard.experiments.group_structure import render_proposer_prompt, proposer_schema
    def make_call(n: int) -> Call:
        task = tasks[n % len(tasks)]
        return Call(task, 'arc1', 'bench', 0, n, stable_seed('cerberos-bench', plan.seed, n),
                    render_proposer_prompt(task), proposer_schema(task))
    def request_for(n: int) -> dict:
        call = make_call(n)
        return {'ordinal': n, 'namespace': f'bench/{n}', 'payload': call.payload(manifest['served_model']),
                'task_fingerprint': content_hash(call.task.model_dump()), 'problem_id': call.task.problem_id}
    endpoint = f"http://127.0.0.1:{manifest['benchmark_port']}/v1/chat/completions"
    status = {'source_host': socket.gethostname(), 'artifact_root': str(root), 'job_id': job_id,
              'controller_pid': os.getpid(),
              'gpu_uuid': spec['uuid'], 'gpu_index': int(assigned), 'benchmark_port': manifest['benchmark_port']}
    def publish(change):
        status.update(change, observed_unix=time.time())
        atomic_json(root/'status.json', status, replace=True)
    process = None
    log = None
    try:
        with CheckpointSession(root/'checkpoints', fingerprint=content_hash(manifest['scientific_registration']),
                phase='bench', seed=plan.seed, config=CheckpointConfig(**manifest['checkpoint']),
                resume=args.resume) as cp:
            audit(cp, request_for)
            if cp.load_value('summary', 'summaries', identity=asdict(plan)) is not None:
                result = run(cp, plan, request_for, lambda req: None, lambda: None)
            else:
                gpu_info = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'], text=True)
                values = next(line.split(',') for line in gpu_info.splitlines() if line.startswith(spec['uuid']))
                if int(values[1]) > 100 or int(values[2]) != 0:
                    publish({'stage': 'blocked_gpu_occupied', 'observed_memory_mib': int(values[1]),
                             'observed_utilization': int(values[2]), 'inference_calls': 0})
                    return 78
                from transformers import AutoTokenizer
                guard = ContextGuard(AutoTokenizer.from_pretrained(manifest['model_path'], local_files_only=True),
                                     manifest['max_model_len'])
                # Tokenize the exact request template before any server or request intent.
                preflight = guard.check([make_call(n) for n in range(1, len(tasks)+1)], manifest['served_model'])
                cp.save_progress(context_preflight=preflight)
                if preflight['overflows']:
                    raise RuntimeError('Screen request exceeds the registered full context/output allowance')
                ports = reserve_ports([manifest['benchmark_port']])
                for sock in ports:
                    sock.close()
                publish({'stage': 'loading_model'})
                log = (root/'logs'/f'server_{job_id}_{time.time_ns()}.log').open('x')
                env = os.environ | {'CUDA_VISIBLE_DEVICES': spec['uuid'], 'OMP_NUM_THREADS': '8',
                    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_NO_USAGE_STATS': '1',
                    'PATH': str(root/'.venv/bin')+os.pathsep+os.environ.get('PATH', '')}
                process = subprocess.Popen(server_command(root, manifest, manifest['benchmark_port']),
                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                publish({'stage': 'loading_model', 'server_pid': process.pid, 'server_log': log.name})
                while True:
                    cp.control.check()
                    if process.poll() is not None:
                        raise RuntimeError('Owned benchmark server exited during startup')
                    try:
                        with urllib.request.urlopen(endpoint.replace('/v1/chat/completions', '/health'), timeout=3) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        pass
                    time.sleep(1)
                def invoke(request):
                    task = tasks_by_id[request['problem_id']]
                    return invoke_http(Job(task, request['ordinal'], endpoint, request['payload']), timeout=None)
                result = run(cp, plan, request_for, invoke, lambda: vllm_metrics.scrape(endpoint), publish=publish)
            atomic_json(root/'bench.json', {'source_host': socket.gethostname(), 'artifact_root': str(root),
                'benchmark': asdict(plan), 'worker_condition': manifest['condition'], **result}, replace=True)
            publish({'stage': 'completed', 'known_calls': result['known_calls'], 'advice': result['advice']})
    except PauseRequested as exc:
        publish({'stage': 'paused', 'reason': str(exc), 'resume': '--execute --resume'})
        return 75
    except BaseException as exc:
        publish({'stage': 'blocked', 'reason': type(exc).__name__, 'detail': str(exc)})
        raise
    finally:
        stop_owned_server(process)
        if log:
            log.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
