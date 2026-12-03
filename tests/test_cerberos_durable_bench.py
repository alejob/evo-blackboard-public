"""Synthetic single-GPU benchmark recovery; no server or inference required."""
from dataclasses import asdict
import json
import signal
import time

import pytest

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointError, CheckpointSession, PauseRequested,
    UnknownCallOutcome, content_hash, read_checkpoint,
)
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.cerberos.durable_bench import BenchmarkPlan, audit, run


def request(n):
    return {'ordinal': n, 'namespace': f'bench/{n}', 'payload': {'seed': n,
            'temperature': 1, 'top_p': 1, 'max_tokens': 32768,
            'chat_template_kwargs': {'enable_thinking': True}}}


def response(req):
    time.sleep(0.002)
    return CompletionResponse(json.dumps({'choices': [{'finish_reason': 'stop'}]}), 7, 11, 'provider', {})


def metrics():
    return {'generated_tokens': time.monotonic()*100, 'running': 1, 'waiting': 0, 'kv_usage': 0.2}


def session(path, *, resume=False, fingerprint='fixed'):
    return CheckpointSession(path, fingerprint=fingerprint, phase='bench', seed=136001,
                             config=CheckpointConfig(), resume=resume)


def plan():
    return BenchmarkPlan(levels=(1, 2), warmup_seconds=0.01, window_seconds=0.03, sample_seconds=0.01)


def test_drain_and_completed_resume_never_repeat_inference(tmp_path):
    sent = []
    def invoke(req):
        sent.append(req['ordinal'])
        return response(req)
    with session(tmp_path) as cp:
        result = run(cp, plan(), request, invoke, metrics)
    assert len(sent) == len(set(sent)) == result['known_calls']
    assert result['all_inflight_drained'] and len(result['levels']) == 2
    assert result['completion_tokens'] == 11*len(sent)
    with session(tmp_path, resume=True) as cp:
        again = run(cp, plan(), request, lambda req: pytest.fail('repeated call'), metrics)
    assert again == result


def test_partial_window_keeps_counter_usage_and_remeasures(tmp_path):
    seen = []
    with pytest.raises(PauseRequested):
        with session(tmp_path) as cp:
            def stop(req):
                seen.append(req['ordinal'])
                cp.control._signal(signal.SIGUSR1, None)
                return response(req)
            run(cp, plan(), request, stop, metrics)
    assert seen
    old = max(seen)
    with session(tmp_path, resume=True) as cp:
        def invoke(req):
            assert req['ordinal'] > old
            seen.append(req['ordinal'])
            return response(req)
        result = run(cp, plan(), request, invoke, metrics)
    assert len(seen) == len(set(seen)) == result['known_calls']
    assert result['completion_tokens'] == 11*len(seen)


def test_completed_window_survives_interruption(tmp_path):
    with pytest.raises(PauseRequested):
        with session(tmp_path) as cp:
            def publish(row):
                if row['stage'] == 'window_completed':
                    cp.control.request_stop('synthetic_stop')
            run(cp, plan(), request, response, metrics, publish=publish)
    with session(tmp_path, resume=True) as cp:
        old = cp.load_value('1', 'windows', identity=asdict(plan()))
        result = run(cp, plan(), request, response, metrics)
    assert result['levels'][0] == old


def test_unknown_and_changed_requests_block_before_any_call(tmp_path):
    with pytest.raises(UnknownCallOutcome):
        with session(tmp_path) as cp:
            def lost(req):
                raise ConnectionError('synthetic loss')
            run(cp, plan(), request, lost, metrics)
    with session(tmp_path, resume=True) as cp:
        with pytest.raises(UnknownCallOutcome):
            audit(cp, request)
        with pytest.raises(CheckpointError):
            audit(cp, lambda n: {**request(n), 'payload': {'seed': 99}})


def test_duplicate_writer_and_corruption_block(tmp_path):
    with session(tmp_path) as cp:
        with pytest.raises(CheckpointError):
            with session(tmp_path, resume=True):
                pass
        cp.call('bench/1', 'completion', request=request(1), invoke=lambda: response(request(1)), required_seconds=0)
    path = next((tmp_path/'responses').glob('*/*.json'))
    envelope = json.loads(path.read_text());envelope['checksum'] = 'corrupt';path.write_text(json.dumps(envelope))
    with session(tmp_path, resume=True) as cp:
        with pytest.raises(CheckpointError):
            audit(cp, request)
