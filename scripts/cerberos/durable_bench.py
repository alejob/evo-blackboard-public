"""Durable, draining counterpart of Kevin's continuous-load GPU benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import threading
import time
from typing import Callable

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.experiments.checkpoint import (
    CheckpointError, CheckpointSession, PauseRequested, content_hash, read_checkpoint,
)
from scripts.cerberos.bench import advice, quantile


@dataclass(frozen=True)
class BenchmarkPlan:
    seed: int = 136001
    levels: tuple[int, ...] = (8, 16, 32, 64)
    warmup_seconds: float = 120
    window_seconds: float = 480
    sample_seconds: float = 15

    def __post_init__(self) -> None:
        if not self.levels or tuple(sorted(set(self.levels))) != self.levels or self.levels[0] < 1:
            raise ValueError("Levels must be positive, unique and increasing")
        if min(self.warmup_seconds, self.window_seconds, self.sample_seconds) <= 0:
            raise ValueError("Timing intervals must be positive")


def audit(session: CheckpointSession, request_for: Callable[[int], dict]) -> None:
    """All past calls must match their frozen payload before any fresh dispatch."""
    for path in (session.root / 'requests').glob('*/*.json'):
        intent = read_checkpoint(path)
        original = intent['request']
        expected = request_for(original['ordinal'])
        if original != expected:
            raise CheckpointError('Saved benchmark request changed')
        session.validate_call(original['namespace'], 'completion', request=expected)
    for path in (session.root / 'responses').glob('*/*.json'):
        if not (session.root / 'requests' / path.relative_to(session.root / 'responses')).exists():
            raise CheckpointError('Orphan benchmark response')
        read_checkpoint(path)
    list(session.values('calls'))
    list(session.values('windows'))


def run(session: CheckpointSession, plan: BenchmarkPlan, request_for: Callable[[int], dict],
        invoke: Callable[[dict], CompletionResponse], metrics: Callable[[], dict | None],
        *, publish: Callable[[dict], None] = lambda value: None) -> dict:
    """A restart preserves all calls but remeasures any incomplete timing window."""
    audit(session, request_for)
    result = session.load_value('summary', 'summaries', identity=plan.__dict__)
    if result is not None:
        session.completed = True
        return result
    condition = threading.Condition()
    stop = threading.Event()
    errors: list[BaseException] = []
    finished: list[dict] = []
    active = 0
    ordinal = session.progress.get('next_ordinal', 1)
    level = 0
    threads: list[threading.Thread] = []

    def worker() -> None:
        nonlocal active, ordinal
        while not stop.is_set():
            with condition:
                if stop.is_set():
                    return
                try:
                    session.control.check()
                except PauseRequested:
                    stop.set()
                    condition.notify_all()
                    return
                n = ordinal
                ordinal += 1
                # Persist reservation before intent; a gap is unsent, never reused.
                session.save_progress(next_ordinal=ordinal)
                dispatched_level = level
                active += 1
            try:
                request = request_for(n)
                started = time.time()
                saved = session.call(request['namespace'], 'completion', request=request,
                                     invoke=lambda: invoke(request), required_seconds=0)
                if saved.replayed:
                    raise CheckpointError('Historical response must not enter a fresh timing window')
                body = json.loads(saved.response.text)
                choices = body.get('choices') or []
                row = {'ordinal': n, 'level_at_dispatch': dispatched_level, 'start': started,
                       'end': time.time(), 'seconds': saved.seconds,
                       'ok': bool(choices) and not body.get('error'),
                       'length_out': bool(choices) and choices[0].get('finish_reason') == 'length',
                       'prompt_tokens': saved.response.prompt_tokens or 0,
                       'tokens': saved.response.completion_tokens or 0}
                session.save_value(request['namespace'], 'calls', row, identity=request)
                with condition:
                    finished.append(row)
            except BaseException as exc:
                with condition:
                    errors.append(exc)
                    stop.set()
                    condition.notify_all()
            finally:
                with condition:
                    active -= 1
                    condition.notify_all()

    def check() -> None:
        with condition:
            if errors:
                raise errors[0]
        session.control.check()

    def wait(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            check()
            stop.wait(min(0.1, max(0, end - time.monotonic())))

    results = []
    try:
        for target in plan.levels:
            record = session.load_value(str(target), 'windows', identity=plan.__dict__)
            if record is not None:
                results.append(record)
                continue
            check()
            level = target
            session.save_progress(stage='warmup', client_level=level,
                                  incomplete_window_policy='remeasure_with_fresh_calls; retain_prior_usage')
            while len(threads) < target:
                thread = threading.Thread(target=worker)
                threads.append(thread)
                thread.start()
            publish({'stage': 'warmup', 'client_level': level, 'active_requests': active})
            wait(plan.warmup_seconds)
            start = time.time()
            m0 = metrics()
            if m0 is None or 'generated_tokens' not in m0:
                raise CheckpointError('Server generation counter unavailable')
            session.save_progress(stage='measuring', client_level=level)
            samples = []
            end = time.monotonic() + plan.window_seconds
            while time.monotonic() < end:
                wait(min(plan.sample_seconds, max(0.001, end - time.monotonic())))
                sample = metrics()
                if sample is not None:
                    samples.append({'unix_seconds': time.time(), **sample})
                session.save_progress(client_level=level, saved_calls=len(finished), active_requests=active)
                publish({'stage': 'measuring', 'client_level': level,
                         'active_requests': active, 'saved_calls_this_allocation': len(finished)})
            finish = time.time()
            m1 = metrics()
            if m1 is None or m1.get('generated_tokens', -1) < m0['generated_tokens']:
                raise CheckpointError('Server generation counter lost or reset')
            with condition:
                done = [r for r in finished if start <= r['end'] <= finish]
            good = [r for r in done if r['ok']]
            latencies = [r['seconds'] for r in good]
            record = {'in_flight': level, 'window_seconds': finish-start,
                      'window_start_unix': start, 'window_end_unix': finish,
                      'answers_finished': len(good), 'calls_failed': len(done)-len(good),
                      'tokens_per_second': (m1['generated_tokens']-m0['generated_tokens'])/(finish-start),
                      'tokens_per_second_from_answers': sum(r['tokens'] for r in good)/(finish-start),
                      'mean_tokens_per_answer': statistics.mean(r['tokens'] for r in good) if good else None,
                      'seconds_per_answer_p90': quantile(latencies, 0.9),
                      'seconds_per_answer_median': quantile(latencies, 0.5),
                      'servers_running_mean': statistics.mean(s.get('running', 0) for s in samples) if samples else None,
                      'servers_waiting_mean': statistics.mean(s.get('waiting', 0) for s in samples) if samples else 0,
                      'kv_cache_usage_max': max((s.get('kv_usage', 0) for s in samples), default=0),
                      'metrics_samples': samples, 'counter_start': m0, 'counter_end': m1}
            session.save_value(str(level), 'windows', record, identity=plan.__dict__)
            results.append(record)
            publish({'stage': 'window_completed', 'client_level': level, 'result': record})
    finally:
        stop.set()
        session.save_progress(stage='draining', active_requests=active)
        publish({'stage': 'draining', 'active_requests': active})
        for thread in threads:
            thread.join()
    check()
    rows = list(session.values('calls'))
    # A response persisted immediately before interruption may lack its derived row.
    # Account all known usage from authoritative response envelopes, not derived rows.
    responses = [read_checkpoint(p)['response'] for p in (session.root/'responses').glob('*/*.json')]
    result = {'levels': results, 'advice': advice(results, 900.0),
              'known_calls': len(responses), 'scored_telemetry_rows': len(rows),
              'prompt_tokens': sum(r.get('prompt_tokens') or 0 for r in responses),
              'completion_tokens': sum(r.get('completion_tokens') or 0 for r in responses),
              'all_inflight_drained': True,
              'latency_scope': 'answers finishing inside measurement windows; right-censored until drain',
              'unknown_outcomes': 0}
    session.save_value('summary', 'summaries', result, identity=plan.__dict__)
    session.save_progress(stage='published', summary=result)
    session.completed = True
    return result
