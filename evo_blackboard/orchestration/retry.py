from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from evo_blackboard.agents.local_model import FixedWorker
from evo_blackboard.genomes.contracts import SolverReport
from evo_blackboard.orchestration.concurrency import RequestConcurrencyLimiter


RETRY_POLICY_VERSION = "bounded_worker_call_retry_v1"


@dataclass(frozen=True)
class WorkerCallAttemptFailure:
    attempt: int
    error: Exception
    duration_ms: float
    queue_wait_ms: float
    call_started_at: float
    call_finished_at: float
    backoff_ms: float


@dataclass(frozen=True)
class WorkerCallOutcome:
    report: SolverReport | None
    error: Exception | None
    duration_ms: float
    queue_wait_ms: float
    call_started_at: float
    call_finished_at: float
    attempt_count: int
    failed_attempts: tuple[WorkerCallAttemptFailure, ...]


def invoke_worker_call(
    worker: FixedWorker,
    *,
    node_id: str,
    prompt: str,
    max_completion_tokens: int | None,
    request_limiter: RequestConcurrencyLimiter,
    response_format: str | dict[str, Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    sleeper: Callable[[float], None] = time.sleep,
) -> WorkerCallOutcome:
    """Invoke one logical worker call with a frozen, auditable retry policy."""

    max_attempts = worker.manifest.max_call_attempts
    backoff_seconds = worker.manifest.retry_backoff_seconds
    failures: list[WorkerCallAttemptFailure] = []
    total_duration_ms = 0.0
    total_queue_wait_ms = 0.0
    first_started_at: float | None = None
    last_finished_at = 0.0

    for attempt in range(1, max_attempts + 1):
        queue_wait_ms = 0.0
        call_started_at = 0.0
        try:
            with request_limiter.slot() as queue_wait_ms:
                call_started_at = clock()
                if first_started_at is None:
                    first_started_at = call_started_at
                report = worker.complete(
                    node_id,
                    prompt,
                    max_completion_tokens=max_completion_tokens,
                    response_format=response_format,
                )
        except Exception as exc:
            call_finished_at = clock()
            if call_started_at == 0.0:
                call_started_at = call_finished_at
            last_finished_at = call_finished_at
            duration_ms = (call_finished_at - call_started_at) * 1000.0
            total_duration_ms += duration_ms
            total_queue_wait_ms += queue_wait_ms
            retrying = attempt < max_attempts
            backoff_ms = (
                backoff_seconds * (2 ** (attempt - 1)) * 1000.0
                if retrying
                else 0.0
            )
            failures.append(
                WorkerCallAttemptFailure(
                    attempt=attempt,
                    error=exc,
                    duration_ms=duration_ms,
                    queue_wait_ms=queue_wait_ms,
                    call_started_at=call_started_at,
                    call_finished_at=call_finished_at,
                    backoff_ms=backoff_ms,
                )
            )
            if retrying:
                if backoff_ms:
                    sleeper(backoff_ms / 1000.0)
                continue
            return WorkerCallOutcome(
                report=None,
                error=exc,
                duration_ms=total_duration_ms,
                queue_wait_ms=total_queue_wait_ms,
                call_started_at=first_started_at or call_started_at,
                call_finished_at=last_finished_at,
                attempt_count=attempt,
                failed_attempts=tuple(failures),
            )

        call_finished_at = clock()
        last_finished_at = call_finished_at
        total_duration_ms += (call_finished_at - call_started_at) * 1000.0
        total_queue_wait_ms += queue_wait_ms
        return WorkerCallOutcome(
            report=report,
            error=None,
            duration_ms=total_duration_ms,
            queue_wait_ms=total_queue_wait_ms,
            call_started_at=first_started_at or call_started_at,
            call_finished_at=last_finished_at,
            attempt_count=attempt,
            failed_attempts=tuple(failures),
        )

    raise RuntimeError("worker retry loop exited without an outcome")  # pragma: no cover
