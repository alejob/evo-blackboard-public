from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore, Lock


class RequestConcurrencyLimiter:
    """Experiment-scoped bound for outbound model calls.

    The limiter is deliberately passed through the runner instead of stored in
    module state. One instance can therefore cap nested population and
    same-round executors without coupling independent experiment runs.
    """

    def __init__(self, limit: int) -> None:
        if isinstance(limit, bool) or limit < 1:
            raise ValueError("request concurrency limit must be a positive integer")
        self.limit = limit
        self._semaphore = BoundedSemaphore(limit)
        self._lock = Lock()
        self._active = 0
        self._peak = 0
        self._acquisitions = 0

    @contextmanager
    def slot(self) -> Iterator[float]:
        """Yield queue wait milliseconds while holding one request slot."""

        queued_at = time.perf_counter()
        self._semaphore.acquire()
        acquired_at = time.perf_counter()
        with self._lock:
            self._active += 1
            self._acquisitions += 1
            self._peak = max(self._peak, self._active)
        try:
            yield (acquired_at - queued_at) * 1000.0
        finally:
            with self._lock:
                self._active -= 1
            self._semaphore.release()

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    @property
    def peak(self) -> int:
        with self._lock:
            return self._peak

    def snapshot(self) -> dict[str, int | str]:
        with self._lock:
            return {
                "concurrency_scope": "experiment_outbound_model_calls",
                "global_request_limit": self.limit,
                "global_active_in_flight": self._active,
                "global_peak_in_flight": self._peak,
                "global_request_acquisitions": self._acquisitions,
            }
