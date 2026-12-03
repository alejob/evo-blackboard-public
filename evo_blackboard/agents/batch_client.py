"""OpenRouter Batch API transport (A30).

The Batch API (POST/GET https://openrouter.ai/api/v1/batches) runs chat-completions requests asynchronously at about
half the token price, with a 24-hour completion window and results returned inline on the batch object. This module
lets the existing experiment scripts use it without changing how they are written: every script calls the model from
a pool of threads, one blocking call per answer. Here each such call hands its request to a dispatcher and blocks; the
dispatcher gathers the requests that are waiting into one batch, submits it, polls it, and wakes each caller with its
own response body. `BatchAPIClient` overrides only the send step of `OpenAICompatibleAPIClient`, so requests are
built and responses are read by exactly the code the synchronous runs use.

Nothing here falls back to the synchronous (full-price) endpoint: a request whose batch fails raises, and the
caller's ordinary retry decides what happens next. A ledger line is written for every batch submitted and finished,
with the tokens and cost the batch object reports, so a watcher can enforce a spending ceiling from this run's own
batches rather than from the key's usage (which other runs may share).

A batch can take hours, so a run must survive being stopped. With `cache` set, every answer is written to disk under a
key made of the model, the call's seed and the request body, and each submitted batch leaves a small file mapping its
request ids to those keys. Rerunning the same command then reuses every answer already paid for, and `recover` fetches
the results of batches that finished after the run that submitted them had ended. The stored answer keeps what the
scripts read (the message content, the finish reason and the usage) and drops the model's reasoning text.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import pathlib
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from evo_blackboard.agents.local_model import APIClientError, OpenAICompatibleAPIClient

BATCH_URL = "https://openrouter.ai/api/v1/batches"
TERMINAL = ("completed", "failed", "expired", "cancelled")
RETRYABLE = (429, 500, 502, 503, 504)

Http = Callable[[str, str, "dict[str, Any] | None", str, float], "dict[str, Any]"]


class Deferred(BaseException):
    """Raised by a client in `defer` mode in place of waiting: the request has been queued for a batch and its answer
    will be written to the cache. A BaseException on purpose: the scripts catch Exception around every model call to
    record a failed call and retry it, and a queued call is neither."""


class BatchHTTPError(Exception):
    """An HTTP status from the batch endpoint, kept apart from transport failures so each can be handled its own way."""
    def __init__(self, code: int, detail: str = "") -> None:
        super().__init__(f"HTTP {code}: {detail}"[:300])
        self.code, self.detail = code, detail


def urllib_http(method: str, url: str, payload: dict[str, Any] | None, key: str, timeout: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", "replace")[:300]
        except Exception:  # noqa: BLE001 - the status is what matters
            detail = ""
        raise BatchHTTPError(exc.code, detail) from exc
    if not isinstance(body, dict):
        raise APIClientError("batch endpoint returned a non-object JSON body")
    return body


def cache_key(model: str, seed: Any, body: dict[str, Any]) -> str:
    """One call's identity: the model, the caller's seed (which the scripts make unique per call, and which matters
    here because a model that takes no seed is sent identical bodies by every member of a group) and the body."""
    blob = json.dumps([model, seed, body], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def slim(body: dict[str, Any]) -> dict[str, Any]:
    """What the scripts read from a response body: the first choice's content and finish reasons, and the usage."""
    out: dict[str, Any] = {"choices": [], "usage": body.get("usage", {})}
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        choice = choices[0]
        kept: dict[str, Any] = {k: choice.get(k) for k in ("finish_reason", "native_finish_reason")}
        message = choice.get("message")
        if isinstance(message, dict):
            kept["message"] = {"content": message.get("content")}
        elif "text" in choice:
            kept["text"] = choice.get("text")
        out["choices"].append(kept)
    if body.get("error") is not None:
        out["error"] = body.get("error")
    return out


def _no_answer(body: dict[str, Any]) -> bool:
    """A response that carries no answer text (a refusal, or the token cap reached while reasoning)."""
    choices = body.get("choices")
    if not (isinstance(choices, list) and choices and isinstance(choices[0], dict)):
        return True
    message = choices[0].get("message")
    if isinstance(message, dict):
        content = message.get("content")
        return content is None or (isinstance(content, (str, list)) and not content) or (isinstance(content, str) and not content.strip())
    return "text" not in choices[0]


def _cache_path(cache: str, key: str) -> pathlib.Path:
    return pathlib.Path(cache) / key[:2] / f"{key}.json"


def cache_read(cache: str, key: str) -> dict[str, Any] | None:
    path = _cache_path(cache, key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None   # a file cut short by a stop is treated as absent


def cache_write(cache: str, key: str, body: dict[str, Any]) -> None:
    path = _cache_path(cache, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(body), encoding="utf-8")
    os.replace(tmp, path)


def _store_results(cache: str, batch_id: str, tags: dict[str, str], results: list[Any]) -> int:
    """Write the answered requests of one batch into the cache and mark the batch as collected."""
    stored = 0
    for item in results or []:
        if not isinstance(item, dict):
            continue
        tag = tags.get(item.get("custom_id"))
        response = item.get("response")
        body = response.get("body") if isinstance(response, dict) else None
        code = response.get("status_code") if isinstance(response, dict) else None
        if tag and item.get("error") is None and isinstance(body, dict) and (code is None or code == 200):
            cache_write(cache, tag, slim(body)); stored += 1
    (pathlib.Path(cache) / "batches" / f"{batch_id}.done").write_text(json.dumps({"stored": stored, "t": round(time.time(), 1)}))
    return stored


def recover(cache: str, *, api_key_env: str = "OPENROUTER_API_KEY", url: str = BATCH_URL, http: Http | None = None,
            get_timeout: float = 300.0) -> dict[str, int]:
    """Collect batches that this cache's runs submitted but never collected (the run ended first). Finished batches are
    written into the cache; unfinished ones are left for a later call. Returns counts."""
    send = http or urllib_http
    key = os.environ.get(api_key_env, "").strip()
    if not key:
        raise APIClientError(f"API key environment variable '{api_key_env}' is not set")
    counts = {"open": 0, "collected": 0, "stored": 0, "still_running": 0, "unreadable": 0}
    folder = pathlib.Path(cache) / "batches"
    for sidecar in sorted(folder.glob("*.json")) if folder.exists() else []:
        batch_id = sidecar.stem
        if (folder / f"{batch_id}.done").exists():
            continue
        counts["open"] += 1
        try:
            reply = send("GET", f"{url}/{batch_id}", None, key, get_timeout)
        except Exception:  # noqa: BLE001 - leave it for a later call
            counts["unreadable"] += 1
            continue
        obj = reply.get("data", reply) if isinstance(reply.get("data"), dict) else reply
        if str(obj.get("status")) not in TERMINAL or (obj.get("status") == "completed" and not obj.get("results")):
            counts["still_running"] += 1
            continue
        counts["stored"] += _store_results(cache, batch_id, json.loads(sidecar.read_text())["custom_ids"], obj.get("results") or [])
        counts["collected"] += 1
    return counts


class _Slot:
    __slots__ = ("custom_id", "body", "event", "result", "error", "queued_at", "tag")

    def __init__(self, custom_id: str, body: dict[str, Any], queued_at: float, tag: str | None = None) -> None:
        self.custom_id, self.body, self.queued_at, self.tag = custom_id, body, queued_at, tag
        self.event = threading.Event()
        self.result: dict[str, Any] | None = None
        self.error: str | None = None


class BatchDispatcher:
    """Gathers blocking requests for one model into batches. A batch is submitted when `max_requests` are waiting,
    when no new request has arrived for `flush_seconds` (the calling threads have all queued what they have), or when
    the oldest waiting request has waited `max_hold_seconds`."""

    def __init__(self, *, model: str, provider: str, api_key_env: str = "OPENROUTER_API_KEY", url: str = BATCH_URL,
                 max_requests: int = 1000, flush_seconds: float = 15.0, max_hold_seconds: float = 120.0,
                 poll_seconds: float = 30.0, max_wait_seconds: float = 26 * 3600.0, ledger: str | None = None,
                 http: Http | None = None, post_timeout: float = 600.0, get_timeout: float = 300.0,
                 tick_seconds: float = 0.5, sleep: Callable[[float], None] | None = None,
                 cache: str | None = None, breaker_rate: float = 0.20, breaker_min: int = 200,
                 sync_below: int = 0, sync_send: Callable[[dict[str, Any]], dict[str, Any]] | None = None) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1")
        self.model, self.provider, self.api_key_env, self.url = model, provider, api_key_env, url
        self.max_requests, self.flush_seconds, self.max_hold_seconds = max_requests, flush_seconds, max_hold_seconds
        self.poll_seconds, self.max_wait_seconds, self.ledger = poll_seconds, max_wait_seconds, ledger
        self.http: Http = http or urllib_http
        self.post_timeout, self.get_timeout, self.tick_seconds = post_timeout, get_timeout, tick_seconds
        self._sleep = sleep or time.sleep
        self.cache = cache
        # Circuit breaker: once at least `breaker_min` requests have come back and more than `breaker_rate` of them
        # carried no answer (an error, a missing result, or empty content), no further request is sent. A later wave
        # of a run therefore cannot be spent on a fault that the first wave has already shown.
        self.breaker_rate, self.breaker_min = breaker_rate, breaker_min
        self.returned = self.unanswered = 0
        self.tripped = False
        # Stragglers: when everything waiting amounts to at most `sync_below` requests (the retries of a wave's few
        # failed calls, typically), they are sent through the synchronous endpoint by `sync_send` at full price rather
        # than as a batch, which would cost another whole wait in the queue. 0 turns this off.
        self.sync_below, self.sync_send = sync_below, sync_send
        self._tail = False   # the requests now waiting are the rest of a wave too large for one batch
        self._lock = threading.Lock()
        self._ledger_lock = threading.Lock()
        self._pending: list[_Slot] = []
        self._last_arrival = 0.0
        self._counter = 0
        self._flusher: threading.Thread | None = None
        self.batches_submitted = 0
        self.cost_reported = 0.0

    # -- the caller's side ------------------------------------------------------------------------------------------
    def enqueue(self, body: dict[str, Any], tag: str | None = None) -> _Slot:
        """Queue one request body without waiting for it. The caller may wait on the returned slot's event."""
        now = time.time()
        with self._lock:
            if self.tripped:
                raise APIClientError("batch circuit breaker is open: too many requests came back without an answer; nothing more is sent")
            self._counter += 1
            slot = _Slot(f"r{self._counter:08d}", body, now, tag)
            self._pending.append(slot)
            self._last_arrival = now
            if self._flusher is None:
                self._flusher = threading.Thread(target=self._flush_loop, name="batch-flusher", daemon=True)
                self._flusher.start()
        return slot

    def submit(self, body: dict[str, Any], tag: str | None = None) -> dict[str, Any]:
        """Queue one request body (without `model` or `provider`) and block until its batch returns. Returns the
        chat-completions response body, or raises APIClientError. `tag` is the call's cache key, if a cache is used."""
        return self.wait(self.enqueue(body, tag))

    def wait(self, slot: _Slot) -> dict[str, Any]:
        """Block until a queued request has come back; return its response body or raise APIClientError."""
        if not slot.event.wait(self.max_wait_seconds + self.max_hold_seconds + 600.0):
            raise APIClientError("batch request timed out waiting for its batch")
        if slot.error is not None:
            raise APIClientError(slot.error)
        assert slot.result is not None
        return slot.result

    # -- the dispatcher's side --------------------------------------------------------------------------------------
    def _key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise APIClientError(f"API key environment variable '{self.api_key_env}' is not set")
        return key

    def _take(self, now: float) -> tuple[list[_Slot], bool]:
        """(requests to send now, whether they are stragglers to send synchronously)."""
        with self._lock:
            if not self._pending:
                self._tail = False
                return [], False
            full = len(self._pending) >= self.max_requests
            quiet = now - self._last_arrival >= self.flush_seconds
            held = now - self._pending[0].queued_at >= self.max_hold_seconds
            if not (full or quiet or held):
                return [], False
            small = (not self._tail) and self.sync_send is not None and len(self._pending) <= self.sync_below
            taken, self._pending = self._pending[: self.max_requests], self._pending[self.max_requests:]
            self._tail = bool(self._pending)
            return taken, small

    def _flush_loop(self) -> None:
        while True:
            taken, small = self._take(time.time())
            if taken:
                threading.Thread(target=self._run_sync if small else self._run_batch, args=(taken,), name="batch-runner", daemon=True).start()
                continue   # more may be waiting (a wave larger than one batch)
            self._sleep(self.tick_seconds)

    def _run_sync(self, slots: list[_Slot]) -> None:
        """Send a few stragglers through the synchronous endpoint, each as its own request."""
        started = time.time()
        label = f"sync-{int(started * 1000)}"
        self._log({"event": "submitted", "batch": label, "n": len(slots)})
        cost = 0.0; prompt = completion = failed = empty = 0
        lock = threading.Lock()

        def one(slot: _Slot) -> None:
            nonlocal cost, prompt, completion, failed, empty
            try:
                body = self.sync_send(slot.body)   # type: ignore[misc]
                if not isinstance(body, dict):
                    raise APIClientError("synchronous straggler returned a non-object body")
            except Exception as exc:  # noqa: BLE001 - the caller's ordinary retry decides what happens next
                slot.error = f"{type(exc).__name__}: {exc}"[:300]
                with lock:
                    failed += 1
            else:
                if self.cache and slot.tag:
                    try:
                        cache_write(self.cache, slot.tag, slim(body))
                    except OSError:
                        pass
                slot.result = slim(body) if self.cache else body
                usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
                with lock:
                    cost += float(usage.get("cost") or 0.0)
                    prompt += int(usage.get("prompt_tokens") or 0); completion += int(usage.get("completion_tokens") or 0)
                    empty += _no_answer(body)
            slot.body = None
            slot.event.set()

        threads = [threading.Thread(target=one, args=(s,), daemon=True) for s in slots]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        with self._lock:
            self.returned += len(slots); self.unanswered += failed + empty
            self.cost_reported += cost
        self._log({"event": "finished", "batch": label, "status": "sync", "n": len(slots), "delivered": len(slots) - failed,
                   "failed": failed, "missing": 0, "no_answer": empty, "prompt_tokens": prompt, "completion_tokens": completion,
                   "cost": cost, "minutes": round((time.time() - started) / 60.0, 2)})

    def _log(self, record: dict[str, Any]) -> None:
        if not self.ledger:
            return
        line = json.dumps({"t": round(time.time(), 1), "model": self.model, **record}) + "\n"
        with self._ledger_lock:
            os.makedirs(os.path.dirname(self.ledger) or ".", exist_ok=True)
            with open(self.ledger, "a", encoding="utf-8") as handle:
                handle.write(line)

    @staticmethod
    def _fail(slots: list[_Slot], message: str) -> None:
        for slot in slots:
            if not slot.event.is_set():
                slot.error = message[:300]
                slot.body = None   # the request is no longer needed; a long run queues tens of thousands
                slot.event.set()

    def _post(self, slots: list[_Slot]) -> str:
        """Submit one batch and return its id. `endpoint`, `model` and `provider` are serialized before `requests`,
        as the API requires (it stream-parses the body)."""
        payload = {"endpoint": "/v1/chat/completions", "model": self.model, "provider": {"only": [self.provider]},
                   "requests": [{"custom_id": s.custom_id, "body": s.body} for s in slots]}
        key = self._key()
        status_tries = transport_tries = 0
        while True:
            try:
                reply = self.http("POST", self.url, payload, key, self.post_timeout)
                break
            except BatchHTTPError as exc:
                status_tries += 1
                if exc.code in RETRYABLE and status_tries < 6:
                    self._sleep(min(2.0 ** status_tries, 60.0))
                    continue
                raise APIClientError(f"batch submit refused: {exc}") from exc
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as exc:
                # The request may or may not have reached the server, so a repeat can create a second batch. Repeat
                # at most twice and say so in the ledger; the cost of a duplicate is bounded by one batch.
                transport_tries += 1
                self._log({"event": "submit_transport_error", "n": len(slots), "error": type(exc).__name__, "try": transport_tries})
                if transport_tries < 3:
                    self._sleep(5.0)
                    continue
                raise APIClientError(f"batch submit failed: {type(exc).__name__}") from exc
        obj = reply.get("data", reply) if isinstance(reply.get("data"), dict) else reply
        batch_id = obj.get("id")
        if not isinstance(batch_id, str) or not batch_id:
            raise APIClientError(f"batch submit returned no id: {json.dumps(reply)[:200]}")
        return batch_id

    def _run_batch(self, slots: list[_Slot]) -> None:
        started = time.time()
        try:
            batch_id = self._post(slots)
        except Exception as exc:  # noqa: BLE001 - every waiting caller must be released
            self._log({"event": "submit_failed", "n": len(slots), "error": str(exc)[:300]})
            self._fail(slots, f"{exc}")
            return
        with self._lock:
            self.batches_submitted += 1
        if self.cache:   # which request is which call, so the answers can be collected even if this run ends first
            folder = pathlib.Path(self.cache) / "batches"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{batch_id}.json").write_text(json.dumps({"custom_ids": {s.custom_id: s.tag for s in slots if s.tag}}))
        self._log({"event": "submitted", "batch": batch_id, "n": len(slots)})
        self._watch(batch_id, slots, started)

    def _watch(self, batch_id: str, slots: list[_Slot], started: float) -> None:
        """Poll one submitted batch until it ends, then hand each request its answer. Also used for a batch that an
        earlier run of the same command submitted and this run has adopted."""
        key = self._key()
        obj: dict[str, Any] = {}
        status = "unknown"
        noted: set[int] = set()
        empty_completed = 0
        while True:
            if time.time() - started > self.max_wait_seconds:
                status = "abandoned_after_max_wait"
                break
            self._sleep(self.poll_seconds)
            try:
                reply = self.http("GET", f"{self.url}/{batch_id}", None, key, self.get_timeout)
            except BatchHTTPError as exc:
                if exc.code in (404, 410):   # unknown batch, or results past their retention
                    status = f"poll_refused_{exc.code}"
                    break
                # Anything else is retried until max_wait. That includes 402 (the account is short of credit and the
                # results are withheld until it is topped up): giving up there would throw away answers already made.
                if exc.code not in noted:
                    noted.add(exc.code)
                    self._log({"event": "poll_error", "batch": batch_id, "code": exc.code})
                continue
            except Exception:  # noqa: BLE001 - a transport failure while polling is retried until max_wait
                continue
            obj = reply.get("data", reply) if isinstance(reply.get("data"), dict) else reply
            status = str(obj.get("status"))
            if status == "completed" and not obj.get("results") and empty_completed < 5:
                empty_completed += 1   # results are attached to the same object; give them a moment to appear
                continue
            if status in TERMINAL:
                break
        self._deliver(slots, batch_id, status, obj, started)

    def _deliver(self, slots: list[_Slot], batch_id: str, status: str, obj: dict[str, Any], started: float) -> None:
        by_id = {s.custom_id: s for s in slots}
        delivered = failed = empty = 0
        if self.cache and status in TERMINAL:
            try:
                _store_results(self.cache, batch_id, {s.custom_id: s.tag for s in slots if s.tag}, obj.get("results") or [])
            except OSError as exc:   # a full disk must not strand the callers; the answers are still delivered below
                self._log({"event": "cache_write_failed", "batch": batch_id, "error": type(exc).__name__})
        for item in obj.get("results") or []:
            slot = by_id.get(item.get("custom_id")) if isinstance(item, dict) else None
            if slot is None or slot.event.is_set():
                continue
            response, error = item.get("response"), item.get("error")
            body = response.get("body") if isinstance(response, dict) else None
            code = response.get("status_code") if isinstance(response, dict) else None
            if error is None and isinstance(body, dict) and (code is None or code == 200):
                slot.result = slim(body) if self.cache else body   # with a cache, a first run and a rerun read the same thing
                delivered += 1
                empty += _no_answer(body)
            else:
                detail = error if error is not None else (body.get("error") if isinstance(body, dict) else body)
                slot.error = f"batch request failed (status_code={code}): {json.dumps(detail)[:200]}"
                failed += 1
            slot.body = None
            slot.event.set()
        missing = [s for s in slots if not s.event.is_set()]
        self._fail(missing, f"batch {batch_id} ended {status} without a result for this request")
        with self._lock:
            self.returned += len(slots); self.unanswered += failed + empty + len(missing)
            trip = (not self.tripped and self.returned >= self.breaker_min
                    and self.unanswered / self.returned > self.breaker_rate)
            if trip:
                self.tripped = True
                stranded, self._pending = self._pending, []
        if trip:
            self._log({"event": "breaker_open", "returned": self.returned, "unanswered": self.unanswered})
            self._fail(stranded, "batch circuit breaker is open: too many requests came back without an answer; nothing more is sent")
        usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
        cost = usage.get("cost") if isinstance(usage.get("cost"), (int, float)) else None
        if cost is not None:
            with self._lock:
                self.cost_reported += float(cost)
        self._log({"event": "finished", "batch": batch_id, "status": status, "n": len(slots), "delivered": delivered,
                   "failed": failed, "missing": len(missing), "no_answer": empty, "request_counts": obj.get("request_counts"),
                   "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                   "cost": cost, "minutes": round((time.time() - started) / 60.0, 2)})


class BatchAPIClient(OpenAICompatibleAPIClient):
    """The synchronous client with its send step replaced by the Batch API. `provider` is the one OpenRouter provider
    the batches are pinned to (for example "anthropic"); it takes the place of any provider routing in the request."""

    def __init__(self, *, provider: str, endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
                 timeout: int = 900, api_key_env: str = "OPENROUTER_API_KEY", url: str = BATCH_URL,
                 max_requests: int = 1000, flush_seconds: float = 15.0, max_hold_seconds: float = 120.0,
                 poll_seconds: float = 30.0, max_wait_seconds: float = 26 * 3600.0, ledger: str | None = None,
                 http: Http | None = None, tick_seconds: float = 0.5,
                 sleep: Callable[[float], None] | None = None, cache: str | None = None,
                 breaker_rate: float = 0.20, breaker_min: int = 200, sync_below: int = 0) -> None:
        super().__init__(endpoint=endpoint, timeout=timeout, api_key_env=api_key_env)
        self.sync_below = sync_below
        self.batch_provider = provider
        self.cache = cache
        self.cache_hits = 0
        self._local = threading.local()
        # defer mode (set by a script that only wants to send calls ahead of time): a call whose answer is not in the
        # cache is queued and raises Deferred at once, so one thread can queue any number of calls. Needs a cache.
        self.defer = False
        self._deferred: list[_Slot] = []
        # calls queued and not yet back, by cache key: a call asked for again while it is in flight (a phase queued
        # ahead of time and then run) joins the request already made and is never sent twice by this process
        self._inflight: dict[str, _Slot] = {}
        self._options = dict(provider=provider, api_key_env=api_key_env, url=url, max_requests=max_requests,
                             flush_seconds=flush_seconds, max_hold_seconds=max_hold_seconds, poll_seconds=poll_seconds,
                             max_wait_seconds=max_wait_seconds, ledger=ledger, http=http, tick_seconds=tick_seconds,
                             sleep=sleep, cache=cache, breaker_rate=breaker_rate, breaker_min=breaker_min)
        self._dispatchers: dict[str, BatchDispatcher] = {}
        self._dispatcher_lock = threading.Lock()

    def dispatcher(self, model: str) -> BatchDispatcher:
        with self._dispatcher_lock:
            if model not in self._dispatchers:
                d = BatchDispatcher(model=model, sync_below=self.sync_below,
                                    sync_send=(lambda body, model=model: self._sync_send(model, body)) if self.sync_below > 0 else None,
                                    **self._options)
                self._dispatchers[model] = d
                self._adopt(d)
            return self._dispatchers[model]

    def _sync_send(self, model: str, body: dict[str, Any]) -> dict[str, Any]:
        """One straggler through the synchronous endpoint: the same request, pinned to the same provider."""
        payload = {"model": model, **body, "provider": {"order": [self.batch_provider], "allow_fallbacks": False}}
        return OpenAICompatibleAPIClient._post_payload(self, payload)[0]

    def _adopt(self, dispatcher: BatchDispatcher) -> None:
        """Take over the batches that an earlier run of the same command submitted into this cache and never collected.
        Their calls are then in flight for this run too: asked for again, they join the batch already paid for instead
        of being sent a second time. Batches of at most `sync_below` requests are left alone (their calls are sent as
        stragglers, which is quicker than waiting for them). Called with the dispatcher lock held."""
        if not self.cache:
            return
        folder = pathlib.Path(self.cache) / "batches"
        for sidecar in sorted(folder.glob("*.json")) if folder.exists() else []:
            batch_id = sidecar.stem
            if (folder / f"{batch_id}.done").exists():
                continue
            try:
                tags = json.loads(sidecar.read_text())["custom_ids"]
            except (ValueError, KeyError, OSError):
                continue
            if len(tags) <= self.sync_below:
                continue
            now = time.time()
            slots = [_Slot(custom_id, {}, now, tag) for custom_id, tag in tags.items() if tag]
            for slot in slots:
                slot.body = None
                self._inflight.setdefault(slot.tag, slot)
            dispatcher._log({"event": "adopted", "batch": batch_id, "n": len(slots)})
            threading.Thread(target=dispatcher._watch, args=(batch_id, slots, now), name="batch-adopted", daemon=True).start()

    def complete_response(self, prompt: str, *, seed: int | None = None, **kwargs: Any):
        # The seed identifies the call for the cache even when the model takes no seed and it is removed from the body.
        self._local.seed = seed
        return super().complete_response(prompt, seed=seed, **kwargs)

    def _post_payload(self, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        body = dict(payload)
        model = body.pop("model")
        body.pop("provider", None)   # the batch is pinned to one provider at the batch level
        if not self.cache:
            return self.dispatcher(model).submit(body), 1
        key = cache_key(model, getattr(self._local, "seed", None), body)
        cached = cache_read(self.cache, key)
        if cached is not None:
            with self._dispatcher_lock:
                self.cache_hits += 1
            return cached, 1
        dispatcher = self.dispatcher(model)
        with self._dispatcher_lock:
            slot = self._inflight.get(key)
            if slot is not None and slot.event.is_set():
                if slot.result is not None:   # it came back between the cache check and here
                    return slot.result, 1
                slot = None                   # it came back without an answer: this is a new attempt
            if slot is None:
                slot = dispatcher.enqueue(body, key)
                self._inflight[key] = slot
            if self.defer:
                self._deferred.append(slot)
        if self.defer:
            raise Deferred(key)
        try:
            return dispatcher.wait(slot), 1
        finally:
            with self._dispatcher_lock:
                if self._inflight.get(key) is slot:
                    del self._inflight[key]

    def wait_deferred(self, timeout: float | None = None) -> dict[str, int]:
        """Wait until every call queued in defer mode has come back (its answer is then in the cache). Returns counts."""
        with self._dispatcher_lock:
            slots = list(self._deferred)
        deadline = None if timeout is None else time.time() + timeout
        for slot in slots:
            slot.event.wait(None if deadline is None else max(0.0, deadline - time.time()))
        with self._dispatcher_lock:
            for slot in slots:
                if slot.event.is_set():
                    if slot.tag is not None and self._inflight.get(slot.tag) is slot:
                        del self._inflight[slot.tag]
                    if slot in self._deferred:
                        self._deferred.remove(slot)
        return {"queued": len(slots), "answered": sum(1 for s in slots if s.result is not None),
                "failed": sum(1 for s in slots if s.error is not None),
                "still_waiting": sum(1 for s in slots if not s.event.is_set())}

    def config_snapshot(self) -> dict[str, Any]:
        snapshot = super().config_snapshot()
        snapshot.update({"transport": "openrouter_batch", "batch_url": self._options["url"],
                         "batch_provider": self.batch_provider, "batch_max_requests": self._options["max_requests"]})
        return snapshot
