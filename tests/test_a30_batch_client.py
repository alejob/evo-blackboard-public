"""A30: the OpenRouter Batch API transport, tested offline against a stand-in for the batch endpoint."""
from __future__ import annotations

import json
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from evo_blackboard.agents.batch_client import BatchAPIClient, BatchHTTPError
from evo_blackboard.agents.local_model import APIClientError, OpenAICompatibleAPIClient

MODEL = "anthropic/claude-haiku-5.5"


class FakeBatchServer:
    """Stands in for POST /batches and GET /batches/{id}. Each request is answered with its own prompt echoed back."""

    def __init__(self, polls_before_done=1, bad_ids=(), status="completed", post_errors=(), wrap=False,
                 empty_completed_polls=0, length_ids=(), answer=None):
        self.polls_before_done, self.bad_ids, self.status = polls_before_done, set(bad_ids), status
        self.post_errors, self.wrap, self.empty_completed_polls = list(post_errors), wrap, empty_completed_polls
        self.length_ids = set(length_ids)
        self.answer = answer   # if set, every request is answered with this text (for runs that parse an ARC answer)
        self.batches: dict[str, dict] = {}
        self.raw_posts: list[str] = []
        self.keys: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, method, url, payload, key, timeout):
        with self.lock:
            self.keys.append(key)
            if method == "POST":
                if self.post_errors:
                    raise self.post_errors.pop(0)
                self.raw_posts.append(json.dumps(payload))
                batch_id = f"batch_{len(self.batches) + 1}"
                self.batches[batch_id] = {"payload": payload, "polls": 0}
                reply = {"id": batch_id, "object": "batch", "status": "validating"}
                return {"data": reply} if self.wrap else reply
            batch_id = url.rsplit("/", 1)[1]
            batch = self.batches[batch_id]
            batch["polls"] += 1
            requests = batch["payload"]["requests"]
            if batch["polls"] <= self.polls_before_done:
                reply = {"id": batch_id, "status": "in_progress", "results": None,
                         "request_counts": {"total": len(requests), "completed": 0, "failed": 0}}
            elif self.status != "completed":
                reply = {"id": batch_id, "status": self.status, "results": None, "error": {"message": "boom"}}
            elif batch["polls"] <= self.polls_before_done + self.empty_completed_polls:
                reply = {"id": batch_id, "status": "completed", "results": None}
            else:
                results = []
                for r in requests:
                    prompt = r["body"]["messages"][0]["content"]
                    if prompt in self.bad_ids:
                        results.append({"custom_id": r["custom_id"], "response": None, "error": {"message": "overloaded"}})
                        continue
                    if prompt in self.length_ids:
                        message, finish = {"content": None}, "length"
                    else:
                        message, finish = {"content": self.answer if self.answer is not None else json.dumps({"echo": prompt})}, "stop"
                    results.append({"custom_id": r["custom_id"], "error": None, "response": {
                        "status_code": 200, "request_id": "req", "body": {
                            "choices": [{"message": message, "finish_reason": finish}],
                            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "cost": 0.001}}}})
                reply = {"id": batch_id, "status": "completed", "results": results,
                         "request_counts": {"total": len(requests), "completed": len(results), "failed": 0},
                         "usage": {"prompt_tokens": 11 * len(requests), "completion_tokens": 7 * len(requests),
                                   "cost": 0.001 * len(requests)}}
            return {"data": reply} if self.wrap else reply


def fast(seconds):   # the dispatcher's waits, shortened (a retry's back-off of seconds becomes 10 ms)
    threading.Event().wait(min(seconds, 0.01))


def client_for(server, **overrides):
    options = dict(provider="anthropic", http=server, flush_seconds=0.15, max_hold_seconds=5.0, poll_seconds=0.01,
                   tick_seconds=0.01, sleep=fast)
    options.update(overrides)
    return BatchAPIClient(**options)


def wait_until(condition, what, seconds=30.0):
    """Wait for something a background thread does after the callers have been answered. A batch's runner wakes the
    callers first and only then counts the batch (the circuit breaker, the reported cost) and writes its ledger line,
    so a test that looks the moment its calls return can look too early on a slow machine."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if condition():
                return
        except (OSError, ValueError, KeyError):
            pass   # a file being written as we read it
        threading.Event().wait(0.01)
    raise AssertionError(f"{what}: not after {seconds} s")


def wait_for_record(cache, n, batch_id="batch_1", seconds=30.0):
    """Wait until the first run has written its cache record of the batch: what a restarted run reads to adopt it.
    The server holds the batch a moment before the record exists, so a restart that waited on the server alone could
    look too early and send the wave again (CI, 26 Oct 2026)."""
    path = pathlib.Path(cache) / "batches" / f"{batch_id}.json"
    wait_until(lambda: len(json.loads(path.read_text())["custom_ids"]) == n,
               f"a record of {batch_id} with {n} requests", seconds)


def ledger_events(ledger, event):
    path = pathlib.Path(ledger)
    return [e for e in map(json.loads, path.read_text().splitlines()) if e["event"] == event] if path.exists() else []


class WaveGate:
    """Holds a client's dispatcher until the wave a test sends has been queued whole; the dispatcher then works by its
    own rules. A wave's calls reach the dispatcher only as fast as the machine runs the calling threads. On a slow one
    (CI) a pause longer than flush_seconds splits the wave in two, and the size cap fires the moment exactly
    max_requests have arrived, so that the rest of the wave, arriving just after, looks like a few stragglers (CI,
    27 Oct 2026: [20] == [5, 20]). Both are the dispatcher's rules applied to calls that arrived apart; a test of what
    happens to one wave must first make sure that the wave arrives together. The hold gives way after `seconds` in
    any case, so a test that expects more calls than it sends fails on its assertions instead of hanging."""

    def __init__(self, client, model=MODEL, seconds=30.0):
        self.dispatcher = d = client.dispatcher(model)
        self.seconds = seconds
        self.lock = threading.Lock()
        self.queued = self.target = 0
        self.until_wait = False
        self.deadline = 0.0
        enqueue, take, wait_deferred = d.enqueue, d._take, client.wait_deferred

        def counted(body, tag=None):
            slot = enqueue(body, tag)
            with self.lock:
                self.queued += 1
            return slot

        def held(now):
            with self.lock:
                hold = (self.queued < self.target or self.until_wait) and time.monotonic() < self.deadline
            return ([], False) if hold else take(now)

        def opening(*args, **kwargs):
            with self.lock:
                self.until_wait = False
            return wait_deferred(*args, **kwargs)

        d.enqueue, d._take, client.wait_deferred = counted, held, opening

    def expect(self, n):
        """Send nothing until `n` more requests have been queued."""
        with self.lock:
            self.target, self.deadline = self.queued + n, time.monotonic() + self.seconds
        return self

    def until_waited(self):
        """Send nothing until the caller starts waiting for what it queued (defer mode: a whole phase queued from one
        thread, then `wait_deferred`)."""
        with self.lock:
            self.until_wait, self.deadline = True, time.monotonic() + self.seconds
        return self


def ask(client, prompt, **kwargs):
    return client.complete_response(prompt, model_tag=MODEL, temperature=1.0, top_p=1.0, seed=3, num_predict=64,
                                    reasoning_effort="medium", extra_body={"top_p": None, "seed": None}, **kwargs)


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def test_each_caller_gets_its_own_answer_from_one_batch():
    server = FakeBatchServer()
    client = client_for(server)
    prompts = [f"prompt {i}" for i in range(50)]
    WaveGate(client).expect(50)
    with ThreadPoolExecutor(50) as pool:
        answers = list(pool.map(lambda p: ask(client, p), prompts))
    assert [json.loads(a.text)["echo"] for a in answers] == prompts
    assert len(server.batches) == 1 and len(server.batches["batch_1"]["payload"]["requests"]) == 50
    first = answers[0]
    assert (first.prompt_tokens, first.completion_tokens, first.token_count_source) == (11, 7, "provider")
    assert first.provider_token_usage["api_attempts"] == 1
    assert set(server.keys) == {"test-key"}


def test_a_wave_larger_than_one_batch_is_split():
    server = FakeBatchServer()
    client = client_for(server, max_requests=20)
    prompts = [f"prompt {i}" for i in range(50)]
    WaveGate(client).expect(50)
    with ThreadPoolExecutor(50) as pool:
        answers = list(pool.map(lambda p: ask(client, p), prompts))
    assert [json.loads(a.text)["echo"] for a in answers] == prompts
    sizes = sorted(len(b["payload"]["requests"]) for b in server.batches.values())
    assert sum(sizes) == 50 and max(sizes) == 20 and len(sizes) == 3


def test_request_shape_matches_the_api():
    server = FakeBatchServer()
    client = client_for(server)
    ask(client, "hello", provider_routing={"order": ["anthropic"], "allow_fallbacks": False})
    raw = server.raw_posts[0]
    # endpoint, model and provider must be serialized before requests: the API stream-parses the body
    assert raw.index('"endpoint"') < raw.index('"model"') < raw.index('"provider"') < raw.index('"requests"')
    payload = json.loads(raw)
    assert payload["endpoint"] == "/v1/chat/completions" and payload["model"] == MODEL
    assert payload["provider"] == {"only": ["anthropic"]}
    body = payload["requests"][0]["body"]
    assert "model" not in body and "provider" not in body          # both live at the batch level
    assert "top_p" not in body and "seed" not in body              # removed by extra_body, as in the synchronous runs
    assert body["temperature"] == 1.0 and body["max_tokens"] == 64 and body["reasoning"] == {"effort": "medium"}
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    ids = [r["custom_id"] for r in payload["requests"]]
    assert len(ids) == len(set(ids))


def test_the_same_request_body_as_the_synchronous_client(monkeypatch):
    """The batch body is the synchronous payload minus model and provider, nothing else."""
    sent = {}

    class Stop(Exception):
        pass

    def capture(self, payload):
        sent["payload"] = payload
        raise Stop()

    monkeypatch.setattr(OpenAICompatibleAPIClient, "_post_payload", capture)
    plain = OpenAICompatibleAPIClient(endpoint="https://openrouter.ai/api/v1/chat/completions", api_key_env="OPENROUTER_API_KEY")
    with pytest.raises(Stop):
        ask(plain, "hello")
    monkeypatch.undo()
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    server = FakeBatchServer()
    ask(client_for(server), "hello")
    expected = {k: v for k, v in sent["payload"].items() if k not in ("model", "provider")}
    assert server.batches["batch_1"]["payload"]["requests"][0]["body"] == expected


def test_one_bad_request_fails_only_its_own_caller():
    server = FakeBatchServer(bad_ids={"prompt 3"})
    client = client_for(server)
    prompts = [f"prompt {i}" for i in range(8)]

    def run(p):
        try:
            return json.loads(ask(client, p).text)["echo"]
        except APIClientError as exc:
            return f"ERROR {exc}"

    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(run, prompts))
    assert out[3].startswith("ERROR") and "overloaded" in out[3]
    assert [o for i, o in enumerate(out) if i != 3] == [p for i, p in enumerate(prompts) if i != 3]


def test_a_length_out_is_the_same_failed_call_as_before():
    server = FakeBatchServer(length_ids={"long one"})
    with pytest.raises(APIClientError) as err:
        ask(client_for(server), "long one")
    assert "'length'" in str(err.value)   # the scripts count length-outs by this text


@pytest.mark.parametrize("status", ["failed", "expired", "cancelled"])
def test_a_batch_that_does_not_complete_releases_every_caller(status):
    server = FakeBatchServer(status=status)
    client = client_for(server)
    with ThreadPoolExecutor(5) as pool:
        futures = [pool.submit(ask, client, f"p{i}") for i in range(5)]
        for f in futures:
            with pytest.raises(APIClientError) as err:
                f.result(timeout=30)
            assert status in str(err.value)


def test_submit_is_retried_on_a_rate_limit_and_wrapped_replies_are_read():
    server = FakeBatchServer(post_errors=[BatchHTTPError(429, "slow down"), BatchHTTPError(503, "busy")], wrap=True)
    answer = ask(client_for(server), "hello")
    assert json.loads(answer.text)["echo"] == "hello" and len(server.batches) == 1


def test_a_refused_submit_fails_the_callers_without_retrying():
    server = FakeBatchServer(post_errors=[BatchHTTPError(402, "insufficient credits")])
    with pytest.raises(APIClientError) as err:
        ask(client_for(server), "hello")
    assert "402" in str(err.value) and not server.batches


def test_a_completed_batch_whose_results_are_not_attached_yet_is_polled_again():
    server = FakeBatchServer(empty_completed_polls=2)
    assert json.loads(ask(client_for(server), "hello").text)["echo"] == "hello"
    assert server.batches["batch_1"]["polls"] == 4   # in progress, two empty "completed", then the results


def test_the_ledger_records_every_batch_and_its_cost(tmp_path):
    ledger = tmp_path / "run" / "batch_ledger.jsonl"
    server = FakeBatchServer()
    client = client_for(server, ledger=str(ledger), max_requests=4)
    WaveGate(client).expect(6)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda p: ask(client, p), [f"p{i}" for i in range(6)]))
    wait_until(lambda: len(ledger_events(ledger, "finished")) == 2, "both batches in the ledger")
    lines = [json.loads(l) for l in ledger.read_text().splitlines()]
    submitted = [l for l in lines if l["event"] == "submitted"]
    finished = [l for l in lines if l["event"] == "finished"]
    assert sorted(l["n"] for l in submitted) == [2, 4] and len(finished) == 2
    assert all(l["status"] == "completed" and l["missing"] == 0 for l in finished)
    assert sum(l["cost"] for l in finished) == pytest.approx(0.006)
    assert client.dispatcher(MODEL).cost_reported == pytest.approx(0.006)
    assert "test-key" not in ledger.read_text()


def test_live_model_uses_the_batch_client_only_when_asked():
    from scripts.group_structure_evolution import LiveModel
    assert type(LiveModel(MODEL, 64).client) is OpenAICompatibleAPIClient
    batched = LiveModel(MODEL, 64, batch={"provider": "anthropic", "max_requests": 500})
    assert isinstance(batched.client, BatchAPIClient)
    snapshot = batched.client.config_snapshot()
    assert snapshot["transport"] == "openrouter_batch" and snapshot["batch_provider"] == "anthropic"
    assert snapshot["batch_max_requests"] == 500


# -- the answer cache and the recovery of batches that outlive their run --------------------------------------------

def test_slim_keeps_what_the_scripts_read_and_drops_the_reasoning():
    from evo_blackboard.agents.batch_client import slim
    body = {"id": "x", "choices": [{"message": {"role": "assistant", "content": "{\"a\": 1}", "reasoning": "long " * 999},
                                    "finish_reason": "stop", "native_finish_reason": "end_turn"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 9, "cost": 0.002}}
    assert slim(body) == {"choices": [{"message": {"content": "{\"a\": 1}"}, "finish_reason": "stop", "native_finish_reason": "end_turn"}],
                          "usage": {"prompt_tokens": 5, "completion_tokens": 9, "cost": 0.002}}


def test_a_rerun_reuses_answers_already_paid_for(tmp_path):
    cache = str(tmp_path / "cache")
    server = FakeBatchServer()
    first = client_for(server, cache=cache)
    WaveGate(first).expect(6)
    with ThreadPoolExecutor(6) as pool:   # six members of one group: identical bodies, six different seeds
        a = list(pool.map(lambda s: first.complete_response("same prompt", model_tag=MODEL, temperature=1.0, seed=s, num_predict=64,
                                                             extra_body={"top_p": None, "seed": None}), range(6)))
    assert len(server.batches["batch_1"]["payload"]["requests"]) == 6 and first.cache_hits == 0
    again = client_for(server, cache=cache)   # the same command, run again
    b = [again.complete_response("same prompt", model_tag=MODEL, temperature=1.0, seed=s, num_predict=64,
                                 extra_body={"top_p": None, "seed": None}) for s in range(6)]
    assert len(server.batches) == 1 and again.cache_hits == 6          # nothing was sent the second time
    assert [(x.text, x.prompt_tokens, x.completion_tokens) for x in a] == [(x.text, x.prompt_tokens, x.completion_tokens) for x in b]
    c = again.complete_response("same prompt", model_tag=MODEL, temperature=1.0, seed=99, num_predict=64,
                                extra_body={"top_p": None, "seed": None})
    assert len(server.batches) == 2 and json.loads(c.text)["echo"] == "same prompt"   # a new seed is a new call


def test_recover_collects_a_batch_whose_run_ended_before_it_finished(tmp_path):
    import os
    from evo_blackboard.agents.batch_client import recover
    cache = tmp_path / "cache"
    server = FakeBatchServer()
    client = client_for(server, cache=str(cache))
    WaveGate(client).expect(4)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda s: client.complete_response(f"p{s}", model_tag=MODEL, seed=s, num_predict=64), range(4)))
    entries = sorted(p for p in cache.rglob("*.json") if p.parent.name != "batches")
    assert len(entries) == 4 and (cache / "batches" / "batch_1.json").exists() and (cache / "batches" / "batch_1.done").exists()
    # put the cache back to where it stood when the batch had been submitted and the run was stopped
    saved = {p: p.read_text() for p in entries}
    for p in entries:
        os.replace(p, tmp_path / (p.name + ".moved"))
    os.replace(cache / "batches" / "batch_1.done", tmp_path / "batch_1.done.moved")
    counts = recover(str(cache), http=server)
    assert counts == {"open": 1, "collected": 1, "stored": 4, "still_running": 0, "unreadable": 0}
    assert {p: p.read_text() for p in entries} == saved
    assert recover(str(cache), http=server)["open"] == 0               # nothing left to collect
    rerun = client_for(server, cache=str(cache))
    out = [rerun.complete_response(f"p{s}", model_tag=MODEL, seed=s, num_predict=64) for s in range(4)]
    assert len(server.batches) == 1 and rerun.cache_hits == 4 and [json.loads(o.text)["echo"] for o in out] == [f"p{s}" for s in range(4)]


def test_recover_leaves_a_running_batch_for_later(tmp_path):
    from evo_blackboard.agents.batch_client import recover
    cache = tmp_path / "cache"; (cache / "batches").mkdir(parents=True)
    server = FakeBatchServer(polls_before_done=1)
    server.batches["batch_9"] = {"payload": {"requests": [{"custom_id": "r1", "body": {"messages": [{"content": "p"}]}}]}, "polls": 0}
    (cache / "batches" / "batch_9.json").write_text(json.dumps({"custom_ids": {"r1": "k" * 64}}))
    assert recover(str(cache), http=server)["still_running"] == 1 and not (cache / "batches" / "batch_9.done").exists()
    assert recover(str(cache), http=server) == {"open": 1, "collected": 1, "stored": 1, "still_running": 0, "unreadable": 0}


def test_the_circuit_breaker_stops_a_run_whose_first_wave_came_back_empty():
    bad = {f"p{i}" for i in range(6)}                                   # 6 of 12 come back without an answer
    server = FakeBatchServer(bad_ids={"p0", "p1", "p2"}, length_ids={"p3", "p4", "p5"})
    client = client_for(server, breaker_min=10, breaker_rate=0.20)
    WaveGate(client).expect(12)

    def run(p):
        try:
            return json.loads(ask(client, p).text)["echo"]
        except APIClientError as exc:
            return f"ERROR {exc}"

    with ThreadPoolExecutor(12) as pool:
        first = list(pool.map(run, [f"p{i}" for i in range(12)]))
    assert sum(o.startswith("ERROR") for o in first) == 6 and all(o.startswith("ERROR") == (f"p{i}" in bad) for i, o in enumerate(first))
    d = client.dispatcher(MODEL)
    wait_until(lambda: d.returned == 12, "the batch counted by the circuit breaker")
    assert d.tripped and (d.returned, d.unanswered) == (12, 6) and len(server.batches) == 1
    second = run("next wave")                                           # nothing more is sent
    assert "circuit breaker" in second and len(server.batches) == 1


def test_the_circuit_breaker_stays_closed_on_a_healthy_run():
    server = FakeBatchServer(length_ids={"p0"})                         # 1 of 12 without an answer
    client = client_for(server, breaker_min=10, breaker_rate=0.20)
    WaveGate(client).expect(12)
    with ThreadPoolExecutor(12) as pool:
        futures = [pool.submit(ask, client, f"p{i}") for i in range(12)]
        [f.exception(timeout=30) for f in futures]
    wait_until(lambda: client.dispatcher(MODEL).returned == 12, "the batch counted by the circuit breaker")
    assert not client.dispatcher(MODEL).tripped
    assert json.loads(ask(client, "next wave").text)["echo"] == "next wave" and len(server.batches) == 2


def test_defer_mode_queues_any_number_of_calls_from_one_thread_and_fills_the_cache(tmp_path):
    from evo_blackboard.agents.batch_client import Deferred
    cache = str(tmp_path / "cache")
    server = FakeBatchServer()
    client = client_for(server, cache=cache)
    WaveGate(client).until_waited()
    client.defer = True
    queued = 0
    for s in range(40):                                              # no thread pool: each call returns at once
        with pytest.raises(Deferred):
            client.complete_response("same prompt", model_tag=MODEL, seed=s, num_predict=64)
        queued += 1
    counts = client.wait_deferred(timeout=30)
    assert counts == {"queued": 40, "answered": 40, "failed": 0, "still_waiting": 0}
    assert len(server.batches) == 1 and len(server.batches["batch_1"]["payload"]["requests"]) == 40
    # an ordinary run afterwards finds every answer and sends nothing
    later = client_for(server, cache=cache)
    out = [later.complete_response("same prompt", model_tag=MODEL, seed=s, num_predict=64) for s in range(40)]
    assert later.cache_hits == 40 and len(server.batches) == 1 and json.loads(out[0].text)["echo"] == "same prompt"
    # and in defer mode a call already in the cache is simply answered
    assert json.loads(client.complete_response("same prompt", model_tag=MODEL, seed=7, num_predict=64).text)["echo"] == "same prompt"


def test_defer_waves_sends_a_phase_as_one_wave_and_logs_each_call_once(tmp_path):
    """curve_n.run_phase with --defer-waves: every call of the phase is queued from one thread, the batches come back,
    and the usual pool then reads the cache. One record per job, one wave, and a rerun sends nothing."""
    from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
    from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
    from scripts.a12.curve_n import run_phase
    from scripts.group_structure_evolution import LiveModel, one_call, stable_seed
    task = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])],
                   test_input=[[1, 1], [0, 0]], test_output=[[2, 2], [0, 0]])
    server = FakeBatchServer()
    options = dict(provider="anthropic", http=server, flush_seconds=0.15, max_hold_seconds=5.0, poll_seconds=0.01,
                   tick_seconds=0.01, sleep=fast, cache=str(tmp_path / "cache"), max_requests=1000)

    def phase(defer):
        model = LiveModel(MODEL, 64, None, 1.0, 1.0, extra_body={"top_p": None, "seed": None}, batch=dict(options))
        if defer:
            WaveGate(model.client).until_waited()   # the phase is queued whole before anything is sent
        calls: list[dict] = []
        fn = lambda j: (j, one_call(model, task, render_proposer_prompt(task), proposer_schema(task), "medium",  # noqa: E731
                                    stable_seed("x", j), {"phase": "propose", "slot": j}, calls))
        return run_phase(model, fn, list(range(300)), 8, calls, defer), calls, model

    out, calls, model = phase(True)
    assert len(out) == 300 and len(calls) == 300 and not any(c["call_failed"] for c in calls)
    assert sorted(c["slot"] for c in calls) == list(range(300))                    # each job logged exactly once
    assert len(server.batches) == 1 and len(server.batches["batch_1"]["payload"]["requests"]) == 300   # one wave, 8 threads
    out2, calls2, model2 = phase(True)                                             # the same command again
    assert len(server.batches) == 1 and len(calls2) == 300      # nothing sent, and still one record per job
    assert model2.client.cache_hits == 600                      # the queueing pass and the pool both read the cache
    out3, calls3, model3 = phase(False)                         # and without the flag: the same answers from the cache
    assert len(server.batches) == 1 and len(calls3) == 300 and model3.client.cache_hits == 300
    assert {j: (r["prompt_tokens"], r["completion_tokens"]) for j, r in out.items()} == \
           {j: (r["prompt_tokens"], r["completion_tokens"]) for j, r in out3.items()}


def test_a_call_asked_for_again_while_it_is_in_flight_is_not_sent_twice(tmp_path):
    from evo_blackboard.agents.batch_client import Deferred
    server = FakeBatchServer(polls_before_done=3)
    client = client_for(server, cache=str(tmp_path / "cache"))
    WaveGate(client).expect(10)
    client.defer = True
    for _ in range(2):                                                 # the same ten calls, queued twice
        for s in range(10):
            with pytest.raises(Deferred):
                client.complete_response("p", model_tag=MODEL, seed=s, num_predict=64)
    client.defer = False
    with ThreadPoolExecutor(10) as pool:                               # and then asked for in the ordinary way
        out = list(pool.map(lambda s: client.complete_response("p", model_tag=MODEL, seed=s, num_predict=64), range(10)))
    assert len(out) == 10 and len(server.batches) == 1 and len(server.batches["batch_1"]["payload"]["requests"]) == 10
    assert client.wait_deferred(timeout=10)["still_waiting"] == 0 and not client._inflight and not client._deferred


def test_evolution_waves_queue_every_generations_pools_once_and_each_phase_as_one_wave(tmp_path):
    """--defer-waves in the evolution: the pools of all generations go out together at the start; a generation's
    deliberations go out as one wave; nothing is sent twice."""
    from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
    from evo_blackboard.experiments.group_structure import initial_population
    from scripts.group_structure_evolution import LiveModel, draw_pools, evaluate, queue_pools_ahead
    task = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1, 0], [0, 1]], output=[[2, 0], [0, 2]])],
                   test_input=[[1, 1], [0, 0]], test_output=[[2, 2], [0, 0]])
    server = FakeBatchServer(answer=json.dumps({"output": [[2, 2], [0, 0]], "rationale": "recolor", "confidence": "high"}))
    model = LiveModel(MODEL, 64, None, 1.0, 1.0, extra_body={"top_p": None, "seed": None},
                      batch=dict(provider="anthropic", http=server, flush_seconds=0.15, max_hold_seconds=5.0, poll_seconds=0.01,
                                 tick_seconds=0.01, sleep=fast, cache=str(tmp_path / "cache")))
    gate = WaveGate(model.client).until_waited()          # each wave is queued whole before anything is sent
    assert queue_pools_ahead(model, [task], 1, seed=5, stages=["g0", "g1"], effort="medium") == 20
    calls: list[dict] = []
    kw = dict(seed=5, effort="medium", calls_log=calls, concurrency=4, defer_waves=True)
    pools0 = draw_pools(model, [task], 1, stage="g0", **kw)
    entries = [("selection", i, g) for i, g in enumerate(initial_population(5, 4, start="default"))]
    gate.until_waited()
    rows = evaluate(model, {task.problem_id: task}, pools0, entries, stage="g0", **kw)
    pools1 = draw_pools(model, [task], 1, stage="g1", **kw)
    sizes = [len(b["payload"]["requests"]) for b in server.batches.values()]
    deliberations = sum(r["deliberator_calls"] for r in rows)
    assert deliberations > 0 and sizes == [20, deliberations]          # one wave of pools for both generations, one of deliberations
    assert len(pools0[(task.problem_id, 0)]) == len(pools1[(task.problem_id, 0)]) == 10
    assert all(c["exact"] for p in (pools0, pools1) for c in p[(task.problem_id, 0)])
    assert len([c for c in calls if c["phase"] == "propose"]) == 20 and len([c for c in calls if c["phase"] == "deliberate"]) == deliberations
    assert not any(c["call_failed"] for c in calls)


# -- stragglers sent synchronously, and batches adopted by a restarted run ------------------------------------------

def _fake_sync(monkeypatch, sent):
    """Stand in for the synchronous endpoint: record each payload and answer it."""
    def post(self, payload):
        sent.append(payload)
        prompt = payload["messages"][0]["content"]
        return {"choices": [{"message": {"content": json.dumps({"echo": prompt, "via": "sync"})}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "cost": 0.002}}, 1
    monkeypatch.setattr(OpenAICompatibleAPIClient, "_post_payload", post)


def test_a_few_stragglers_go_through_the_synchronous_endpoint_and_a_wave_does_not(tmp_path, monkeypatch):
    sent: list[dict] = []
    _fake_sync(monkeypatch, sent)
    ledger = tmp_path / "ledger.jsonl"
    server = FakeBatchServer()
    client = client_for(server, cache=str(tmp_path / "cache"), sync_below=5, max_requests=20, ledger=str(ledger))
    ask2 = lambda s: client.complete_response(f"p{s}", model_tag=MODEL, temperature=1.0, seed=s, num_predict=64,  # noqa: E731
                                              extra_body={"top_p": None, "seed": None})
    gate = WaveGate(client).expect(25)
    with ThreadPoolExecutor(25) as pool:                                # a wave of 25: batches of 20 and 5, nothing synchronous
        wave = list(pool.map(ask2, range(25)))
    assert sorted(len(b["payload"]["requests"]) for b in server.batches.values()) == [5, 20] and not sent
    assert all("via" not in json.loads(a.text) for a in wave)
    gate.expect(3)
    with ThreadPoolExecutor(3) as pool:                                 # three retries afterwards: sent synchronously
        late = list(pool.map(ask2, range(100, 103)))
    assert len(server.batches) == 2 and len(sent) == 3
    assert all(json.loads(a.text)["via"] == "sync" for a in late)
    payload = sent[0]
    assert payload["model"] == MODEL and payload["provider"] == {"order": ["anthropic"], "allow_fallbacks": False}
    assert "top_p" not in payload and "seed" not in payload and payload["max_tokens"] == 64 and payload["temperature"] == 1.0
    assert client.complete_response("p100", model_tag=MODEL, temperature=1.0, seed=100, num_predict=64,
                                    extra_body={"top_p": None, "seed": None}).text == late[0].text and len(sent) == 3   # cached
    wait_until(lambda: len(ledger_events(ledger, "finished")) == 3, "the two batches and the stragglers in the ledger")
    sync = [e for e in ledger_events(ledger, "finished") if e["status"] == "sync"]
    assert len(sync) == 1 and sync[0]["n"] == 3 and sync[0]["cost"] == pytest.approx(0.006)


def test_a_restarted_run_adopts_the_batches_already_in_the_queue(tmp_path):
    """The first run queues a wave and stops. The same command, run again, must wait for that wave and send nothing."""
    from evo_blackboard.agents.batch_client import Deferred
    cache = str(tmp_path / "cache")
    server = FakeBatchServer(polls_before_done=10 ** 9)                 # the batch stays in progress for now
    first = client_for(server, cache=cache, sync_below=5)
    WaveGate(first).expect(30)                                          # the wave is queued whole before it is sent
    first.defer = True
    for s in range(30):
        with pytest.raises(Deferred):
            first.complete_response("p", model_tag=MODEL, seed=s, num_predict=64)
    wait_for_record(cache, 30)                                          # wait until the wave has been submitted
    assert len(server.batches) == 1 and len(server.batches["batch_1"]["payload"]["requests"]) == 30
    second = client_for(server, cache=cache, sync_below=5)              # "the same command, run again"
    second.defer = True
    for s in range(30):
        with pytest.raises(Deferred):
            second.complete_response("p", model_tag=MODEL, seed=s, num_predict=64)
    second.defer = False
    assert second.dispatcher(MODEL)._counter == 0                       # every call joined the adopted batch: none was queued
    threading.Event().wait(0.5)
    assert len(server.batches) == 1                                     # nothing was sent a second time
    server.polls_before_done = 0                                        # the queue moves at last
    out = [second.complete_response("p", model_tag=MODEL, seed=s, num_predict=64) for s in range(30)]
    assert len(out) == 30 and all(json.loads(o.text)["echo"] == "p" for o in out) and len(server.batches) == 1
    assert second.wait_deferred(timeout=30)["still_waiting"] == 0


def test_a_tiny_unfinished_batch_is_not_waited_for(tmp_path, monkeypatch):
    """An earlier run's batch of three retries is still queued. The restarted run sends those three as stragglers."""
    sent: list[dict] = []
    _fake_sync(monkeypatch, sent)
    from evo_blackboard.agents.batch_client import Deferred
    cache = str(tmp_path / "cache")
    server = FakeBatchServer(polls_before_done=10 ** 9)
    first = client_for(server, cache=cache)                             # the earlier run had no straggler rule
    WaveGate(first).expect(3)
    first.defer = True
    for s in range(3):
        with pytest.raises(Deferred):
            first.complete_response("p", model_tag=MODEL, seed=s, num_predict=64)
    wait_for_record(cache, 3)
    second = client_for(server, cache=cache, sync_below=5)
    with ThreadPoolExecutor(3) as pool:
        out = list(pool.map(lambda s: second.complete_response("p", model_tag=MODEL, seed=s, num_predict=64), range(3)))
    assert len(sent) == 3 and len(server.batches) == 1 and all(json.loads(o.text)["via"] == "sync" for o in out)
    server.polls_before_done = 0                                        # let the earlier run's watcher finish
