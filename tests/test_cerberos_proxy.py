"""The Cerberos proxy against stand-in model servers: routing, the cap, failover, the answer cache, and the
repository's own client talking through it."""
from __future__ import annotations
import json, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.cerberos import vllm_metrics
from scripts.cerberos.proxy import Router, cache_file, serve, sticky_key


class FakeServer:
    """A stand-in for one vLLM server: answers every chat request after `delay` seconds and counts what it saw."""
    def __init__(self, delay: float = 0.0, broken: bool = False, tokens: int = 100) -> None:
        self.delay, self.broken, self.tokens = delay, broken, tokens
        self.seen: list[dict] = []; self.inflight = 0; self.max_inflight = 0; self.generated = 0; self.lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): return

            def _send(self, status, data, ctype="application/json"):
                self.send_response(status); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data)

            def do_GET(self):   # noqa: N802
                if self.path == "/metrics":
                    with outer.lock:
                        text = (f'# HELP x\nvllm:num_requests_running{{model_name="m"}} {outer.inflight}.0\nvllm:num_requests_waiting{{model_name="m"}} 0.0\n'
                                f'vllm:kv_cache_usage_perc{{model_name="m"}} 0.25\nvllm:generation_tokens_total{{model_name="m"}} {outer.generated}.0\n')
                    self._send(200, text.encode(), "text/plain")
                else:
                    self._send(200, json.dumps({"data": [{"id": "m"}]}).encode())

            def do_POST(self):   # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if outer.broken:
                    self._send(500, b'{"error": "down"}'); return
                with outer.lock:
                    outer.seen.append(body); outer.inflight += 1; outer.max_inflight = max(outer.max_inflight, outer.inflight)
                time.sleep(outer.delay)
                with outer.lock:
                    outer.inflight -= 1; outer.generated += outer.tokens
                self._send(200, json.dumps({"choices": [{"message": {"content": json.dumps({"output": [[1]], "rationale": "r", "confidence": "high"})},
                                                         "finish_reason": "stop"}],
                                            "usage": {"prompt_tokens": 50, "completion_tokens": outer.tokens}}).encode())
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H); self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


def post(base: str, prompt: str, seed: int | None = 1, path: str = "/v1/chat/completions"):
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}], "max_tokens": 64}
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": "Bearer k"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read()), dict(r.headers)


def start(backends, **kw):
    server, router, stop = serve("127.0.0.1:0", [b.url for b in backends], status_seconds=0, log=lambda m: None, **kw)
    return f"http://127.0.0.1:{server.server_address[1]}", router, server


def test_one_task_stays_on_one_server_and_tasks_spread():
    servers = [FakeServer() for _ in range(4)]; base, router, _ = start(servers)
    for i in range(8):
        post(base, "TASK-A " + "x" * 1200 + f" tail {i}", seed=i)      # same first 1,000 characters
    assert sorted(len(s.seen) for s in servers) == [0, 0, 0, 8]
    for t in range(200):
        post(base, f"TASK-{t} " + "y" * 1200, seed=t)
    assert all(len(s.seen) >= 20 for s in servers)                          # different tasks use every server (about 50 each)


def test_a_busy_server_hands_its_task_to_the_least_busy_one():
    r = Router(["a", "b", "c"], slack=2)
    home = r.acquire("task")
    for _ in range(2):
        assert r.acquire("task") is home                                    # within the slack the task stays home
    other = r.acquire("task")
    assert other is not home and other.inflight == 1                        # past it, the next server in the task's order
    r.release(home, True); r.release(home, True)
    assert r.acquire("task") is home


def test_the_cap_holds_and_everything_waiting_is_served():
    servers = [FakeServer(delay=0.15) for _ in range(2)]; base, router, _ = start(servers, cap=2)
    with ThreadPoolExecutor(12) as ex:
        out = list(ex.map(lambda i: post(base, f"T{i % 3} " + "z" * 1100, seed=i)[0], range(12)))
    assert len(out) == 12 and all(s.max_inflight <= 2 for s in servers) and sum(len(s.seen) for s in servers) == 12
    snap = router.snapshot()
    assert snap["routed"] == 12 and snap["max_wait_seconds"] > 0 and sum(b["tokens_out"] for b in snap["backends"]) == 1200


def test_a_failing_server_is_skipped_and_left_alone():
    bad, good = FakeServer(broken=True), FakeServer(); base, router, _ = start([bad, good], cooldown=60)
    for i in range(40):                                                    # enough tasks that some task's own server is the bad one
        body, _ = post(base, f"task {i} " + "q" * 1100, seed=i)
        assert body["choices"][0]["finish_reason"] == "stop"
    assert len(good.seen) == 40
    snap = {b["url"]: b for b in router.snapshot()["backends"]}
    assert snap[bad.url]["down"] and snap[bad.url]["failed"] == 1 and snap[good.url]["done"] == 40   # asked once, then avoided


def test_no_server_at_all_is_an_error_not_a_hang():
    bad = FakeServer(broken=True); base, _, _ = start([bad], retries=1)
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base, "anything")
    assert e.value.code == 502


def test_the_answer_cache_returns_a_seeded_request_and_never_an_unseeded_one(tmp_path):
    s = FakeServer(); base, router, _ = start([s], cache=str(tmp_path / "cache"))
    first, h1 = post(base, "task one", seed=7); again, h2 = post(base, "task one", seed=7)
    assert first == again and len(s.seen) == 1 and h2.get("X-Proxy-Cache") == "hit" and "X-Proxy-Cache" not in h1
    post(base, "task one", seed=8); assert len(s.seen) == 2                # another seed is another call
    post(base, "task one", seed=None); post(base, "task one", seed=None)
    assert len(s.seen) == 4 and router.snapshot()["cache_hits"] == 1       # no seed: both go to the model
    assert cache_file(None, "/v1/chat/completions", b'{"seed": 1}') is None
    assert sticky_key(b"not json", 10) == sticky_key(b"not json", 10)


def test_this_repositorys_client_works_through_the_proxy(monkeypatch):
    from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
    from scripts.group_structure_evolution import LiveModel
    monkeypatch.setenv("LOCAL_KEY", "unused")
    s = FakeServer(); base, _, _ = start([s])
    task = ArcTask(task_id="t", train_pairs=[ArcPair(input=[[1]], output=[[1]])], test_input=[[1]], test_output=[[1]])
    model = LiveModel("m", 64, None, 1.0, 1.0, endpoint=base + "/v1/chat/completions", api_key_env="LOCAL_KEY",
                      extra_body={"reasoning": None, "chat_template_kwargs": {"enable_thinking": True}})
    schema = {"type": "object", "properties": {"output": {"type": "array"}}, "required": ["output"]}
    text, p, c = model.complete(task, "solve this", 123, schema, "medium")
    assert json.loads(text)["output"] == [[1]] and (p, c) == (50, 100)
    sent = s.seen[0]
    assert sent["seed"] == 123 and sent["temperature"] == 1.0 and sent["chat_template_kwargs"] == {"enable_thinking": True} and "reasoning" not in sent


def test_metrics_are_read_under_old_and_new_names():
    new = vllm_metrics.summary(vllm_metrics.parse('vllm:kv_cache_usage_perc{m="a"} 0.5\nvllm:num_requests_running{m="a"} 3.0\nvllm:generation_tokens_total{m="a"} 10\nvllm:generation_tokens_total{m="b"} 5\n'))
    old = vllm_metrics.summary(vllm_metrics.parse("# TYPE x gauge\nvllm:gpu_cache_usage_perc 0.75\nvllm:num_requests_waiting 4\n"))
    assert new == {"running": 3.0, "kv_usage": 0.5, "generated_tokens": 15.0} and old == {"waiting": 4.0, "kv_usage": 0.75}
    assert vllm_metrics.metrics_url("http://h:8001/v1/chat/completions") == vllm_metrics.metrics_url("http://h:8001/") == "http://h:8001/metrics"
    s = FakeServer(); assert vllm_metrics.scrape(s.url)["kv_usage"] == 0.25 and vllm_metrics.scrape("http://127.0.0.1:9") is None


# ---- the throughput benchmark and the client's time limit

def test_benchmark_steps_up_the_load_and_reads_the_servers_counters():
    from scripts.cerberos.bench import run
    s = FakeServer(delay=0.05, tokens=100); n = {"i": 0}

    def jobs():
        n["i"] += 1; return n["i"]

    def call(i):
        body, _ = post(s.url, f"task {i % 5}", seed=i)
        return True, body["usage"]["completion_tokens"]
    res = run(call, jobs, [4, 2], warmup=0.2, window=0.8, metrics_urls=[s.url], sample_every=0.2, say=lambda m: None)
    two, four = res["levels"]
    assert (two["in_flight"], four["in_flight"]) == (2, 4)                             # run in rising order
    assert two["answers_finished"] > 5 and four["tokens_per_second_from_servers"] > 1.2 * two["tokens_per_second_from_servers"]
    assert two["tokens_per_second"] == two["tokens_per_second_from_servers"] and two["mean_tokens_per_answer"] == 100
    assert two["kv_cache_usage_max"] == 0.25 and two["share_over_limit"] == 0.0 and s.max_inflight == 4
    assert res["advice"]["lowest_level_at_95_percent_of_best"] == 4


def test_benchmark_advice_names_the_knee_and_the_level_that_fits_the_time_limit():
    from scripts.cerberos.bench import advice
    rows = [{"in_flight": 8, "tokens_per_second": 300.0, "seconds_per_answer_p90": 400.0, "mean_tokens_per_answer": 9000},
            {"in_flight": 16, "tokens_per_second": 540.0, "seconds_per_answer_p90": 700.0, "mean_tokens_per_answer": 9000},
            {"in_flight": 32, "tokens_per_second": 560.0, "seconds_per_answer_p90": 1300.0, "mean_tokens_per_answer": 9000, "servers_waiting_mean": 0.0},
            {"in_flight": 64, "tokens_per_second": 555.0, "seconds_per_answer_p90": 2600.0, "mean_tokens_per_answer": 9000, "servers_waiting_mean": 30.0}]
    a = advice(rows, 900.0)
    assert a["lowest_level_at_95_percent_of_best"] == 16 and a["highest_level_with_nine_in_ten_answers_inside_the_limit"] == 16
    assert a["levels_where_servers_held_requests_in_line"] == [64] and a["answers_per_day_at_best"] == round(560 * 86400 / 9000)


def test_the_clients_time_limit_is_900_seconds_unless_set(monkeypatch):
    from scripts.group_structure_evolution import LiveModel
    monkeypatch.setenv("LOCAL_KEY", "unused"); monkeypatch.delenv("EVO_HTTP_TIMEOUT", raising=False)
    # Use valid local sampling so this test isolates the transport timeout.
    assert LiveModel("m", 64, temperature=1.0, endpoint="http://127.0.0.1:9/v1/chat/completions", api_key_env="LOCAL_KEY").client.timeout == 900
    monkeypatch.setenv("EVO_HTTP_TIMEOUT", "3600")
    assert LiveModel("m", 64, temperature=1.0, endpoint="http://127.0.0.1:9/v1/chat/completions", api_key_env="LOCAL_KEY").client.timeout == 3600
