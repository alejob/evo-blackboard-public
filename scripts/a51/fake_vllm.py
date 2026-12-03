"""A51 (registration: docs/exploratory_a51_owned_hardware_2026-11-05.md): a stand-in for one vLLM server on one GPU, for the
offline tests and --mode fake. Standard library only; no model, no GPU.

It answers vLLM's OpenAI-compatible POST /v1/chat/completions and serves GET /health and GET /metrics under vLLM's
metric names (scripts/cerberos/vllm_metrics.py reads them). The GPU is shared the way a batching server shares it: with
m requests running, the server writes rate(m) tokens a second in all, split evenly among them; at most `max_running` run
at once and the rest wait in line, first come first served (vLLM's KV-cache limit). A request's length is drawn from its
seed: a solo answer (a proposer, or a conversation's first round) 3,000 to 14,000 tokens, a deliberator 2,000 to
12,000, a later conversation round 800 to 3,000. `speed` multiplies every rate, so a test runs in milliseconds.

The default rate(m) = 603 m / (m + 25.3) passes through the October benchmark's two unsaturated points (145 tokens a
second with 8 running, 215 with 14; docs/cerberos_single_gpu_benchmark_2026-10-19.md); it is only a stand-in.

    python scripts/a51/fake_vllm.py --port 18431 [--speed 1]"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def october_rate(m: int) -> float:
    return 603.0 * m / (m + 25.3) if m > 0 else 0.0


def default_answer(body: dict, rng: random.Random) -> str:
    return json.dumps({"output": [[0]], "rationale": "fake", "confidence": "medium"})


class FakeGPU:
    """The shared GPU: requests in line and running, advanced by one scheduler thread."""

    def __init__(self, rate=october_rate, max_running: int = 14, speed: float = 1.0, tick: float = 0.002) -> None:
        self.rate, self.max_running, self.speed, self.tick = rate, max_running, speed, tick
        self.lock = threading.Lock(); self.running: list[dict] = []; self.waiting: list[dict] = []
        self.generated = 0.0; self.prompt_tokens = 0; self.stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, need: int, prompt_tokens: int) -> dict:
        job = {"need": need, "done": 0.0, "event": threading.Event()}
        with self.lock:
            self.waiting.append(job); self.prompt_tokens += prompt_tokens
            self._admit()
        return job

    def _admit(self) -> None:
        while self.waiting and len(self.running) < self.max_running:
            self.running.append(self.waiting.pop(0))

    def _loop(self) -> None:
        last = time.monotonic()
        while not self.stop.wait(self.tick):
            now = time.monotonic(); dt = now - last; last = now
            with self.lock:
                m = len(self.running)
                if not m:
                    continue
                each = self.rate(m) * self.speed * dt / m
                for job in self.running:
                    step = min(each, job["need"] - job["done"])
                    job["done"] += step; self.generated += step
                finished = [j for j in self.running if j["done"] >= j["need"] - 1e-9]
                self.running = [j for j in self.running if j not in finished]
                self._admit()
            for j in finished:
                j["event"].set()

    def metrics(self) -> str:
        with self.lock:
            run, wait, gen, prm = len(self.running), len(self.waiting), self.generated, self.prompt_tokens
        lab = '{model_name="fake"}'
        return "\n".join(["# HELP fake vLLM counters", f"vllm:num_requests_running{lab} {run}", f"vllm:num_requests_waiting{lab} {wait}",
                          f"vllm:kv_cache_usage_perc{lab} {min(1.0, run / self.max_running):.4f}",
                          f"vllm:generation_tokens_total{lab} {gen:.1f}", f"vllm:prompt_tokens_total{lab} {prm}"]) + "\n"


def tokens_for(body: dict, rng: random.Random) -> int:
    msgs = body.get("messages") or []
    if any(m.get("role") == "assistant" for m in msgs):
        return rng.randint(800, 3000)
    first = str((msgs[0] if msgs else {}).get("content", ""))
    return rng.randint(2000, 12000) if "## Proposal " in first else rng.randint(3000, 14000)


class FakeServer:
    """One fake vLLM server on a port. `answer(body, rng) -> text` writes the reply; `fail_every` > 0 makes every n-th
    request end at the length limit (finish_reason "length", as a real length-out). `requests` keeps every request body."""

    def __init__(self, port: int = 0, *, answer=default_answer, speed: float = 1.0, max_running: int = 14, rate=october_rate,
                 fail_every: int = 0, served_model: str = "fake-gemma") -> None:
        self.gpu = FakeGPU(rate, max_running, speed); self.answer, self.fail_every = answer, fail_every
        self.served_model = served_model; self.requests: list[dict] = []; self.count = itertools.count(1)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: D401 - quiet
                pass

            def _send(self, code: int, payload: str, ctype: str = "application/json") -> None:
                data = payload.encode()
                self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                if self.path == "/health":
                    self._send(200, "{}")
                elif self.path == "/metrics":
                    self._send(200, outer.gpu.metrics(), "text/plain")
                else:
                    self._send(404, json.dumps({"error": "not found"}))

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path != "/v1/chat/completions":
                    return self._send(404, json.dumps({"error": "not found"}))
                n = next(outer.count)
                outer.requests.append(body)
                rng = random.Random(int(body.get("seed") or 0))
                need = tokens_for(body, rng); prompt = sum(len(str(m.get("content", ""))) // 4 for m in body.get("messages") or [])
                job = outer.gpu.submit(need, prompt); job["event"].wait()
                length = bool(outer.fail_every) and n % outer.fail_every == 0
                text = '{"output": [[' if length else outer.answer(body, rng)
                reply = {"id": f"chatcmpl-fake-{n}", "object": "chat.completion", "model": outer.served_model,
                         "choices": [{"index": 0, "finish_reason": "length" if length else "stop",
                                      "message": {"role": "assistant", "content": text, "reasoning_content": "fake thinking"}}],
                         "usage": {"prompt_tokens": prompt, "completion_tokens": need, "total_tokens": prompt + need}}
                self._send(200, json.dumps(reply))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.endpoint = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeServer":
        self.thread.start(); return self

    def __exit__(self, *exc) -> None:
        self.close()

    def start(self) -> "FakeServer":
        self.thread.start(); return self

    def close(self) -> None:
        self.httpd.shutdown(); self.httpd.server_close(); self.gpu.stop.set()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--max-running", type=int, default=14)
    ap.add_argument("--served-model-name", default="fake-gemma")
    a = ap.parse_args()
    server = FakeServer(a.port, speed=a.speed, max_running=a.max_running, served_model=a.served_model_name)
    print(f"fake vLLM on {server.endpoint}", flush=True)
    server.httpd.serve_forever()


if __name__ == "__main__":
    main()
