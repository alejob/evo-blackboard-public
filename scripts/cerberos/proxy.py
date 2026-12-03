"""One queue in front of several model servers (for Cerberos: eight vLLM servers, one per GPU).

Every experiment script keeps its single --endpoint and points it here. The proxy then
  - sends each request to one of the servers, so all GPUs work on whatever is next and none sits idle because "its"
    task list finished first;
  - keeps requests about the same task on the same server when it can (the key is the first --sticky-chars characters
    of the prompt, which covers the instructions and the start of the task), so the server's prefix cache is reused:
    all agents answering one task, and all deciders of one board, share most or all of their prompt;
  - never has more than --cap requests in flight on one server; the rest wait here, in one line, and go to the first
    server with room. Set --cap from scripts/cerberos/bench.py;
  - with --cache DIR, stores every answer on disk under the hash of the request. A request is the model, the prompt,
    the seed and the settings, so the same request is the same call: a run that is restarted, or rerun with the same
    seeds, gets its finished answers back at once and only the missing ones reach a GPU. Requests without a seed are
    never cached;
  - retries a request on another server if its server fails, and leaves a failing server alone for a while;
  - prints a status line every minute: requests in flight and waiting, tokens per second, cache hits, and, where the
    servers expose /metrics, how many requests each is running and holding and how full its KV cache is.

It forwards requests and answers unchanged and only handles ordinary (non-streaming) calls, which is all this
repository makes. Standard library only.

  python scripts/cerberos/proxy.py --listen 0.0.0.0:9000 \
      --backends http://node1:8001,http://node1:8002,...,http://node1:8008 --cap 24 --cache runs/gemma_cache
  ... then in every run:  --endpoint http://<proxy host>:9000/v1/chat/completions

GET /proxy/status returns the counters as JSON."""
from __future__ import annotations

import argparse, hashlib, http.client, json, os, pathlib, sys, threading, time, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.cerberos import vllm_metrics


class Backend:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")
        self.inflight = 0; self.done = 0; self.failed = 0
        self.tokens_out = 0; self.tokens_in = 0; self.cached_prompt_tokens = 0
        self.down_until = 0.0


class Router:
    """Which server gets the next request. All state is guarded by one condition variable."""
    def __init__(self, urls: list[str], cap: int = 0, slack: int = 2, cooldown: float = 30.0, clock=time.time) -> None:
        if not urls:
            raise ValueError("at least one backend is needed")
        self.backends = [Backend(u) for u in urls]
        self.cap, self.slack, self.cooldown, self.clock = cap, slack, cooldown, clock
        self.cv = threading.Condition()
        self.waiting = 0; self.wait_seconds = 0.0; self.max_wait = 0.0; self.cache_hits = 0; self.sticky_kept = 0; self.routed = 0

    @staticmethod
    def weight(key: str, url: str) -> int:
        return int.from_bytes(hashlib.sha256(f"{key}|{url}".encode()).digest()[:8], "big")

    def choose(self, key: str, exclude: tuple = ()) -> Backend | None:
        """Call with the lock held. Servers are tried in the key's own fixed order (rendezvous hashing), so one task
        keeps landing on the same server; a server is passed over when it is full, down, or more than `slack`
        requests busier than the least busy one."""
        now = self.clock()
        open_ = [b for b in self.backends if b not in exclude and b.down_until <= now and (self.cap <= 0 or b.inflight < self.cap)]
        if not open_:
            return None
        low = min(b.inflight for b in open_)
        order = sorted(open_, key=lambda b: -self.weight(key, b.url))
        pick = next(b for b in order if b.inflight - low <= self.slack)
        self.sticky_kept += pick is order[0] and len(open_) > 1
        return pick

    def acquire(self, key: str, exclude: tuple = (), give_up_after: float | None = None) -> Backend | None:
        t0 = self.clock()
        with self.cv:
            self.waiting += 1
            try:
                while True:
                    b = self.choose(key, exclude)
                    if b is not None:
                        b.inflight += 1; self.routed += 1
                        w = self.clock() - t0; self.wait_seconds += w; self.max_wait = max(self.max_wait, w)
                        return b
                    if all(x in exclude for x in self.backends) or (give_up_after is not None and self.clock() - t0 > give_up_after):
                        return None
                    self.cv.wait(1.0)
            finally:
                self.waiting -= 1

    def release(self, b: Backend, ok: bool, usage: dict | None = None) -> None:
        with self.cv:
            b.inflight -= 1
            if ok:
                b.done += 1
                u = usage or {}
                b.tokens_out += int(u.get("completion_tokens") or 0); b.tokens_in += int(u.get("prompt_tokens") or 0)
                b.cached_prompt_tokens += int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
            else:
                b.failed += 1; b.down_until = self.clock() + self.cooldown
            self.cv.notify_all()

    def snapshot(self) -> dict:
        with self.cv:
            now = self.clock()
            return {"waiting": self.waiting, "routed": self.routed, "cache_hits": self.cache_hits, "sticky_kept": self.sticky_kept,
                    "mean_wait_seconds": round(self.wait_seconds / self.routed, 2) if self.routed else 0.0, "max_wait_seconds": round(self.max_wait, 1),
                    "backends": [{"url": b.url, "inflight": b.inflight, "done": b.done, "failed": b.failed, "tokens_out": b.tokens_out,
                                  "tokens_in": b.tokens_in, "cached_prompt_tokens": b.cached_prompt_tokens, "down": b.down_until > now}
                                 for b in self.backends]}


def sticky_key(body: bytes, chars: int) -> str:
    """The start of the first message's text (the instructions and the beginning of the task)."""
    try:
        content = json.loads(body)["messages"][0]["content"]
        if isinstance(content, list):
            content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        return str(content)[:chars]
    except Exception:  # noqa: BLE001
        return hashlib.sha256(body[:4096]).hexdigest()


def cache_file(cache: pathlib.Path | None, path: str, body: bytes) -> pathlib.Path | None:
    """Where this request's answer is kept, or None when it must not be cached (no cache, or no seed in the request)."""
    if cache is None:
        return None
    try:
        if json.loads(body).get("seed") is None:
            return None
    except Exception:  # noqa: BLE001
        return None
    h = hashlib.sha256(path.encode() + b"\n" + body).hexdigest()
    return cache / h[:2] / f"{h}.json"


def make_handler(router: Router, cache: pathlib.Path | None, sticky_chars: int, upstream_timeout: float, retries: int, log):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:   # the status line replaces per-request logging
            return

        def _send(self, status: int, payload: bytes, extra: dict | None = None) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers(); self.wfile.write(payload)
            except (BrokenPipeError, ConnectionError):
                pass   # the caller gave up waiting; a cached answer is still on disk for its next try
            self.close_connection = True

        def _forward(self, b: Backend, method: str, body: bytes | None) -> tuple[int, bytes]:
            headers = {k: v for k, v in self.headers.items() if k.lower() in ("authorization", "content-type", "accept")}
            req = urllib.request.Request(b.url + self.path, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=upstream_timeout) as r:
                    return r.status, r.read()
            except urllib.error.HTTPError as exc:
                return exc.code, exc.read()

        def do_GET(self) -> None:   # noqa: N802
            if self.path.rstrip("/") == "/proxy/status":
                self._send(200, json.dumps(router.snapshot(), indent=1).encode()); return
            for b in router.backends:
                try:
                    status, data = self._forward(b, "GET", None)
                    self._send(status, data); return
                except Exception:  # noqa: BLE001
                    continue
            self._send(502, json.dumps({"error": {"message": "no model server answered"}}).encode())

        def do_POST(self) -> None:   # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            f = cache_file(cache, self.path, body)
            if f is not None and f.exists():
                with router.cv:
                    router.cache_hits += 1
                self._send(200, f.read_bytes(), {"X-Proxy-Cache": "hit"}); return
            key = sticky_key(body, sticky_chars); tried: tuple = (); last = "no model server is available"
            for _ in range(retries + 1):
                b = router.acquire(key, tried)
                if b is None:
                    break
                try:
                    status, data = self._forward(b, "POST", body)
                except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, OSError) as exc:
                    router.release(b, False); tried += (b,); last = f"{b.url}: {type(exc).__name__}: {exc}"
                    log(f"server failed, request moved on: {last}"[:300]); continue
                if status >= 500:
                    router.release(b, False); tried += (b,); last = f"{b.url}: HTTP {status}"
                    log(f"server failed, request moved on: {last}"); continue
                usage = None
                if status == 200:
                    try:
                        usage = json.loads(data).get("usage")
                    except Exception:  # noqa: BLE001
                        usage = None
                    if f is not None:
                        f.parent.mkdir(parents=True, exist_ok=True)
                        tmp = f.with_suffix(f".tmp{threading.get_ident()}"); tmp.write_bytes(data); os.replace(tmp, f)
                router.release(b, True, usage)
                self._send(status, data, {"X-Proxy-Backend": b.url}); return
            self._send(502, json.dumps({"error": {"message": f"proxy: {last}"}}).encode())
    return Handler


def status_loop(router: Router, seconds: float, log, stop: threading.Event) -> None:
    last_out, last_t = 0, time.time()
    while not stop.wait(seconds):
        s = router.snapshot(); now = time.time()
        out = sum(b["tokens_out"] for b in s["backends"])
        rate = (out - last_out) / max(1e-9, now - last_t); last_out, last_t = out, now
        parts = []
        for i, b in enumerate(s["backends"]):
            m = vllm_metrics.scrape(b["url"]) or {}
            extra = "".join(f" {k}={m[k]:.2f}" if k == "kv_usage" else f" {k}={int(m[k])}" for k in ("running", "waiting", "kv_usage") if k in m)
            parts.append(f"[{i}{' DOWN' if b['down'] else ''} in_flight={b['inflight']} done={b['done']} failed={b['failed']}{extra}]")
        log(f"in_flight={sum(b['inflight'] for b in s['backends'])} waiting_here={s['waiting']} finished_tokens_per_s={rate:.0f} "
            f"cache_hits={s['cache_hits']} mean_wait={s['mean_wait_seconds']}s max_wait={s['max_wait_seconds']}s " + " ".join(parts))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 2048


def serve(listen: str, backends: list[str], *, cap: int = 0, slack: int = 2, cache: str | None = None, sticky_chars: int = 1000,
          upstream_timeout: float = 7200.0, retries: int = 2, cooldown: float = 30.0, status_seconds: float = 60.0, log=None):
    """Start the proxy in background threads; returns (server, router, stop). server.server_address has the port."""
    log = log or (lambda m: print(time.strftime("%Y-%m-%d %H:%M:%S ") + m, flush=True))
    host, _, port = listen.rpartition(":")
    router = Router(backends, cap=cap, slack=slack, cooldown=cooldown)
    cache_dir = pathlib.Path(cache) if cache else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    server = Server((host or "0.0.0.0", int(port)), make_handler(router, cache_dir, sticky_chars, upstream_timeout, retries, log))
    stop = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if status_seconds > 0:
        threading.Thread(target=status_loop, args=(router, status_seconds, log, stop), daemon=True).start()
    return server, router, stop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--listen", default="0.0.0.0:9000")
    ap.add_argument("--backends", required=True, help="comma-separated server addresses, e.g. http://node:8001,http://node:8002")
    ap.add_argument("--cap", type=int, default=0, help="most requests in flight on one server (0 = no limit); take it from bench.py")
    ap.add_argument("--slack", type=int, default=2, help="how much busier than the least busy server a task's own server may be before the task goes elsewhere")
    ap.add_argument("--cache", default=None, help="folder for finished answers (seeded requests only)")
    ap.add_argument("--sticky-chars", type=int, default=1000)
    ap.add_argument("--upstream-timeout", type=float, default=7200.0, help="seconds to wait for a server's answer")
    ap.add_argument("--retries", type=int, default=2, help="other servers to try when one fails")
    ap.add_argument("--cooldown", type=float, default=30.0, help="seconds a failed server is left alone")
    ap.add_argument("--status-seconds", type=float, default=60.0)
    a = ap.parse_args()
    backends = [b.strip() for b in a.backends.split(",") if b.strip()]
    server, router, stop = serve(a.listen, backends, cap=a.cap, slack=a.slack, cache=a.cache, sticky_chars=a.sticky_chars,
                                 upstream_timeout=a.upstream_timeout, retries=a.retries, cooldown=a.cooldown, status_seconds=a.status_seconds)
    print(f"proxy listening on {a.listen} for {len(backends)} servers; cap {a.cap or 'none'}; cache {a.cache or 'off'}", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        stop.set(); server.shutdown()


if __name__ == "__main__":
    main()
