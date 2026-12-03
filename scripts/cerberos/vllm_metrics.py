"""Reading a vLLM server's /metrics page (Prometheus text). Metric names changed between vLLM versions, so each value
is looked up by the names it has had. Used by scripts/cerberos/proxy.py and scripts/cerberos/bench.py."""
from __future__ import annotations
import urllib.request

NAMES = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    "kv_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "generated_tokens": ("vllm:generation_tokens_total", "vllm:generation_tokens"),
    "prompt_tokens": ("vllm:prompt_tokens_total", "vllm:prompt_tokens"),
    "prefix_queries": ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries", "vllm:gpu_prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries"),
    "prefix_hits": ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits", "vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits"),
}


def parse(text: str) -> dict[str, float]:
    """Every sample on the page, summed over its label sets: {metric name: value}."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        head, _, value = line.rpartition(" ")
        name = head.split("{", 1)[0].strip()
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def summary(samples: dict[str, float]) -> dict[str, float]:
    """The values this project reads, under stable keys; a value the server does not report is left out."""
    out = {}
    for key, names in NAMES.items():
        for n in names:
            if n in samples:
                out[key] = samples[n]; break
    return out


def metrics_url(base: str) -> str:
    """http://host:8001/v1/chat/completions, http://host:8001/v1 or http://host:8001 -> http://host:8001/metrics"""
    base = base.rstrip("/")
    for tail in ("/v1/chat/completions", "/v1", "/metrics"):
        if base.endswith(tail):
            base = base[: -len(tail)]
    return base + "/metrics"


def scrape(base: str, timeout: float = 5.0) -> dict[str, float] | None:
    try:
        with urllib.request.urlopen(metrics_url(base), timeout=timeout) as r:
            return summary(parse(r.read().decode("utf-8", "replace")))
    except Exception:  # noqa: BLE001 - a server without /metrics is not an error for the caller
        return None
