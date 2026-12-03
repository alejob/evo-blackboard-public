"""Timestamped per-replica and aggregate throughput from vLLM counters."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import threading
import time
import urllib.request


def token_counts(metrics: str) -> dict[str, float]:
    counts = {"prompt_tokens": 0.0, "generation_tokens": 0.0}
    seen = set()
    pattern = re.compile(r'^vllm:(prompt_tokens|generation_tokens)_total(?:\{[^\n]*\})?\s+([\d.eE+-]+)(?:\s+\d+)?$')
    for line in metrics.splitlines():
        match = pattern.match(line)
        if match:
            key = match[1]
            counts[key] += float(match[2])
            seen.add(key)
    if seen != set(counts):
        raise ValueError("vLLM prompt/generation counters missing")
    return counts


def rates(before: dict, after: dict, elapsed: float) -> dict[str, float]:
    if elapsed <= 0 or any(after[k] < before[k] for k in after):
        raise ValueError("Counter reset or invalid sampling interval")
    return {key: (after[key] - before[key]) / elapsed for key in after}


class ThroughputRecorder:
    def __init__(self, path: Path, ports: list[int], *, interval: float = 10):
        self.ports = ports
        self.interval = interval
        self.handle = path.open("x", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=[
            "unix_seconds", "replica", "prompt_tokens_total", "generation_tokens_total",
            "prompt_tokens_per_second", "generation_tokens_per_second", "error"])
        self.writer.writeheader()
        self.previous = {}
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.loop, name="vllm-throughput", daemon=True)

    def sample(self):
        totals = {"prompt_tokens": 0.0, "generation_tokens": 0.0}
        total_rates = {"prompt_tokens": 0.0, "generation_tokens": 0.0}
        complete = True
        all_rates = True
        for port in self.ports:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2) as response:
                    counts = token_counts(response.read().decode())
                now = time.monotonic()
                previous = self.previous.get(port)
                rate = rates(previous[1], counts, now - previous[0]) if previous else None
                self.previous[port] = (now, counts)
                self.writer.writerow({"unix_seconds": time.time(), "replica": port,
                    "prompt_tokens_total": counts["prompt_tokens"],
                    "generation_tokens_total": counts["generation_tokens"],
                    "prompt_tokens_per_second": rate["prompt_tokens"] if rate else "",
                    "generation_tokens_per_second": rate["generation_tokens"] if rate else ""})
                for key in totals:
                    totals[key] += counts[key]
                    if rate:
                        total_rates[key] += rate[key]
                all_rates = all_rates and rate is not None
            except (OSError, ValueError) as exc:
                complete = False
                self.previous.pop(port, None)
                self.writer.writerow({"unix_seconds": time.time(), "replica": port,
                                      "error": f"{type(exc).__name__}: {exc}"})
        self.writer.writerow({"unix_seconds": time.time(), "replica": "total",
            "prompt_tokens_total": totals["prompt_tokens"] if complete else "",
            "generation_tokens_total": totals["generation_tokens"] if complete else "",
            "prompt_tokens_per_second": total_rates["prompt_tokens"] if complete and all_rates else "",
            "generation_tokens_per_second": total_rates["generation_tokens"] if complete and all_rates else "",
            "error": "" if complete else "Incomplete replica metrics"})
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def start(self):
        self.sample()
        self.thread.start()

    def loop(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        self.sample()
        self.handle.close()
