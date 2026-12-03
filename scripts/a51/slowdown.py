"""A51 step 1, the analysis (registration: docs/exploratory_a51_owned_hardware_2026-11-05.md): how much one GPU slows each
answer when it works on several at once.

From the step's bench.json (scripts/cerberos/run_durable_bench.py's summary, levels 1, 5 and 10 in flight) and, for
comparison, October's (8, 16, 32 and 64; runs/remote_benchmarks/cerberos/gemma31b_single_gpu_20261019_v1/bench.json),
for each level:
  throughput  the server's generated tokens a second over the measurement window (its own counter)
  running     the mean number of requests the server was running (its own gauge, sampled every 15 s)
  per stream  throughput / running: how fast one answer is written
  slowdown    per stream at 1 in flight / per stream at this level (primary: at 5 and at 10)
and, as a check, the median rate of the calls that started and ended inside one level's warmup and window.
--root <artifact root> first exports the step's per-call rows (no text) from its checkpoints to
docs/a51_data/slowdown_calls.jsonl. Writes docs/a51_data/slowdown.json.

    python scripts/a51/slowdown.py --bench <root>/bench.json [--root <root>]"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OCTOBER = "runs/remote_benchmarks/cerberos/gemma31b_single_gpu_20261019_v1/bench.json"
KEEP = ("ordinal", "level_at_dispatch", "start", "end", "seconds", "ok", "length_out", "prompt_tokens", "tokens")


def export_calls(root: pathlib.Path) -> list[dict]:
    from evo_blackboard.experiments.checkpoint import read_checkpoint
    rows = [read_checkpoint(p)["value"] for p in sorted((root / "checkpoints" / "calls").glob("*/*.json"))]
    return sorted(({k: r.get(k) for k in KEEP} for r in rows), key=lambda r: r["ordinal"])


def level_table(bench: dict, source: str) -> list[dict]:
    out = []
    for lv in bench["levels"]:
        running = lv.get("servers_running_mean") or 0
        out.append({"source": source, "in_flight": lv["in_flight"], "throughput": round(lv["tokens_per_second"], 3),
                    "running": round(running, 3), "waiting": round(lv.get("servers_waiting_mean") or 0, 3),
                    "per_stream": round(lv["tokens_per_second"] / running, 3) if running else None,
                    "kv_cache_usage_max": lv.get("kv_cache_usage_max"), "answers_finished": lv.get("answers_finished"),
                    "seconds_per_answer_median": lv.get("seconds_per_answer_median"), "mean_tokens_per_answer": lv.get("mean_tokens_per_answer"),
                    "window_start_unix": lv.get("window_start_unix"), "window_end_unix": lv.get("window_end_unix")})
    return out


def call_rates(calls: list[dict], levels: list[dict], warmup: float) -> dict:
    """Median tokens a second of the answered calls that started and ended inside one level's warmup and window."""
    out = {}
    for lv in levels:
        lo, hi = lv["window_start_unix"] - warmup, lv["window_end_unix"]
        inside = [c["tokens"] / c["seconds"] for c in calls if c.get("ok") and c.get("seconds") and lo <= c["start"] and c["end"] <= hi]
        out[str(lv["in_flight"])] = {"calls": len(inside), "median_rate": round(statistics.median(inside), 3) if inside else None}
    return out


def analyse(bench: dict, october: dict | None, calls: list[dict] | None = None) -> dict:
    a51 = level_table(bench, "a51")
    base = next((r["per_stream"] for r in a51 if r["in_flight"] == 1), None)
    for r in a51:
        r["slowdown"] = round(base / r["per_stream"], 4) if base and r["per_stream"] else None
    octo = level_table(october, "october") if october else []
    for r in octo:
        r["slowdown_against_a51_single"] = round(base / r["per_stream"], 4) if base and r["per_stream"] else None
    out = {"levels": a51, "october": octo, "primary": {f"slowdown_at_{n}": next((r["slowdown"] for r in a51 if r["in_flight"] == n), None) for n in (5, 10)},
           "known_calls": bench.get("known_calls"), "completion_tokens": bench.get("completion_tokens")}
    if calls:
        out["call_rates_check"] = call_rates(calls, a51, bench.get("benchmark", {}).get("warmup_seconds", 120))
        ok = [c["tokens"] for c in calls if c.get("ok") and not c.get("length_out")]
        out["answer_tokens"] = {"answers": len(ok), "mean": round(statistics.mean(ok), 1) if ok else None,
                                "median": statistics.median(ok) if ok else None, "length_outs": sum(bool(c.get("length_out")) for c in calls)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", required=True)
    ap.add_argument("--root", default=None, help="the step's artifact root: export its per-call rows first")
    ap.add_argument("--out", default="docs/a51_data")
    a = ap.parse_args(argv)
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
    calls = None
    if a.root:
        calls = export_calls(pathlib.Path(a.root))
        (out / "slowdown_calls.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    elif (out / "slowdown_calls.jsonl").exists():
        calls = [json.loads(x) for x in (out / "slowdown_calls.jsonl").read_text().splitlines() if x.strip()]
    october = json.loads((ROOT / OCTOBER).read_text()) if (ROOT / OCTOBER).exists() else None
    res = analyse(json.loads(pathlib.Path(a.bench).read_text()), october, calls)
    (out / "slowdown.json").write_text(json.dumps(res, indent=1) + "\n")
    for r in res["levels"] + res["october"]:
        print(f"{r['source']:8s} {r['in_flight']:3d} in flight: {r['throughput']:7.1f} tok/s, {r['running']:5.2f} running, "
              f"{r['per_stream'] or 0:6.2f} per stream, slowdown {r.get('slowdown', r.get('slowdown_against_a51_single'))}")


if __name__ == "__main__":
    main()
