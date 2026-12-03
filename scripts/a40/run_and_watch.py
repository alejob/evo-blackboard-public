"""A40 launcher and watcher: one model's run (Luna or Haiku) in its own session.

    python scripts/a40/run_and_watch.py --model-set luna --detach
    python scripts/a40/run_and_watch.py --model-set haiku --detach

Luna goes through OpenAI's flex tier on OpenRouter (half price, synchronous; amendment 1), Haiku through the Batch API.
Stop rules (registration): the run's own spending above $15 (Luna: read from its call log at the flex price; Haiku:
read from its batch ledger, what finished batches report plus an allowance for each request still in a batch), or the
account balance below $60. The watcher writes runs/a40/watch_<model>.done at the end."""
from __future__ import annotations
import json, os, pathlib, signal, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a30.run_and_watch import FLOOR, PY, balance, key, ledger_state  # noqa: E402

RUNS = {
    "luna": {"ceiling": 15.0, "out": "runs/a40/luna",
             "args": ["--model-set", "luna", "--parts", "natural", "planted", "--price-in", "0.05", "--price-out", "0.25",
                      "--provider-json", '{"order":["openai/flex"],"allow_fallbacks":false}', "--concurrency", "48", "--call-cap", "192"]},
    "haiku": {"ceiling": 15.0, "out": "runs/a40/haiku", "provider": "anthropic",
              "args": ["--model-set", "haiku", "--price-in", "0.05", "--price-out", "0.25"]},
}


def luna_spend(out: pathlib.Path) -> float:
    """Luna's spending from its call log at the flex price ($0.05 / $0.25 a million tokens, half of list; checked on a
    test call on 2026-10-26)."""
    f = out / "calls_partial.jsonl"
    if not f.exists():
        return 0.0
    pt = ct = 0
    for line in f.read_text().splitlines():
        try:
            c = json.loads(line)
        except ValueError:
            continue
        pt += c.get("prompt_tokens") or 0; ct += c.get("completion_tokens") or 0
    return pt / 1e6 * 0.05 + ct / 1e6 * 0.25


def main() -> None:
    ms = sys.argv[sys.argv.index("--model-set") + 1]; cfg = RUNS[ms]
    out_root = ROOT / "runs/a40"; out_root.mkdir(parents=True, exist_ok=True)
    if "--detach" in sys.argv:
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"],
                             cwd=ROOT, stdout=open(out_root / f"watch_{ms}.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        print(f"A40 {ms} watcher started in its own session, pid {p.pid}; log runs/a40/watch_{ms}.log"); return
    done = out_root / f"watch_{ms}.done"; log_path = out_root / f"watch_{ms}.log"; out = ROOT / cfg["out"]
    if done.exists() or out.exists():
        raise SystemExit(f"{cfg['out']} or its done marker exists: refusing to overwrite a run")

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k); ceiling = cfg["ceiling"]
    log(f"launch {ms}: balance {bal0:.2f}; stop if own spend > {ceiling} or balance < {FLOOR}")
    if bal0 < FLOOR + ceiling:
        log("NOT LAUNCHED: balance too low"); return
    args = list(cfg["args"])
    ledger = f"{cfg['out']}/batch_ledger.jsonl"
    if ms == "haiku":
        args += ["--batch-json", json.dumps({"provider": cfg["provider"], "max_requests": 1000, "ledger": ledger, "cache": f"{cfg['out']}/cache", "sync_below": 200})]
    proc = subprocess.Popen(["caffeinate", "-i", PY, "-u", "scripts/a40/sequential.py", "--mode", "live", "--out", cfg["out"]] + args,
                            cwd=ROOT, stdout=open(out_root / f"{ms}.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started sequential.py pid {proc.pid}")
    stopped = False; t0 = time.time()

    def spend() -> tuple[float, str]:
        if ms == "luna":
            s = luna_spend(out); return s, f"spent {s:.2f} (flex price, from the call log)"
        s = ledger_state([ROOT / ledger])
        return s["committed"], f"batches {s['finished']}/{s['batches']}, {s['in_flight']} in flight, spent {s['cost']:.2f}, committed {s['committed']:.2f}"

    while proc.poll() is None:
        time.sleep(60)
        own, desc = spend()
        try:
            bal = balance(k)
        except Exception as e:  # noqa: BLE001
            log(f"balance check failed ({type(e).__name__})"); bal = None
        log(f"{desc} | balance {bal if bal is None else round(bal, 2)} | {round((time.time() - t0) / 60)} min")
        if not stopped and (own > ceiling or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the run")
            os.killpg(proc.pid, signal.SIGTERM); stopped = True
    time.sleep(5); own, desc = spend()
    log(f"DONE exit code {proc.returncode}; summary {(out / 'summary.json').exists()}; {desc}" + ("; STOPPED BY RULE" if stopped else ""))
    done.write_text(json.dumps({"exit_code": proc.returncode, "summary": (out / "summary.json").exists(), "own_spend": round(own, 4),
                                "stopped_by_rule": stopped, "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
