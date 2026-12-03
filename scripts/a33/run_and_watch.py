"""A33 launcher and watcher: the three-role evolution on Haiku, one run in its own session.

    python scripts/a33/run_and_watch.py --detach [--resume]

Stop rules: this run's own spending above $225 (read from its batch ledger: what finished batches report, plus $0.003 for
each request still in a batch), or the account balance below $60. The watcher writes runs/a33/watch.done at the end.
--resume restarts a stopped run: it adopts the batches already queued and reuses every answer in the cache, so a
run stopped by a rule loses nothing that was paid for."""
from __future__ import annotations
import json, os, pathlib, signal, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a30.run_and_watch import FLOOR, PY, balance, key, ledger_state  # noqa: E402

CEILING = 225.0
OUT = "runs/a33/evo"


def main() -> None:
    out_root = ROOT / "runs/a33"; out_root.mkdir(parents=True, exist_ok=True)
    resume = "--resume" in sys.argv
    if "--detach" in sys.argv:
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"],
                             cwd=ROOT, stdout=open(out_root / "watch.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"A33 watcher started in its own session, pid {p.pid}; log runs/a33/watch.log"); return
    done = out_root / "watch.done"; log_path = out_root / "watch.log"
    if done.exists() and not resume:
        raise SystemExit("runs/a33/watch.done exists: this step has already run")
    if (ROOT / OUT).exists() and not resume:
        raise SystemExit(f"{OUT} exists: refusing to overwrite a run (use --resume to continue a stopped one)")
    if resume:
        for f in ("calls_partial.jsonl", "evals.jsonl", "gens.jsonl", "calls.jsonl", "summary.json"):   # keep the stopped attempt's logs
            p = ROOT / OUT / f
            if p.exists():
                os.replace(p, p.with_name(f + f".before_resume_{time.strftime('%Y%m%d_%H%M%S')}"))
        if done.exists():
            os.replace(done, out_root / f"watch.done.before_resume_{time.strftime('%Y%m%d_%H%M%S')}")

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k)
    log(f"launch{' (resume)' if resume else ''}: balance {bal0:.2f}; stop if own committed spend > {CEILING} or balance < {FLOOR}")
    if bal0 < FLOOR + CEILING:
        log("NOT LAUNCHED: balance too low"); return
    ledger = f"{OUT}/batch_ledger.jsonl"
    batch = json.dumps({"provider": "anthropic", "max_requests": 1000, "ledger": ledger, "cache": f"{OUT}/cache", "sync_below": 200})
    proc = subprocess.Popen(["caffeinate", "-i", PY, "-u", "scripts/a33/three_role_haiku.py", "--mode", "live", "--batch-json", batch, "--out", OUT],
                            cwd=ROOT, stdout=open(out_root / "evo.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started three_role_haiku pid {proc.pid}")
    stopped = False; t0 = time.time()
    while proc.poll() is None:
        time.sleep(60)
        s = ledger_state([ROOT / ledger])
        try:
            bal = balance(k)
        except Exception as e:  # noqa: BLE001
            log(f"balance check failed ({type(e).__name__})"); bal = None
        log(f"batches {s['finished']}/{s['batches']} finished, {s['in_flight']} requests in flight | spent {s['cost']:.2f} committed {s['committed']:.2f} | "
            f"balance {bal if bal is None else round(bal, 2)} | {round((time.time() - t0) / 60)} min")
        if not stopped and (s["committed"] > CEILING or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the run (batches already submitted still finish and are billed)")
            os.killpg(proc.pid, signal.SIGTERM); stopped = True
    time.sleep(5); s = ledger_state([ROOT / ledger])
    log(f"DONE exit code {proc.returncode}; summary {(ROOT / OUT / 'summary.json').exists()}; spent {s['cost']:.2f}; failed requests {s['failed_requests']}"
        + ("; STOPPED BY RULE" if stopped else ""))
    done.write_text(json.dumps({"exit_code": proc.returncode, "summary": (ROOT / OUT / "summary.json").exists(), "ledger": s,
                                "stopped_by_rule": stopped, "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
