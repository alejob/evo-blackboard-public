"""A42 launcher and watcher: one test on one model in its own session.

    python scripts/a42/run_and_watch.py --run one_context_luna --detach
    (also one_context_haiku, advocate_luna, advocate_haiku, mixed_luna, mixed_haiku)

Stop rules (registration): the run's own spending above its ceiling (Luna: read from its call log at the flex price;
Haiku: from its batch ledger), or the account balance below $60. The watcher writes runs/a42/watch_<run>.done."""
from __future__ import annotations
import json, os, pathlib, signal, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a30.run_and_watch import FLOOR, PY, balance, key, ledger_state  # noqa: E402
from scripts.a40.run_and_watch import luna_spend  # noqa: E402

CEILINGS = {"one_context_luna": 8.0, "one_context_haiku": 8.0, "advocate_luna": 12.0, "advocate_haiku": 20.0,
            "mixed_luna": 10.0, "mixed_haiku": 16.0}


def main() -> None:
    run = sys.argv[sys.argv.index("--run") + 1]; ceiling = CEILINGS[run]
    test, ms = run.rsplit("_", 1)
    out_root = ROOT / "runs/a42"; out_root.mkdir(parents=True, exist_ok=True)
    if "--detach" in sys.argv:
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"],
                             cwd=ROOT, stdout=open(out_root / f"watch_{run}.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        print(f"A42 {run} watcher started in its own session, pid {p.pid}; log runs/a42/watch_{run}.log"); return
    rel = f"runs/a42/{run}"; out = ROOT / rel
    done = out_root / f"watch_{run}.done"; log_path = out_root / f"watch_{run}.log"
    if done.exists() or out.exists():
        raise SystemExit(f"{rel} or its done marker exists: refusing to overwrite a run")

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k)
    log(f"launch {run}: balance {bal0:.2f}; stop if own spend > {ceiling} or balance < {FLOOR}")
    if bal0 < FLOOR + ceiling:
        log("NOT LAUNCHED: balance too low"); return
    args = ["--test", test, "--model-set", ms]; ledger = f"{rel}/batch_ledger.jsonl"
    if ms == "haiku":
        args += ["--batch-json", json.dumps({"provider": "anthropic", "max_requests": 1000, "ledger": ledger, "cache": f"{rel}/cache", "sync_below": 50})]
    proc = subprocess.Popen(["caffeinate", "-i", PY, "-u", "scripts/a42/three_tests.py", "--mode", "live", "--out", rel] + args,
                            cwd=ROOT, stdout=open(out_root / f"{run}.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started three_tests.py pid {proc.pid}")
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
