"""A41 launcher and watcher: one setting's run in its own session.

    python scripts/a41/run_and_watch.py --run luna_high --detach        (also luna_xhigh, haiku_high, haiku_matched)

Stop rules (registration): the run's own spending above its ceiling (Luna: read from its call log at the flex price;
Haiku: from its batch ledger), or the account balance below $60. The four ceilings add up to $45, the worst case
priced for Kevin (every call running to its 65,536-token limit). The watcher writes runs/a41/watch_<run>.done."""
from __future__ import annotations
import json, os, pathlib, signal, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a30.run_and_watch import FLOOR, PY, balance, key, ledger_state  # noqa: E402
from scripts.a40.run_and_watch import luna_spend  # noqa: E402

RUNS = {
    "luna_high": {"ceiling": 14.0, "args": ["--model-set", "luna", "--setting", "high"]},
    "luna_xhigh": {"ceiling": 14.0, "args": ["--model-set", "luna", "--setting", "xhigh"]},
    "haiku_high": {"ceiling": 8.5, "args": ["--model-set", "haiku", "--setting", "high"]},
    "haiku_matched": {"ceiling": 8.5, "args": ["--model-set", "haiku", "--setting", "matched"]},
}


def main() -> None:
    run = sys.argv[sys.argv.index("--run") + 1]; cfg = RUNS[run]
    out_root = ROOT / "runs/a41"; out_root.mkdir(parents=True, exist_ok=True)
    if "--detach" in sys.argv:
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"],
                             cwd=ROOT, stdout=open(out_root / f"watch_{run}.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        print(f"A41 {run} watcher started in its own session, pid {p.pid}; log runs/a41/watch_{run}.log"); return
    rel = f"runs/a41/{run}"; out = ROOT / rel
    done = out_root / f"watch_{run}.done"; log_path = out_root / f"watch_{run}.log"
    if done.exists() or out.exists():
        raise SystemExit(f"{rel} or its done marker exists: refusing to overwrite a run")

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k); ceiling = cfg["ceiling"]
    log(f"launch {run}: balance {bal0:.2f}; stop if own spend > {ceiling} or balance < {FLOOR}")
    if bal0 < FLOOR + ceiling:
        log("NOT LAUNCHED: balance too low"); return
    args = list(cfg["args"]); ledger = f"{rel}/batch_ledger.jsonl"; haiku = run.startswith("haiku")
    if haiku:   # stragglers (retries) of up to 50 go synchronously rather than as a tiny batch
        args += ["--batch-json", json.dumps({"provider": "anthropic", "max_requests": 1000, "ledger": ledger, "cache": f"{rel}/cache", "sync_below": 50})]
    proc = subprocess.Popen(["caffeinate", "-i", PY, "-u", "scripts/a41/long_judge.py", "--mode", "live", "--out", rel] + args,
                            cwd=ROOT, stdout=open(out_root / f"{run}.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started long_judge.py pid {proc.pid}")
    stopped = False; t0 = time.time()

    def spend() -> tuple[float, str]:
        if not haiku:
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
