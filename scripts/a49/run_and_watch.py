"""A49 launcher and watcher: one model's time-matched run in its own session, under caffeinate.

    python scripts/a49/run_and_watch.py --run haiku --detach        (also luna)

The run's settings (pools per task, ceiling, in-flight allowance, hard cap) are the ones the registration's sizing rule
fixed after the smoke test; they live in RUNS below and are committed in the registration addendum before the full run.

Stop rules (registration):
  - time_matched.py itself launches no new pool once its spend (OpenRouter's reported cost, its own ledger) plus the
    allowance for pools in flight reaches the run's ceiling, or once more than 5% of calls have failed after retry;
  - this watcher writes <out>/STOP (no new pools; pools in flight finish) when the account balance is under $62, and
    ends the run at once if the balance falls under $60 or the run's own spend passes its hard cap (the hard caps and
    the smoke spend add up to at most $15.00, Kevin's limit).
Writes runs/a49/watch_<run>.log and, at the end, runs/a49/watch_<run>.done."""
from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a30.run_and_watch import FLOOR, PY, balance, key  # noqa: E402
from scripts.a47.run_and_watch import spend  # noqa: E402

# Filled in by the registration addendum (after the smoke test, before the full run). Smoke $0.29; each model's share
# ($13.50 - smoke) / 2, rounded down: ceiling $6.60. Projected cost per pool: Luna $0.0574 (smoke; A48 floor $0.044),
# Haiku $0.0893 (smoke; floor $0.080). P = largest 3..8 with P x tasks x cost + 7 x cost <= ceiling: Luna 5, Haiku 4.
# Allowance half a projected pool cost per pool in flight; hard caps ceiling + $0.74: $7.34 + $7.34 + $0.29 = $14.97.
RUNS: dict[str, dict | None] = {
    "luna": {"pools_per_task": 5, "ceiling": 6.60, "pool_allowance": 0.0287, "hard_cap": 7.34},
    "haiku": {"pools_per_task": 4, "ceiling": 6.60, "pool_allowance": 0.0447, "hard_cap": 7.34},
}


def main() -> None:
    run = sys.argv[sys.argv.index("--run") + 1]; cfg = RUNS[run]
    if cfg is None:
        raise SystemExit(f"{run} is not sized yet: the registration addendum fills RUNS after the smoke test")
    out_root = ROOT / "runs/a49"; out_root.mkdir(parents=True, exist_ok=True)
    if "--detach" in sys.argv:
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"],
                             cwd=ROOT, stdout=open(out_root / f"watch_{run}.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        print(f"A49 {run} watcher started in its own session, pid {p.pid}; log runs/a49/watch_{run}.log"); return
    rel = f"runs/a49/{run}"; out = ROOT / rel
    done = out_root / f"watch_{run}.done"; log_path = out_root / f"watch_{run}.log"
    if done.exists() or out.exists():
        raise SystemExit(f"{rel} or its done marker exists: refusing to overwrite a run")

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k)
    log(f"launch {run}: balance {bal0:.2f}; settings {json.dumps(cfg)}; STOP file under {FLOOR + 2:.0f}, kill under {FLOOR} or own spend > {cfg['hard_cap']}")
    if bal0 < FLOOR + cfg["hard_cap"]:
        log("NOT LAUNCHED: balance too low"); done.write_text(json.dumps({"launched": False, "balance": bal0})); return
    args = ["--mode", "live", "--model-set", run, "--pools-per-task", str(cfg["pools_per_task"]), "--ceiling", str(cfg["ceiling"]),
            "--pool-allowance", str(cfg["pool_allowance"]), "--out", rel]
    proc = subprocess.Popen(["caffeinate", "-i", PY, "-u", "scripts/a49/time_matched.py"] + args,
                            cwd=ROOT, stdout=open(out_root / f"{run}.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started time_matched.py pid {proc.pid}")
    killed = stop_file = False; t0 = time.time(); last_bal = 0.0; bal = bal0
    while proc.poll() is None:
        time.sleep(20)
        own = spend(out / "attempts.jsonl")
        if time.time() - last_bal > 120:
            last_bal = time.time()
            try:
                bal = balance(k)
            except Exception as e:  # noqa: BLE001
                log(f"balance check failed ({type(e).__name__})"); bal = None
            log(f"spent {own:.4f} (own ledger, reported cost) | balance {bal if bal is None else round(bal, 2)} | {round((time.time() - t0) / 60, 1)} min")
        if not stop_file and bal is not None and bal < FLOOR + 2:
            (out / "STOP").write_text("balance"); stop_file = True; log("STOP FILE: balance under $62, no new pools")
        if not killed and (own > cfg["hard_cap"] or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the run now"); os.killpg(proc.pid, signal.SIGTERM); killed = True
    time.sleep(3); own = spend(out / "attempts.jsonl")
    log(f"DONE exit code {proc.returncode}; summary {(out / 'summary.json').exists()}; spent {own:.4f}" + ("; KILLED BY RULE" if killed else ""))
    done.write_text(json.dumps({"launched": True, "exit_code": proc.returncode, "summary": (out / "summary.json").exists(), "own_spend": round(own, 6),
                                "killed_by_rule": killed, "stop_file": stop_file, "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
