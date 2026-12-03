"""A50 launcher and watcher: one model's screen or main run in its own session, under caffeinate.

    python scripts/a50/run_and_watch.py --stage screen --run luna --detach      (the screen; both models may run at once)
    python scripts/a50/run_and_watch.py --stage main --run haiku --detach       (the main test; one model at a time)

Settings: SCREEN below is fixed by the registration (before the first screening call); MAIN is filled by the
addendum after the screen and the smoke test, before the first main-run call.
Stop rules (registration): the runner itself launches nothing new once its spend (OpenRouter's reported cost, its own
ledger) plus the in-flight allowance reaches its ceiling, or once more than 5% of finished calls have failed after
retry; this watcher writes <out>/STOP when the account balance is under $62 and ends the run at once if the balance
falls under $60 or the run's own spend passes its hard cap. All hard caps plus the smoke spend stay at or under $50.00.
Writes runs/a50/watch_<stage>_<run>.log and, at the end, runs/a50/watch_<stage>_<run>.done."""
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

# The screen (registration): hard caps $7.00 + $13.00 = $20.00, the screen's cap, in proportion to the expected spend
# ($5.50 and $11.00); ceilings $0.30 and $0.40 under them; allowance one A49 solo call per call in flight.
SCREEN = {"luna": {"ceiling": 6.70, "call_allowance": 0.0024, "hard_cap": 7.00},
          "haiku": {"ceiling": 12.60, "call_allowance": 0.0049, "hard_cap": 13.00}}
# The main test (Addendum 2, after the screen and the smoke test, before the full run): P = 4 on both models (projected
# $8.28 + $18.05 + smoke $0.13 = $26.46 <= $28.00); ceilings $28.00 - smoke, in proportion: $8.76 and $19.10; allowance
# half a projected pool cost per pool in flight; hard caps ceiling + ($50.00 - screen $12.14 - smoke $0.13 - $27.86) / 2,
# rounded down: $13.69 and $24.03, so screen + smoke + hard caps = $49.99 at most.
MAIN: dict[str, dict | None] = {"luna": {"pools_per_task": 4, "ceiling": 8.76, "pool_allowance": 0.01725, "hard_cap": 13.69},
                                "haiku": {"pools_per_task": 4, "ceiling": 19.10, "pool_allowance": 0.0376, "hard_cap": 24.03}}


def main() -> None:
    stage = sys.argv[sys.argv.index("--stage") + 1]; run = sys.argv[sys.argv.index("--run") + 1]
    cfg = (SCREEN if stage == "screen" else MAIN)[run]
    if cfg is None:
        raise SystemExit(f"{stage} {run} is not set yet: the registration addendum fills MAIN")
    out_root = ROOT / "runs/a50"; out_root.mkdir(parents=True, exist_ok=True); tag = f"{stage}_{run}"
    if "--detach" in sys.argv:
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"],
                             cwd=ROOT, stdout=open(out_root / f"watch_{tag}.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        print(f"A50 {tag} watcher started in its own session, pid {p.pid}; log runs/a50/watch_{tag}.log"); return
    rel = f"runs/a50/{'screen_' + run if stage == 'screen' else run}"; out = ROOT / rel
    done = out_root / f"watch_{tag}.done"; log_path = out_root / f"watch_{tag}.log"
    if done.exists() or out.exists():
        raise SystemExit(f"{rel} or its done marker exists: refusing to overwrite a run")

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k)
    log(f"launch {tag}: balance {bal0:.2f}; settings {json.dumps(cfg)}; STOP file under {FLOOR + 2:.0f}, kill under {FLOOR} or own spend > {cfg['hard_cap']}")
    if bal0 < FLOOR + cfg["hard_cap"]:
        log("NOT LAUNCHED: balance too low"); done.write_text(json.dumps({"launched": False, "balance": bal0})); return
    if stage == "screen":
        script = "scripts/a50/screen.py"
        args = ["--mode", "live", "--model-set", run, "--ceiling", str(cfg["ceiling"]), "--call-allowance", str(cfg["call_allowance"]), "--out", rel]
    else:
        script = "scripts/a50/time_matched.py"
        args = ["--mode", "live", "--model-set", run, "--pools-per-task", str(cfg["pools_per_task"]), "--ceiling", str(cfg["ceiling"]),
                "--pool-allowance", str(cfg["pool_allowance"]), "--out", rel]
    proc = subprocess.Popen(["caffeinate", "-i", PY, "-u", script] + args, cwd=ROOT, stdout=open(out_root / f"{tag}.log", "a"),
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started {script} pid {proc.pid}")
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
            (out / "STOP").write_text("balance"); stop_file = True; log("STOP FILE: balance under $62, nothing new launched")
        if not killed and (own > cfg["hard_cap"] or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the run now"); os.killpg(proc.pid, signal.SIGTERM); killed = True
    time.sleep(3); own = spend(out / "attempts.jsonl")
    log(f"DONE exit code {proc.returncode}; summary {(out / 'summary.json').exists()}; spent {own:.4f}" + ("; KILLED BY RULE" if killed else ""))
    done.write_text(json.dumps({"launched": True, "exit_code": proc.returncode, "summary": (out / "summary.json").exists(), "own_spend": round(own, 6),
                                "killed_by_rule": killed, "stop_file": stop_file, "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
