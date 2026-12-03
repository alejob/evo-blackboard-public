"""A46 launcher and watcher: one model's one-context run in its own session.

    python scripts/a46/run_and_watch.py --run luna --detach        (also haiku)

Stop rules (registration): the run's own spending above its ceiling (read from its turns log at the registered prices:
Luna's flex tier, Haiku's list price), or the account balance below $60. The script itself also starts no new turn
above the same ceiling. The two ceilings add up to at most $60, Kevin's limit. The watcher writes runs/a46/watch_<run>.done."""
from __future__ import annotations
import json, os, pathlib, signal, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a30.run_and_watch import FLOOR, PY, balance, key  # noqa: E402
from scripts.a46.one_context import spend_from_turns  # noqa: E402

RUNS = {
    "luna": {"ceiling": 20.0, "args": ["--model-set", "luna", "--concurrency", "96"]},
    "haiku": {"ceiling": 28.0, "args": ["--model-set", "haiku", "--concurrency", "48"]},
}


def main() -> None:
    run = sys.argv[sys.argv.index("--run") + 1]; cfg = RUNS[run]
    out_root = ROOT / "runs/a46"; out_root.mkdir(parents=True, exist_ok=True)
    if "--detach" in sys.argv:
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"],
                             cwd=ROOT, stdout=open(out_root / f"watch_{run}.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        print(f"A46 {run} watcher started in its own session, pid {p.pid}; log runs/a46/watch_{run}.log"); return
    rel = f"runs/a46/{run}"; out = ROOT / rel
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
    proc = subprocess.Popen(["caffeinate", "-i", PY, "-u", "scripts/a46/one_context.py", "--mode", "live", "--out", rel, "--ceiling", str(ceiling)] + cfg["args"],
                            cwd=ROOT, stdout=open(out_root / f"{run}.log", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started one_context.py pid {proc.pid}")
    stopped = False; t0 = time.time()
    while proc.poll() is None:
        time.sleep(60)
        own = spend_from_turns(out / "turns_partial.jsonl", run)
        try:
            bal = balance(k)
        except Exception as e:  # noqa: BLE001
            log(f"balance check failed ({type(e).__name__})"); bal = None
        log(f"spent {own:.2f} (turns log, registered prices) | balance {bal if bal is None else round(bal, 2)} | {round((time.time() - t0) / 60)} min")
        if not stopped and (own > ceiling or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the run")
            os.killpg(proc.pid, signal.SIGTERM); stopped = True
    time.sleep(5); own = spend_from_turns(out / "turns_partial.jsonl", run)
    log(f"DONE exit code {proc.returncode}; summary {(out / 'summary.json').exists()}; spent {own:.2f}" + ("; STOPPED BY RULE" if stopped else ""))
    done.write_text(json.dumps({"exit_code": proc.returncode, "summary": (out / "summary.json").exists(), "own_spend": round(own, 4),
                                "stopped_by_rule": stopped, "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
