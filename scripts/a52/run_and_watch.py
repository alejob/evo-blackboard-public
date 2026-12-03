"""A52 watcher (A28's, scripts/a28/run_and_watch.py, with the job chosen on the command line): launch one registered A52 job in
its own session, enforce the registered stop rules (this key's spend since launch above the job's ceiling, or the account
balance below $60), log every minute, and exit when the job has finished.

  run_and_watch.py drift     the pre-launch drift check (scripts/a52/drift_check.py), ceiling $40
  run_and_watch.py smoke     the live smoke test (seed 152199, 6 boards, 3 generations, mixed start), ceiling $5
  run_and_watch.py evolve    the registered run (Middle, seeds 152101 to 152136), ceiling $350
On a stop the job gets SIGTERM and exits; its logs are flushed record by record.
The API key is read from .env and never printed. Run it under caffeinate from the worktree root."""
import json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
FLOOR = 60.0
PY = str(ROOT.parent / "evo-blackboard" / ".venv" / "bin" / "python")   # not .resolve(): that would bypass the venv
JOBS = {
    "drift": (40.0, ["scripts/a52/drift_check.py", "--mode", "live", "--out", "runs/a52/drift"]),
    "smoke": (5.0, ["scripts/a52/middle_evolve.py", "--mode", "live", "--envs", "Middle", "--seeds", "152199", "--boards", "6",
                    "--generations", "3", "--start", "mixed", "--out", "runs/a52/smoke"]),
    "evolve": (350.0, ["scripts/a52/middle_evolve.py", "--mode", "live", "--concurrency", "384", "--call-cap", "320", "--out", "runs/a52/evolve"]),
}


def key():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no key")


def get(path, k):
    req = urllib.request.Request("https://openrouter.ai/api/v1/" + path, headers={"Authorization": "Bearer " + k})
    return json.load(urllib.request.urlopen(req, timeout=30))["data"]


def money(k):
    c = get("credits", k)
    return c["total_credits"] - c["total_usage"], get("key", k)["usage"]


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else ""
    if job not in JOBS:
        raise SystemExit(f"usage: run_and_watch.py {{{'|'.join(JOBS)}}}")
    ceiling, args = JOBS[job]
    outdir = ROOT / args[args.index("--out") + 1]
    if outdir.exists():   # the runners refuse a folder that already holds a run; fail here, before any spend
        raise SystemExit(f"output folder exists: {outdir}")
    (ROOT / "runs/a52").mkdir(parents=True, exist_ok=True)
    LOG = ROOT / f"runs/a52/watch_{job}.log"

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(LOG, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)
    k = key()
    bal0, use0 = money(k)
    if bal0 < FLOOR:
        raise SystemExit(f"balance {bal0:.2f} below the floor {FLOOR}")
    (ROOT / f"runs/a52/baseline_{job}.json").write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "key_usage": use0, "balance": bal0}))
    log(f"launch {job}: balance {bal0:.2f}, key usage {use0:.4f}; stop if spend since launch > {ceiling} or balance < {FLOOR}")
    out = open(ROOT / f"runs/a52/{job}.log", "w")
    proc = subprocess.Popen([PY, "-u"] + args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started {job} pid {proc.pid}")
    stopped = False
    while proc.poll() is None:
        time.sleep(60)
        try:
            bal, use = money(k)
        except Exception as e:
            log(f"money check failed: {type(e).__name__}"); continue
        spent = use - use0
        log(f"balance {bal:.2f} spent_since_launch {spent:.2f} running {proc.poll() is None}")
        if not stopped and (spent > ceiling or bal < FLOOR):
            log(f"STOP RULE: terminating the A52 {job} job")
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            stopped = True
    bal, use = money(k)
    log(f"DONE {job} exit code {proc.returncode}; balance {bal:.2f}; this key's spend since launch {use - use0:.2f}" + ("; STOPPED BY RULE" if stopped else ""))


if __name__ == "__main__":
    main()
