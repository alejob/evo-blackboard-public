"""A24 watcher: launch the live evolution (24 seeds, Lo0 and Hi, half advocates at the start) as registered, each in its own session, enforce the registered stop rules (this
key's spend since launch > $360, or the account balance < $60), log every minute, and exit when both runs have finished.
On a stop, both runs get SIGTERM and exit; their logs are flushed record by record.
The API key is read from .env and never printed. Run it under caffeinate from the worktree root."""
import json, os, pathlib, signal, subprocess, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOG = ROOT / "runs/a24/watch.log"
CEILING, FLOOR = 360.0, 60.0
PY = str(ROOT.parent / "evo-blackboard" / ".venv" / "bin" / "python")   # not .resolve(): that would bypass the venv
RUNS = {
    "evolve": ["scripts/a23/evolve.py", "--mode", "live", "--envs", "Lo0", "Hi", "--seeds", "124101", "124102", "124103", "124104", "124105", "124106", "124107", "124108", "124109", "124110", "124111", "124112", "124113", "124114", "124115", "124116", "124117", "124118", "124119", "124120", "124121", "124122", "124123", "124124",
               "--initial", "0.5", "--tag", "124100", "--concurrency", "384", "--call-cap", "320", "--out", "runs/a24/evolve"],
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


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main():
    for args in RUNS.values():   # the runners refuse a folder that already holds a run; fail here, before any spend
        if (ROOT / args[args.index("--out") + 1]).exists():
            raise SystemExit(f"output folder exists: {args[args.index('--out') + 1]}")
    k = key()
    bal0, use0 = money(k)
    (ROOT / "runs/a24/baseline.json").write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "key_usage": use0, "balance": bal0}))
    log(f"launch: balance {bal0:.2f}, key usage {use0:.4f}; stop if spend since launch > {CEILING} or balance < {FLOOR}")
    procs = {}
    for name, args in RUNS.items():
        out = open(ROOT / f"runs/a24/{name}.log", "w")
        procs[name] = subprocess.Popen([PY, "-u"] + args, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        log(f"started {name} pid {procs[name].pid}")
    stopped = False
    while any(p.poll() is None for p in procs.values()):
        time.sleep(60)
        try:
            bal, use = money(k)
        except Exception as e:
            log(f"money check failed: {type(e).__name__}"); continue
        spent = use - use0
        alive = [n for n, p in procs.items() if p.poll() is None]
        log(f"balance {bal:.2f} spent_since_launch {spent:.2f} running {alive}")
        if not stopped and (spent > CEILING or bal < FLOOR):
            log("STOP RULE: terminating the A24 run")
            for p in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            stopped = True
    bal, use = money(k)
    codes = {n: p.returncode for n, p in procs.items()}
    log(f"DONE exit codes {codes}; balance {bal:.2f}; this key's spend since launch {use - use0:.2f}" + ("; STOPPED BY RULE" if stopped else ""))


if __name__ == "__main__":
    main()
