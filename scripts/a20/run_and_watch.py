"""A20 watcher: launch both screen runs in their own sessions, enforce the registered stop rules (this key's spend since
launch > $60, or the account balance < $60), log every minute, and exit when both runs have finished.
The API key is read from .env and never printed."""
import json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOG = ROOT / "runs/a20/watch.log"
CEILING, FLOOR = 60.0, 60.0
PY = str(ROOT.parent / "evo-blackboard" / ".venv" / "bin" / "python")   # not .resolve(): that would bypass the venv
COMMON = ["--mode", "live", "--effort", "medium", "--max-tokens", "32768", "--attempts", "4", "--pool", "scripts/a16/screen_pool.json",
          "--skip-arc2", "--concurrency", "16", "--temperature", "1.0", "--top-p", "1.0", "--rate-limit-retries", "4"]
RUNS = {
    "qwen": ["--model", "qwen/qwen3.5-397b-a17b", "--provider-json", '{"order":["deepinfra/fp8"],"allow_fallbacks":false}',
             "--seed", "130101", "--price-in", "0.45", "--price-out", "3.00", "--out", "runs/a20/screen_qwen"],
    "kimi": ["--model", "moonshotai/kimi-k2.6", "--provider-json", '{"order":["crusoe/bf16"],"allow_fallbacks":false}',
             "--seed", "130102", "--price-in", "0.70", "--price-out", "3.50", "--out", "runs/a20/screen_kimi"],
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
    k = key()
    bal0, use0 = money(k)
    log(f"launch: balance {bal0:.2f}, key usage {use0:.4f}; stop if spend since launch > {CEILING} or balance < {FLOOR}")
    procs = {}
    for name, args in RUNS.items():
        out = open(ROOT / f"runs/a20/screen_{name}.log", "w")
        procs[name] = subprocess.Popen([PY, "-u", "scripts/a10/solo_calibrate.py"] + COMMON + args, cwd=ROOT, stdout=out,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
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
            log("STOP RULE: terminating the screen runs")
            for p in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            stopped = True
    bal, use = money(k)
    codes = {n: p.returncode for n, p in procs.items()}
    log(f"DONE exit codes {codes}; balance {bal:.2f}; this key's spend since launch {use - use0:.2f}" + ("; STOPPED BY RULE" if stopped else ""))


if __name__ == "__main__":
    main()
