"""A29 watcher: launch the Claude Haiku 5.5 screen run in its own session, enforce the registered stop rules (this
key's spend since launch > $10, or the account balance < $60), log every minute, and exit when the run has finished.
With --smoke, run the 2-task smoke test instead (2 attempts, its own seed and output). The API key is read from .env
and never printed."""
import json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
CEILING, FLOOR = 10.0, 60.0
PY = str(ROOT.parent / "evo-blackboard" / ".venv" / "bin" / "python")   # not .resolve(): that would bypass the venv
# Anthropic's own endpoint, pinned. Haiku 5.5 takes no top_p or seed, so both fields are removed from the request;
# temperature 1.0 is the model's default.
COMMON = ["--mode", "live", "--model", "anthropic/claude-haiku-5.5",
          "--provider-json", '{"order":["anthropic"],"allow_fallbacks":false}',
          "--extra-body-json", '{"top_p":null,"seed":null}', "--effort", "medium", "--max-tokens", "32768",
          "--skip-arc2", "--concurrency", "16", "--temperature", "1.0", "--rate-limit-retries", "4",
          "--price-in", "0.10", "--price-out", "0.50"]
RUNS = {"full": ["--attempts", "4", "--pool", "scripts/a16/screen_pool.json", "--seed", "130201", "--out", "runs/a29/screen_haiku"],
        "smoke": ["--attempts", "2", "--pool", "scripts/a29/smoke_pool.json", "--seed", "130299", "--out", "runs/a29/smoke_haiku"]}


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
    which = "smoke" if "--smoke" in sys.argv else "full"
    log_path = ROOT / f"runs/a29/watch_{which}.log"
    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)
    k = key()
    bal0, use0 = money(k)
    log(f"launch {which}: balance {bal0:.2f}, key usage {use0:.4f}; stop if spend since launch > {CEILING} or balance < {FLOOR}")
    out = open(ROOT / f"runs/a29/{which}_haiku.log", "w")
    p = subprocess.Popen([PY, "-u", "scripts/a10/solo_calibrate.py"] + COMMON + RUNS[which], cwd=ROOT, stdout=out,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started pid {p.pid}")
    stopped = False
    while p.poll() is None:
        time.sleep(60 if which == "full" else 10)
        try:
            bal, use = money(k)
        except Exception as e:
            log(f"money check failed: {type(e).__name__}"); continue
        spent = use - use0
        log(f"balance {bal:.2f} spent_since_launch {spent:.2f}")
        if not stopped and (spent > CEILING or bal < FLOOR):
            log("STOP RULE: terminating the screen run")
            os.killpg(p.pid, signal.SIGTERM); stopped = True
    time.sleep(20)   # let the key's usage catch up with the last calls
    bal, use = money(k)
    log(f"DONE exit code {p.returncode}; balance {bal:.2f}; this key's spend since launch {use - use0:.4f}" + ("; STOPPED BY RULE" if stopped else ""))


if __name__ == "__main__":
    main()
