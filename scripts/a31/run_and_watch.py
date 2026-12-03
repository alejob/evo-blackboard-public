"""A31 launcher and watcher: the two stances on A26's planted and natural cases (four runs, each in its own session).

    python scripts/a31/run_and_watch.py [--smoke] --detach

Stop rules: this experiment's own spending above the ceiling, or the account balance below $60. Spending is read from
the runs' own call logs (tokens at Luna's list price, $0.10 and $0.50 per million), not from the key's usage, which
other work shares. On a stop every run gets SIGTERM; their logs are flushed record by record. The watcher writes
runs/a31/watch[_smoke].done when the runs have ended. The API key is read from .env and never printed."""
from __future__ import annotations
import json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
PY = str(ROOT.parent / "evo-blackboard" / ".venv" / "bin" / "python")   # not .resolve(): that would bypass the venv
FLOOR = 60.0
CAPS = {"planted": ["--concurrency", "96", "--call-cap", "140"], "natural": ["--concurrency", "48", "--call-cap", "48"]}


def key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no key")


def balance(k: str) -> float:
    req = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": "Bearer " + k})
    c = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    return c["total_credits"] - c["total_usage"]


def spent(dirs) -> tuple[float, int]:
    p = c = n = 0
    for d in dirs:
        f = d / "calls_partial.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            p += e.get("prompt_tokens") or 0; c += e.get("completion_tokens") or 0; n += 1
    return p / 1e6 * 0.10 + c / 1e6 * 0.50, n


def main() -> None:
    smoke = "--smoke" in sys.argv
    tag = "smoke_" if smoke else ""; ceiling = 1.0 if smoke else 35.0
    out_root = ROOT / "runs/a31"; out_root.mkdir(parents=True, exist_ok=True)
    if "--detach" in sys.argv:
        log = open(out_root / f"watch_{tag}stdout.log", "a")
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + (["--smoke"] if smoke else []),
                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"A31 watcher started in its own session, pid {p.pid}; log runs/a31/watch_{tag}log.txt"); return
    runs = {f"{tag}{s}_{part}": ["scripts/a31/paranoid_supervisor.py", "--mode", "live", "--part", part, "--stance", s] + CAPS[part]
            + (["--limit", "24"] if smoke else []) + ["--out", f"runs/a31/{tag}{s}_{part}"]
            for s in ("strict", "doubting") for part in ("planted", "natural")}
    done = out_root / f"watch_{tag}done.json"
    for name in runs:
        if (out_root / name).exists():
            raise SystemExit(f"runs/a31/{name} exists: refusing to overwrite a run")
    log_path = out_root / f"watch_{tag}log.txt"

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k)
    log(f"launch{' (smoke)' if smoke else ''}: balance {bal0:.2f}; stop if own spend > {ceiling} or balance < {FLOOR}")
    procs = {}
    for name, args in runs.items():
        procs[name] = subprocess.Popen(["caffeinate", "-i", PY, "-u"] + args, cwd=ROOT, stdout=open(out_root / f"{name}.log", "w"),
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        log(f"started {name} pid {procs[name].pid}")
    stopped = False; t0 = time.time(); dirs = [out_root / n for n in runs]
    while any(p.poll() is None for p in procs.values()):
        time.sleep(15 if smoke else 60)
        cost, n = spent(dirs)
        try:
            bal = balance(k)
        except Exception as e:  # noqa: BLE001
            log(f"balance check failed ({type(e).__name__})"); bal = None
        log(f"running {[m for m, p in procs.items() if p.poll() is None]} | {n} call records | own spend {cost:.2f} | balance {bal if bal is None else round(bal, 2)}")
        if not stopped and (cost > ceiling or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the runs")
            for p in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            stopped = True
    cost, n = spent(dirs); codes = {m: p.returncode for m, p in procs.items()}
    log(f"DONE exit codes {codes}; {n} call records; own spend {cost:.2f}; {round((time.time() - t0) / 60, 1)} min" + ("; STOPPED BY RULE" if stopped else ""))
    done.write_text(json.dumps({"exit_codes": codes, "calls": n, "own_spend": round(cost, 2), "stopped_by_rule": stopped,
                                "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
