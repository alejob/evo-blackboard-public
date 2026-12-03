"""A37 launcher and watcher: GPT-6 Luna's GPQA solo step (registration: docs/exploratory_a37_luna_gpqa_solo_2026-10-15.md).

    python scripts/a37/run_and_watch.py check --detach    # the first 10 questions (80 calls): a parsing and token check
    python scripts/a37/run_and_watch.py full --detach     # all 198 questions (1,584 calls)

Each step runs scripts/gpqa/solo_gpqa.py with the registered settings in its own session. Every minute the watcher
prices the calls finished so far from their tokens (GPT-6 Luna on OpenRouter: $0.10 in, $0.50 out per million), adds
the most the calls in flight could still cost, and stops the run if that passes the step's ceiling or the account
balance falls below $60. It writes runs/a37/<step>.watch.log and, at the end, runs/a37/<step>.done."""
from __future__ import annotations
import json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1].parent
PY = str(ROOT.parent / "evo-blackboard" / ".venv" / "bin" / "python")
FLOOR = 60.0
PRICE_IN, PRICE_OUT = 0.10, 0.50
MAX_TOKENS, CONCURRENCY = 32768, 32
STEPS = {"check": {"limit": 10, "ceiling": 2.0}, "full": {"limit": None, "ceiling": 15.0}}
DATA = "data/gpqa/gpqa_diamond.csv"


def key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no key in .env")


def balance(k: str) -> float:
    req = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": "Bearer " + k})
    c = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    return c["total_credits"] - c["total_usage"]


def spent(folder: pathlib.Path) -> tuple[float, int]:
    """(cost of the calls finished so far, number of call records), from the run's checkpoint."""
    f = folder / "calls.jsonl"
    if not f.exists():
        f = folder / "calls_partial.jsonl"
    if not f.exists():
        return 0.0, 0
    cost = 0.0; n = 0
    for line in open(f):
        c = json.loads(line); n += 1
        cost += (c.get("prompt_tokens") or 0) / 1e6 * PRICE_IN + (c.get("completion_tokens") or 0) / 1e6 * PRICE_OUT
        if c.get("call_failed") and "length" in (c.get("error") or ""):
            cost += MAX_TOKENS / 1e6 * PRICE_OUT   # a length-out is billed at the cap but logs no tokens
    return cost, n


def main() -> None:
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step not in STEPS:
        raise SystemExit("usage: run_and_watch.py check|full [--detach]")
    out_root = ROOT / "runs/a37"; out_root.mkdir(parents=True, exist_ok=True)
    if "--detach" in sys.argv:
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve()), step], cwd=ROOT,
                             stdout=open(out_root / f"{step}.watch.out", "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"A37 {step} watcher started in its own session, pid {p.pid}; log runs/a37/{step}.watch.log"); return
    if not (ROOT / DATA).exists():
        raise SystemExit(f"{DATA} is missing: download gpqa_diamond.csv from the GPQA authors' Hugging Face page first")
    out = f"runs/a37/{step}"; done = out_root / f"{step}.done"; log_path = out_root / f"{step}.watch.log"
    if (ROOT / out).exists() or done.exists():
        raise SystemExit(f"{out} already exists: this step has run")
    ceiling = STEPS[step]["ceiling"]

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k)
    log(f"launch {step}: balance {bal0:.2f}; stop if own cost plus what the calls in flight could cost passes {ceiling} or balance < {FLOOR}")
    if bal0 < FLOOR + ceiling:
        log("NOT LAUNCHED: balance too low"); return
    cmd = [PY, "-u", "scripts/gpqa/solo_gpqa.py", "--mode", "live", "--data", DATA, "--model", "openai/gpt-6-luna", "--effort", "medium",
           "--max-tokens", str(MAX_TOKENS), "--attempts", "8", "--seed", "131001", "--concurrency", str(CONCURRENCY), "--out", out]
    if STEPS[step]["limit"]:
        cmd += ["--limit", str(STEPS[step]["limit"])]
    proc = subprocess.Popen(["caffeinate", "-i"] + cmd, cwd=ROOT, stdout=open(out_root / f"{step}.log", "a"), stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    log(f"started solo_gpqa pid {proc.pid}: {' '.join(cmd[2:])}")
    stopped = False; t0 = time.time()
    in_flight_most = CONCURRENCY * (1000 / 1e6 * PRICE_IN + MAX_TOKENS / 1e6 * PRICE_OUT)
    while proc.poll() is None:
        time.sleep(60)
        cost, n = spent(ROOT / out)
        try:
            bal = balance(k)
        except Exception as e:  # noqa: BLE001
            log(f"balance check failed ({type(e).__name__})"); bal = None
        log(f"{n} call records, cost {cost:.2f} (at most {cost + in_flight_most:.2f} with the calls in flight) | balance "
            f"{bal if bal is None else round(bal, 2)} | {round((time.time() - t0) / 60)} min")
        if not stopped and (cost + in_flight_most > ceiling or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the run"); os.killpg(proc.pid, signal.SIGTERM); stopped = True
    time.sleep(2); cost, n = spent(ROOT / out)
    log(f"DONE exit code {proc.returncode}; summary {(ROOT / out / 'summary.json').exists()}; cost {cost:.2f}; {n} call records" + ("; STOPPED BY RULE" if stopped else ""))
    done.write_text(json.dumps({"exit_code": proc.returncode, "summary": (ROOT / out / "summary.json").exists(), "cost": round(cost, 4),
                                "calls": n, "stopped_by_rule": stopped, "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
