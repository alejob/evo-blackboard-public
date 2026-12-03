"""A30 launcher and watcher for the Claude Haiku 5.5 replication steps that run scripts/a12/curve_n.py through
OpenRouter's Batch API: the smoke test, the 10-agent reward curve (three task lists) and the cell confirmation.

    python scripts/a30/run_and_watch.py <smoke|curve|confirm> --detach [--resume]

--detach starts the watcher in its own session (so it outlives the shell and the Claude Code session that started
it) and returns. The watcher starts every run of the step in its own session, logs once a minute, enforces the
registered stop rules and writes runs/a30/watch_<step>.done when the step has ended.

Every run keeps an answer cache (runs/a30/<run>/cache). --resume restarts a step that was stopped: it first collects
the batches the stopped runs had submitted, then starts the same commands again, which reuse every answer already
paid for and send only the calls that are still missing.

Stop rules. (1) This step's own spending above its ceiling. Spending is read from the batch ledgers the runs write
(the cost each finished batch reports) plus an allowance for batches still in flight, not from the key's usage, which
other work shares. (2) The account balance below $60. A stop ends the runs; batches already submitted still finish
and are billed, which the allowance covers. The API key is read from .env and never printed."""
from __future__ import annotations
import json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
PY = str(ROOT.parent / "evo-blackboard" / ".venv" / "bin" / "python")   # not .resolve(): that would bypass the venv
FLOOR = 60.0
IN_FLIGHT_ALLOWANCE = 0.0030   # dollars per request still in a batch: above the screen's $0.0018 at batch price
MODEL = "anthropic/claude-haiku-5.5"
# Haiku 5.5 takes neither top_p nor seed, so both are removed from the request; temperature 1.0 and medium effort are
# its defaults and the settings of the A29 screen. Prices are the batch prices (half of $0.10 / $0.50 per million).
COMMON = ["--mode", "live", "--model", MODEL, "--effort", "medium", "--max-tokens", "32768",
          "--temperature", "1.0", "--extra-body-json", '{"top_p":null,"seed":null}',
          "--price-in", "0.05", "--price-out", "0.25"]
TEN = ["--agents", "10", "--concurrency", "128", "--defer-waves"]   # each phase as one wave from one thread (amendments 4 and 6)
CONFIRM = ["--agents", "10", "--concurrency", "128", "--defer-waves",   # each phase as one wave from one thread
           "--reps", "10", "--seed", "130302", "--arms", "half_all", "half_all_prc", "--skip-blind-grid"]
C25 = ["--agents", "25", "--reps", "3", "--seed", "130311", "--defer-waves", "--concurrency", "128"]
# Stage 2 as amended (amendment 7): evolution at 10 agents on Haiku's ARC-AGI-2 cells of 7, A11's settings.
EVO_COMMON = ["--mode", "live", "--model", MODEL, "--effort", "medium", "--max-tokens", "32768", "--temperature", "1.0",
              "--extra-body-json", '{"top_p":null,"seed":null}', "--agents", "10", "--generations", "8", "--population", "12",
              "--initial", "voters", "--ranking", "current_generation", "--data-root", "data/arc_agi_2",
              "--call-concurrency", "128", "--defer-waves"]
SEEDS = range(105001, 105009)


def evo_runs(folder: str, reps: int) -> dict:
    return {f"{folder}/{cell}_seed{s}": ["--replicate-seed", str(s), "--reps-per-task", str(reps), "--split", f"scripts/a30/split_arc2_{cell}7.json"]
            for cell in ("hill", "noreward") for s in SEEDS}


STEPS = {
    "evo_r2": {"ceiling": 270.0, "script": "scripts/group_structure_evolution.py", "common": EVO_COMMON, "runs": evo_runs("evo10_r2", 2)},
    "evo_r1": {"ceiling": 140.0, "script": "scripts/group_structure_evolution.py", "common": EVO_COMMON, "runs": evo_runs("evo10_r1", 1)},
    "smoke": {"ceiling": 1.0, "runs": {"smoke_curve": TEN + ["--split", "scripts/a30/smoke_split.json", "--reps", "1", "--seed", "130399"]}},
    "curve": {"ceiling": 60.0, "runs": {
        "curve10_arc1": TEN + ["--split", "scripts/a10/curve_arc1.json", "--reps", "3", "--seed", "130301"],
        "curve10_arc1_mid": TEN + ["--split", "scripts/a10/curve_arc1_mid.json", "--reps", "3", "--seed", "130301"],
        "curve10_arc2": TEN + ["--split", "scripts/a10/curve_arc2.json", "--reps", "3", "--seed", "130301", "--data-root", "data/arc_agi_2"]}},
    "confirm": {"ceiling": 40.0, "runs": {
        "confirm10_arc1": ["--split", "scripts/a30/confirm_arc1.json"] + CONFIRM,
        "confirm10_arc1_mid": ["--split", "scripts/a30/confirm_arc1_mid.json"] + CONFIRM,
        "confirm10_arc2": ["--split", "scripts/a30/confirm_arc2.json", "--data-root", "data/arc_agi_2"] + CONFIRM}},
    # 25 agents (amendment 4). --defer-waves queues each phase as one wave from a single thread, so even the 11,505
    # deliberations of the largest list go out together without a thread per waiting call.
    "curve25": {"ceiling": 150.0, "runs": {
        "curve25_arc1": C25 + ["--split", "scripts/a10/curve_arc1.json"],
        "curve25_arc1_mid": C25 + ["--split", "scripts/a10/curve_arc1_mid.json"],
        "curve25_arc2": C25 + ["--split", "scripts/a10/curve_arc2.json", "--data-root", "data/arc_agi_2"]}},
}


def key() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("no key")


def balance(k: str) -> float:
    req = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": "Bearer " + k})
    c = json.load(urllib.request.urlopen(req, timeout=30))["data"]
    return c["total_credits"] - c["total_usage"]


def ledger_state(paths) -> dict:
    """Spending read from the runs' batch ledgers: what finished batches reported, and how many requests are in flight."""
    cost = 0.0; open_n: dict[str, int] = {}; batches = finished = unpriced = failed_requests = 0
    for p in paths:
        if not pathlib.Path(p).exists():
            continue
        for line in pathlib.Path(p).read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") == "submitted":
                open_n[e["batch"]] = e["n"]; batches += 1
            elif e.get("event") == "finished":
                open_n.pop(e["batch"], None); finished += 1
                failed_requests += (e.get("failed") or 0) + (e.get("missing") or 0)
                if isinstance(e.get("cost"), (int, float)):
                    cost += e["cost"]
                else:   # no cost on the batch object: price its tokens, or allow for every request
                    unpriced += 1
                    pt, ct = e.get("prompt_tokens"), e.get("completion_tokens")
                    cost += (pt / 1e6 * 0.05 + ct / 1e6 * 0.25) if isinstance(pt, int) and isinstance(ct, int) else e["n"] * IN_FLIGHT_ALLOWANCE
    in_flight = sum(open_n.values())
    return {"cost": round(cost, 4), "in_flight": in_flight, "committed": round(cost + in_flight * IN_FLIGHT_ALLOWANCE, 4),
            "batches": batches, "finished": finished, "unpriced": unpriced, "failed_requests": failed_requests}


def attach_and_watch(step: str, cfg: dict, out_root: pathlib.Path, done_path: pathlib.Path, once: bool = False) -> None:
    """Watch a step's runs that an earlier watcher started and is no longer to be relied on (for instance because the
    ceiling was changed by amendment): the same log, the same stop rules, the pids read from the log."""
    import re
    log_path = out_root / f"watch_{step}.log"
    pids: dict[str, int] = {}
    for line in log_path.read_text().splitlines():
        m = re.search(r"started (\S+) pid (\d+)", line)
        if m and m.group(1) in cfg["runs"]:
            pids[m.group(1)] = int(m.group(2))   # the latest start of each run

    def alive(pid: int) -> bool:
        try:
            os.kill(pid, 0); return True
        except OSError:
            return False

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        if not once:
            with open(log_path, "a") as f:
                f.write(line + "\n")
        print(line, flush=True)

    ledgers = [ROOT / f"runs/a30/{name}/batch_ledger.jsonl" for name in cfg["runs"]]
    k = key(); t0 = time.time(); stopped = False
    log(f"attached to {step}: {len(pids)} runs, {sum(alive(p) for p in pids.values())} alive; stop if this step's committed spend > {cfg['ceiling']} or balance < {FLOOR}")
    while any(alive(p) for p in pids.values()):
        s = ledger_state(ledgers)
        try:
            bal = balance(k)
        except Exception as e:  # noqa: BLE001
            log(f"balance check failed ({type(e).__name__}); ledger {s}"); bal = None
        log(f"running {sum(alive(p) for p in pids.values())}/{len(pids)} | batches {s['finished']}/{s['batches']} finished, {s['in_flight']} requests in flight | "
            f"spent {s['cost']:.2f} committed {s['committed']:.2f} | balance {bal if bal is None else round(bal, 2)} | attached {round((time.time() - t0) / 60)} min")
        if once:
            return
        if not stopped and (s["committed"] > cfg["ceiling"] or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the runs (batches already submitted still finish and are billed)")
            for p in pids.values():
                if alive(p):
                    os.killpg(p, signal.SIGTERM)
            stopped = True
        time.sleep(60)
    time.sleep(5)
    s = ledger_state(ledgers); summaries = {n: (out_root / n / "summary.json").exists() for n in pids}
    try:
        bal = balance(k)
    except Exception:  # noqa: BLE001
        bal = None
    log(f"DONE {step}: summaries {sum(summaries.values())}/{len(summaries)}; spent {s['cost']:.2f} (committed {s['committed']:.2f}); "
        f"failed requests {s['failed_requests']}; balance {bal}" + ("; STOPPED BY RULE" if stopped else ""))
    done_path.write_text(json.dumps({"step": step, "launched": True, "attached": True, "summaries": summaries, "ledger": s,
                                     "stopped_by_rule": stopped, "ceiling": cfg["ceiling"], "balance_at_end": bal}, indent=1))


def main() -> None:
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step not in STEPS:
        raise SystemExit("usage: run_and_watch.py <" + "|".join(STEPS) + "> [--detach] [--resume]")
    out_root = ROOT / "runs/a30"; out_root.mkdir(parents=True, exist_ok=True)
    resume = "--resume" in sys.argv
    attach = "--attach" in sys.argv   # watch runs that are already going (started by an earlier watcher), with this ceiling
    if "--detach" in sys.argv:
        log = open(out_root / f"watch_{step}.out", "a")
        p = subprocess.Popen(["caffeinate", "-i", PY, "-u", str(pathlib.Path(__file__).resolve())] + [x for x in sys.argv[1:] if x != "--detach"],
                             cwd=ROOT, stdout=log,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"watcher for {step} started in its own session, pid {p.pid}; log runs/a30/watch_{step}.log")
        return
    cfg = dict(STEPS[step]); done_path = out_root / f"watch_{step}.done"
    if "--ceiling" in sys.argv:   # a ceiling changed by amendment
        cfg["ceiling"] = float(sys.argv[sys.argv.index("--ceiling") + 1])
    if attach:
        attach_and_watch(step, cfg, out_root, done_path, once="--once" in sys.argv)
        return
    if resume:
        if done_path.exists():   # keep the stopped attempt's record under another name
            os.replace(done_path, out_root / f"watch_{step}.done.before_resume_{time.strftime('%Y%m%d_%H%M%S')}")
    else:
        if done_path.exists():
            raise SystemExit(f"{done_path} exists: this step has already run (results are never overwritten)")
        for name in cfg["runs"]:
            if (out_root / name).exists():
                raise SystemExit(f"runs/a30/{name} exists: refusing to overwrite a run (use --resume to continue a stopped step)")
    log_path = out_root / f"watch_{step}.log"

    def log(msg: str) -> None:
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(log_path, "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    k = key(); bal0 = balance(k)
    log(f"launch {step}{' (resume)' if resume else ''}: balance {bal0:.2f}; stop if this step's committed spend > {cfg['ceiling']} or balance < {FLOOR}")
    if resume:
        sys.path.insert(0, str(ROOT))
        from evo_blackboard.agents.batch_client import recover
        os.environ.setdefault("OPENROUTER_API_KEY", k)
        for name in cfg["runs"]:
            log(f"collected for {name}: {recover(str(out_root / name / 'cache'))}")
    if bal0 < FLOOR + cfg["ceiling"]:
        log(f"NOT LAUNCHED: balance {bal0:.2f} is below floor + ceiling ({FLOOR + cfg['ceiling']:.2f})")
        done_path.write_text(json.dumps({"step": step, "launched": False, "balance": bal0})); return
    procs = {}; ledgers = []
    for name, extra in cfg["runs"].items():
        ledger = f"runs/a30/{name}/batch_ledger.jsonl"; ledgers.append(ROOT / ledger)
        batch = json.dumps({"provider": "anthropic", "max_requests": 1000, "ledger": ledger, "cache": f"runs/a30/{name}/cache",
                            "sync_below": 200})   # amendment 6: up to 200 stragglers go through the synchronous endpoint
        cmd = (["caffeinate", "-i", PY, "-u", cfg.get("script", "scripts/a12/curve_n.py")] + cfg.get("common", COMMON) + extra
               + ["--batch-json", batch, "--out", f"runs/a30/{name}"])
        if resume and "script" in cfg and (out_root / name / "generations.jsonl").exists():
            cmd.append("--resume")   # the evolution script restarts at its first unfinished generation
        (out_root / name).parent.mkdir(parents=True, exist_ok=True)
        procs[name] = subprocess.Popen(cmd, cwd=ROOT, stdout=open(out_root / f"{name}.log", "a" if resume else "w"), stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        log(f"started {name} pid {procs[name].pid}")
    stopped = False; t0 = time.time(); tick = 10 if step == "smoke" else 60
    while any(p.poll() is None for p in procs.values()):
        time.sleep(tick)
        s = ledger_state(ledgers)
        try:
            bal = balance(k)
        except Exception as e:  # noqa: BLE001 - a failed balance check must not end the watch
            log(f"balance check failed ({type(e).__name__}); ledger {s}"); bal = None
        running = [n for n, p in procs.items() if p.poll() is None]
        log(f"running {len(running)}/{len(procs)} | batches {s['finished']}/{s['batches']} finished, {s['in_flight']} requests in flight | "
            f"spent {s['cost']:.2f} committed {s['committed']:.2f} | balance {bal if bal is None else round(bal, 2)} | {round((time.time() - t0) / 60)} min")
        if not stopped and (s["committed"] > cfg["ceiling"] or (bal is not None and bal < FLOOR)):
            log("STOP RULE: ending the runs (batches already submitted still finish and are billed)")
            for p in procs.values():
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            stopped = True
    time.sleep(5)
    s = ledger_state(ledgers); codes = {n: p.returncode for n, p in procs.items()}
    summaries = {n: (out_root / n / "summary.json").exists() for n in procs}
    try:
        bal = balance(k)
    except Exception:  # noqa: BLE001
        bal = None
    log(f"DONE {step}: exit codes {codes}; summaries {summaries}; spent {s['cost']:.2f} (committed {s['committed']:.2f}); "
        f"failed requests {s['failed_requests']}; balance {bal}; {round((time.time() - t0) / 60)} min" + ("; STOPPED BY RULE" if stopped else ""))
    done_path.write_text(json.dumps({"step": step, "launched": True, "exit_codes": codes, "summaries": summaries, "ledger": s,
                                     "stopped_by_rule": stopped, "balance_at_start": bal0, "balance_at_end": bal,
                                     "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


if __name__ == "__main__":
    main()
