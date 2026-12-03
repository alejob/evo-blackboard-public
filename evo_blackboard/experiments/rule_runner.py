"""A19: the locked box (the rule runner). Model-written programs run here and nowhere else.

A coder (A19) writes, for each posted proposal, a Python function transform(grid) implementing that proposal's rule. The
box runs each program on every worked example's input and on the test input, and `judge` turns the outcome into the
tool report's verdict (FITS, FAILS or COULD NOT VERIFY; rule in `judge`).

Defense in depth, from the outside in:
  4. Process control (this file). One child process per program, started with an empty environment, a fresh temporary
     working folder, the program and its inputs as JSON on stdin and results as JSON lines on stdout. A wall-clock
     timeout (default 6 s) kills the child's whole process group; stdout is capped at 2 MB; a memory watchdog reads the
     child's physical footprint every 10 ms and kills it above 512 MB (macOS refuses RLIMIT_AS and RLIMIT_DATA, so
     the child cannot cap itself); at most 8 boxes run at once. The parent re-checks every grid the child returns. On
     SIGTERM or SIGINT (a stop rule) the runners stop new boxes, kill the running ones and remove their folders before
     exiting (`install_stop_handlers`), so no program outlives its watchdog.
  3. The OS sandbox: sandbox-exec with PROFILE. No network and no sockets; no file writes; file contents readable only
     for the interpreter and the system libraries, and nothing at all (not even metadata) under /Users or /Volumes; no
     fork; no exec except the interpreter itself; no signals to, or inspection of, other processes; no Mach service
     lookups, IPC, IOKit, preferences, Apple events or app launching. The interpreter is the Command Line Tools
     Python 3.9, which lives outside /Users, run with -I -S -B.
  2. The child (rule_runner_child.py) first checks that the sandbox is in force and refuses to run otherwise; sets
     CPU-time (the timeout; hard 1 s later), process (0), core-file (0) and file-descriptor (64) limits and a recursion
     limit of 5000; then
     runs the program with only the whitelisted builtins and an import hook that hands out stripped copies of the six
     allowed modules; and checks each output as a grid.
  1. The validator (rule_runner_child.validate), run here before launch and again inside the child.

Only tests may switch the inner layers off (`run_unchecked_for_tests`), to show what the outer layers stop on their own."""
from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import json
import math
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from evo_blackboard.experiments import rule_runner_child as _child
from evo_blackboard.experiments.rule_runner_child import (ALLOWED_MODULES, BUILTIN_WHITELIST, DENIED_ATTRIBUTES,  # noqa: F401
                                                          MAX_SIDE, MAX_SOURCE_CHARS, grid_error, validate)

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
CLT_FRAMEWORK = "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework"
CLT_PYTHON = CLT_FRAMEWORK + "/Versions/3.9/bin/python3.9"
CLT_PYTHON_APP = CLT_FRAMEWORK + "/Versions/3.9/Resources/Python.app/Contents/MacOS/Python"   # python3.9 re-executes this
DEFAULT_TIMEOUT_S = 6.0
MAX_STDOUT_BYTES = 2_000_000
MAX_STDERR_BYTES = 20_000
MEMORY_LIMIT_BYTES = 512 * 2 ** 20
POLL_S = 0.01
DEFAULT_PARALLEL = 8
FITS, FAILS, CNV = "FITS", "FAILS", "COULD NOT VERIFY"
CHILD_SOURCE = pathlib.Path(_child.__file__).read_text()

PROFILE = f"""(version 1)
(allow default)
(deny network*)
(deny file-write*)
(deny file-read-data)
(allow file-read-data
    (literal "/")
    (subpath "{CLT_FRAMEWORK}")
    (subpath "/usr/lib")
    (subpath "/System/Library")
    (subpath "/System/Volumes/Preboot/Cryptexes")
    (subpath "/private/var/db/dyld")
    (literal "/dev/null")
    (literal "/dev/urandom")
    (literal "/dev/random"))
(deny file-read* (subpath "/Users"))
(deny file-read* (subpath "/Volumes"))
(deny process-fork)
(deny process-exec)
(allow process-exec (literal "{CLT_PYTHON}") (literal "{CLT_PYTHON_APP}"))
(deny signal)
(allow signal (target self))
(deny process-info*)
(allow process-info* (target self))
(deny mach-lookup)
(deny mach-register)
(deny ipc-posix*)
(deny ipc-sysv*)
(deny system-socket)
(deny iokit-open)
(deny sysctl-write)
(deny nvram*)
(deny user-preference*)
(deny appleevent-send)
(deny lsopen)
(deny distributed-notification-post)
(deny job-creation)
"""

_slots = threading.BoundedSemaphore(DEFAULT_PARALLEL)
# Every started box is registered under _live_lock in the same critical section that starts it, and no box starts once
# _stopping is set, so a stop handler that takes the lock sees every box that could still be running.
_live: set = set()
_live_lock = threading.RLock()
_stopping = threading.Event()
_work_root: str | None = None


def _work_dir() -> str:
    """A fresh empty working folder for one box, under one folder per process that is removed at exit."""
    global _work_root
    with _live_lock:
        if _work_root is None or not os.path.isdir(_work_root):
            _work_root = tempfile.mkdtemp(prefix="a19boxes_")
            atexit.register(shutil.rmtree, _work_root, True)
        return tempfile.mkdtemp(prefix="box_", dir=_work_root)


def set_parallel(n: int) -> None:
    """How many boxes may run at once across all threads (default 8)."""
    global _slots
    _slots = threading.BoundedSemaphore(max(1, int(n)))


def kill_all_boxes(stop_new: bool = False) -> int:
    """Kill every box still running (their process groups); with stop_new, no box may start afterwards. Returns how
    many were running."""
    with _live_lock:
        if stop_new:
            _stopping.set()
        procs = list(_live)
    for proc in procs:
        _kill_group(proc)
    return len(procs)


def install_stop_handlers() -> None:
    """For the experiment runners (main thread only): on SIGTERM (a stop rule) or SIGINT, stop new boxes, kill every
    running one and remove their folders before exiting, so no program outlives its watchdog. Logs are flushed record
    by record, so nothing finished is lost."""
    def stop(signum, frame):
        kill_all_boxes(stop_new=True)
        with _live_lock:
            if _work_root:
                shutil.rmtree(_work_root, ignore_errors=True)
        os._exit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)


# ------------------------------------------------------------------------------------------- memory watchdog (macOS)

class _RusageInfoV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
        "diskio_byteswritten")]


_libproc: Any = None


def _load_libproc():
    global _libproc
    if _libproc is None:
        try:
            lib = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")
            lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.proc_pid_rusage.restype = ctypes.c_int
            _libproc = lib
        except (OSError, AttributeError):
            _libproc = False
    return _libproc or None


def footprint_bytes(pid: int) -> int | None:
    """The physical memory footprint of a process (what Activity Monitor shows), or None if it cannot be read."""
    lib = _load_libproc()
    if lib is None:
        return None
    info = _RusageInfoV2()
    if lib.proc_pid_rusage(int(pid), 2, ctypes.byref(info)) != 0:   # 2 = RUSAGE_INFO_V2
        return None
    return int(info.phys_footprint)


def box_problem() -> str | None:
    """None if the box can run on this machine; otherwise the reason it cannot (every program is then refused)."""
    if sys.platform != "darwin":
        return "the box needs macOS (sandbox-exec)"
    for path in (SANDBOX_EXEC, CLT_PYTHON, CLT_PYTHON_APP):
        if not os.access(path, os.X_OK):
            return f"missing or not executable: {path}"
    if _load_libproc() is None:
        return "the memory watchdog cannot read process footprints (libproc)"
    return None


# ------------------------------------------------------------------------------------------------- one child process

def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the child's process group (it leads its own session). Never after the child has been reaped: its id
    could then belong to another process."""
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


def _launch(payload: dict, timeout_s: float, memory_limit: int) -> dict:
    """Run one child to its end under the outer limits. Returns how it ended, its JSON events and a stderr tail."""
    problem = box_problem()
    if problem:
        return {"ended": "box_unavailable", "error": problem, "events": [], "returncode": None, "stderr": "",
                "seconds": 0.0, "peak_mb": None}
    data = json.dumps(payload).encode()
    with _slots:
        t0 = time.monotonic()
        with _live_lock:
            if _stopping.is_set():
                return {"ended": "launch_failed", "error": "the run is stopping", "events": [], "returncode": None,
                        "stderr": "", "seconds": 0.0, "peak_mb": None}
            work = _work_dir()
            try:
                proc = subprocess.Popen([SANDBOX_EXEC, "-p", PROFILE, CLT_PYTHON, "-I", "-S", "-B", "-c", CHILD_SOURCE],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={},
                                        cwd=work, start_new_session=True, close_fds=True)
            except OSError as e:
                shutil.rmtree(work, ignore_errors=True)
                return {"ended": "launch_failed", "error": f"{type(e).__name__}: {e}"[:300], "events": [],
                        "returncode": None, "stderr": "", "seconds": round(time.monotonic() - t0, 3), "peak_mb": None}
            _live.add(proc)
        try:
            return _watch(proc, data, t0, timeout_s, memory_limit)
        finally:
            with _live_lock:
                _live.discard(proc)
            shutil.rmtree(work, ignore_errors=True)


def _watch(proc: subprocess.Popen, data: bytes, t0: float, timeout_s: float, memory_limit: int) -> dict:
    """Feed the child, drain its output under the caps, and kill it on timeout, memory or output overflow."""
    out, err, overflow = bytearray(), bytearray(), threading.Event()

    def feed():
        try:
            proc.stdin.write(data)
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def drain(stream, buf, cap, flag):
        while True:
            chunk = stream.read1(65536)
            if not chunk:
                return
            room = cap - len(buf)
            if len(chunk) > room:
                buf.extend(chunk[:max(room, 0)])
                if flag is not None:
                    flag.set()
            else:
                buf.extend(chunk)

    threads = [threading.Thread(target=feed, daemon=True),
               threading.Thread(target=drain, args=(proc.stdout, out, MAX_STDOUT_BYTES, overflow), daemon=True),
               threading.Thread(target=drain, args=(proc.stderr, err, MAX_STDERR_BYTES, None), daemon=True)]
    for t in threads:
        t.start()
    ended, peak = None, 0
    while proc.poll() is None:
        if time.monotonic() - t0 > timeout_s:
            ended = "timeout"
        elif overflow.is_set():
            ended = "stdout_overflow"
        else:
            fp = footprint_bytes(proc.pid)
            if fp is not None:
                peak = max(peak, fp)
                if fp > memory_limit:
                    ended = "memory_limit"
        if ended:
            _kill_group(proc)
            break
        time.sleep(POLL_S)
    proc.wait()
    for t in threads:
        t.join(timeout=5)
    for stream in (proc.stdout, proc.stderr):
        try:
            stream.close()
        except OSError:
            pass
    if ended is None and overflow.is_set():
        ended = "stdout_overflow"
    events = []
    for line in bytes(out).split(b"\n"):
        try:
            e = json.loads(line)
        except (ValueError, RecursionError):   # whatever the child prints, the parent never raises
            continue
        if isinstance(e, dict):
            events.append(e)
    return {"ended": ended or "exited", "returncode": proc.returncode, "events": events,
            "stderr": bytes(err[-2000:]).decode("utf-8", "replace"), "seconds": round(time.monotonic() - t0, 3),
            "peak_mb": round(peak / 2 ** 20, 1) if peak else None}


_ENDED_WORDS = {"timeout": "timed out", "memory_limit": "used too much memory", "stdout_overflow": "wrote too much output",
                "box_unavailable": "the box is unavailable", "launch_failed": "the box could not start", "crashed": "crashed"}
BOX_FAILURES = ("refused", "box_unavailable", "launch_failed")   # the box's fault, not the program's


def _interpret(raw: dict, n_inputs: int) -> dict:
    """The run as the experiment records it: a status, and one {"ok", "grid", "error"} per input, in order."""
    events = raw["events"]
    kinds = [e.get("kind") for e in events]
    outputs: list[dict | None] = [None] * n_inputs
    for e in events:   # the last line for an input wins: the runner writes it after the program's call has returned
        i = e.get("i")
        if e.get("kind") != "result" or type(i) is not int or not 0 <= i < n_inputs:
            continue
        if e.get("ok") is True:
            reason = grid_error(e.get("grid"))   # never trust the child: re-check every grid
            outputs[i] = ({"ok": True, "grid": e["grid"], "error": None} if reason is None
                          else {"ok": False, "grid": None, "error": "invalid grid: " + reason})
        else:
            outputs[i] = {"ok": False, "grid": None, "error": str(e.get("error"))[:300]}
    validator_errors: list[str] = []
    error = None
    rc = raw["returncode"]
    if raw["ended"] in ("box_unavailable", "launch_failed"):
        status, error = raw["ended"], raw.get("error")
    elif "refused" in kinds:
        status = "refused"
        error = next(str(e.get("error"))[:300] for e in events if e.get("kind") == "refused")
    elif "rejected" in kinds:
        status = "rejected"
        validator_errors = [str(x)[:200] for x in next(e for e in events if e.get("kind") == "rejected").get("errors") or []]
    elif "load_error" in kinds:
        status = "load_error"
        error = next(str(e.get("error"))[:300] for e in events if e.get("kind") == "load_error")
    elif raw["ended"] in ("timeout", "memory_limit", "stdout_overflow"):
        status = raw["ended"]
    elif "done" in kinds and rc == 0:
        status = "ok"
    elif rc == -signal.SIGXCPU:   # the child's CPU limit: a timeout by another clock
        status, error = "timeout", "CPU time limit"
    else:
        status = "crashed"
        how = (f"killed by {signal.Signals(-rc).name}" if isinstance(rc, int) and rc < 0 and -rc in signal.valid_signals()
               else f"exit code {rc}")
        error = (how + "; " + raw.get("stderr", "")[-200:].strip()).strip("; ")
    word = _ENDED_WORDS.get(status, status.replace("_", " "))
    outputs = [o if o is not None else {"ok": False, "grid": None, "error": "not run: " + word} for o in outputs]
    return {"status": status, "ran": True, "validator_errors": validator_errors, "error": error, "outputs": outputs,
            "seconds": raw["seconds"], "returncode": raw["returncode"], "peak_mb": raw["peak_mb"]}


def run_program(src: str, inputs: list, timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    """Validate one program, then run it in the box on each input (a fresh deep copy each time). Returns
    {"status", "ran", "validator_errors", "error", "outputs": [{"ok", "grid", "error"} per input], "seconds",
    "returncode", "peak_mb"}; status is ok, rejected, load_error, timeout, memory_limit, stdout_overflow, crashed,
    refused, launch_failed or box_unavailable (the last three are the box's fault, not the program's: BOX_FAILURES).
    Never raises on anything the program does."""
    errors = validate(src)
    if errors:
        return {"status": "rejected", "ran": False, "validator_errors": errors, "error": None,
                "outputs": [{"ok": False, "grid": None, "error": "not run: rejected"} for _ in inputs],
                "seconds": 0.0, "returncode": None, "peak_mb": None}
    raw = _launch({"src": src, "inputs": inputs, "cpu_seconds": max(1, math.ceil(timeout_s))}, timeout_s, MEMORY_LIMIT_BYTES)
    return _interpret(raw, len(inputs))


def run_unchecked_for_tests(src: str, inputs: list, timeout_s: float = DEFAULT_TIMEOUT_S, *, validate: bool = False,
                            restricted: bool = False, limits: bool = False,
                            memory_limit: int = MEMORY_LIMIT_BYTES) -> dict:
    """TESTS ONLY. Run a program in the box with the inner layers (validator, restricted namespace, child limits)
    switched off as asked, so a test can show what the OS sandbox and the process controls stop on their own. The
    sandbox canaries still run. Refuses to run outside pytest."""
    if "pytest" not in sys.modules:
        raise RuntimeError("run_unchecked_for_tests is for the test suite only")
    payload = {"src": src, "inputs": inputs, "validate": validate, "restricted": restricted, "limits": limits,
               "cpu_seconds": max(1, math.ceil(timeout_s))}
    return _interpret(_launch(payload, timeout_s, memory_limit), len(inputs))


def run_many(jobs: list[tuple[str, list]], timeout_s: float = DEFAULT_TIMEOUT_S, max_workers: int = DEFAULT_PARALLEL) -> list[dict]:
    """Run many (program, inputs) jobs, at most max_workers (and the global box limit) at once; results in job order."""
    with ThreadPoolExecutor(max(1, max_workers)) as ex:
        return list(ex.map(lambda job: run_program(job[0], job[1], timeout_s), jobs))


def self_check() -> None:
    """Fail closed: raise unless the box runs a trivial program correctly and refuses a forbidden one."""
    problem = box_problem()
    if problem:
        raise RuntimeError("the box cannot run here: " + problem)
    good = run_program("def transform(grid):\n    return [row[::-1] for row in grid]\n", [[[1, 2], [3, 4]]], 10.0)
    if good["status"] != "ok" or good["outputs"][0]["grid"] != [[2, 1], [4, 3]]:
        raise RuntimeError(f"the box failed its self-check: {good['status']} {good['error']}")
    if run_program("import os\ndef transform(grid):\n    return grid\n", [[[1]]])["status"] != "rejected":
        raise RuntimeError("the validator failed its self-check")


# ------------------------------------------------------------------------------------------------------ the verdict

def _shape(g) -> list[int]:
    return [len(g), len(g[0])]


_STATUS_REASON = {
    "rejected": "the program was rejected by the checker",
    "load_error": "the program failed when loaded",
    "timeout": "the program timed out",
    "memory_limit": "the program used too much memory",
    "stdout_overflow": "the program wrote too much output",
    "crashed": "the program crashed",
    "refused": "the box refused to run it",
    "box_unavailable": "the box is unavailable",
    "launch_failed": "the box could not start",
}


def judge(run: dict | None, posted, example_outputs: list, *, no_program_reason: str | None = None) -> dict:
    """The verdict for one program on one proposal (A19's registered rule). run["outputs"][0] is the test input, then
    one output per worked example, in order.
      FITS             the output on the test input is exactly the proposal's posted grid, and every worked example's
                       output is reproduced exactly;
      FAILS            the output on the test input is exactly the posted grid, and at least one worked example comes out
                       as a valid grid that is wrong (cells differ, or the shape differs);
      COULD NOT VERIFY anything else: no program, rejected, failed to load, crashed, timed out, invalid grid or no output
                       on the test input, a test output other than the posted grid, an unreadable proposal, or a test
                       match where no example is wrong but at least one could not be checked (crash, timeout, invalid).
    A crash or invalid grid on an example is never counted as "wrong": FAILS needs a definite wrong answer."""
    n = len(example_outputs)
    blank = {"verdict": CNV, "reason": None, "status": None, "reproduces_posted": None, "test_error": None,
             "examples": [], "constant_output": False}
    if run is None:
        return {**blank, "reason": no_program_reason or "no program was written for this proposal"}
    out = run["outputs"]
    test = out[0]
    examples = []
    for i, expected in enumerate(example_outputs):
        o = out[1 + i]
        if not o["ok"]:
            examples.append({"status": "error", "error": o["error"]})
        elif _shape(o["grid"]) != _shape(expected):
            examples.append({"status": "fail", "shape_mismatch": True, "expected_shape": _shape(expected),
                             "got_shape": _shape(o["grid"])})
        else:
            diff = sum(a != b for ra, rb in zip(o["grid"], expected) for a, b in zip(ra, rb))
            examples.append({"status": "pass" if diff == 0 else "fail", "shape_mismatch": False,
                             "cells_differing": diff, "cells": len(expected) * len(expected[0])})
    ok_grids = [o["grid"] for o in out if o["ok"]]
    res = {**blank, "status": run["status"], "examples": examples,
           "reproduces_posted": (test["grid"] == posted) if test["ok"] else None,
           "test_error": None if test["ok"] else test["error"],
           "constant_output": len(ok_grids) >= 2 and all(g == ok_grids[0] for g in ok_grids)}
    if posted is None:
        return {**res, "reason": "the proposal is unreadable"}
    if run["status"] in _STATUS_REASON and not test["ok"]:
        return {**res, "reason": _STATUS_REASON[run["status"]]}
    if not test["ok"]:
        word = "returned an invalid grid" if (test["error"] or "").startswith("invalid grid") else "crashed"
        return {**res, "reason": f"the program {word} on the test input"}
    if not res["reproduces_posted"]:
        return {**res, "reason": "the program's test output is not this proposal's posted answer"}
    if n and all(e["status"] == "pass" for e in examples):
        return {**res, "verdict": FITS}
    if any(e["status"] == "fail" for e in examples):
        return {**res, "verdict": FAILS}
    return {**res, "reason": "a worked example could not be checked"}


def check_program(src: str | None, train_pairs: list, test_input, posted, timeout_s: float = DEFAULT_TIMEOUT_S) -> tuple[dict | None, dict]:
    """Run one program for one proposal and judge it. train_pairs: objects with .input and .output (ArcPair) or
    (input, output) tuples. Returns (the run, or None if there was no program or the proposal is unreadable; the
    verdict)."""
    pairs = [(p.input, p.output) if hasattr(p, "input") else tuple(p) for p in train_pairs]
    expected = [o for _, o in pairs]
    if src is None:
        return None, judge(None, posted, expected)
    if posted is None:
        return None, judge(None, posted, expected, no_program_reason="the proposal is unreadable")
    run = run_program(src, [test_input] + [i for i, _ in pairs], timeout_s)
    return run, judge(run, posted, expected)
