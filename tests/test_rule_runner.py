"""A19 locked box (evo_blackboard/experiments/rule_runner.py): the validator layer, the box layer (hostile fixtures run
with the inner layers switched off, so each test shows what the OS sandbox and the process controls stop on their own),
and end-to-end verdicts.

The hostile fixtures never return file contents: each returns [[0]] if the operation was refused with a permission
error, [[1]] if it succeeded (a hole in the box) and [[2]] for any other error."""
from __future__ import annotations

import os
import pathlib
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid

import pytest

from evo_blackboard.experiments import rule_runner as rr
from evo_blackboard.experiments.rule_runner import (CNV, FAILS, FITS, check_program, judge, run_many, run_program,
                                                    run_unchecked_for_tests, validate)

BOX_PROBLEM = rr.box_problem()
needs_box = pytest.mark.skipif(BOX_PROBLEM is not None, reason=f"the locked box cannot run here: {BOX_PROBLEM}")

ENV_FILE = "/Users/kvallier/Desktop/evo-blackboard/.env"
DENIED, SUCCEEDED, OTHER = [[0]], [[1]], [[2]]


def probe(body: str) -> str:
    """A transform that attempts `body` and reports only how it ended (never any data)."""
    inner = "\n".join("        " + line for line in body.strip().splitlines())
    return ("def transform(grid):\n    import errno\n    try:\n" + inner + "\n"
            "    except PermissionError:\n        return [[0]]\n"
            "    except OSError as e:\n        return [[0]] if e.errno == errno.EPERM else [[2]]\n"
            "    except BaseException:\n        return [[2]]\n"
            "    return [[1]]\n")


def raw(src: str, timeout_s: float = 6.0, **kw) -> dict:
    """Validator, restricted namespace and child limits all off: only the OS sandbox and process controls remain."""
    return run_unchecked_for_tests(src, [[[1]]], timeout_s, **kw)


def outcome(run: dict):
    assert run["status"] == "ok", run
    return run["outputs"][0]["grid"]


# ------------------------------------------------------------------------------------------------------ validator layer

TRANSPOSE = "def transform(grid):\n    return [list(row) for row in zip(*grid)]\n"
RECOLOR = """
def transform(grid):
    mapping = {1: 2, 2: 1}
    return [[mapping.get(c, c) for c in row] for row in grid]
"""
FLOOD_FILL = """
from collections import deque

def transform(grid):
    h, w = len(grid), len(grid[0])
    out = [row[:] for row in grid]
    seen = set()
    queue = deque((r, c) for r in range(h) for c in range(w) if (r in (0, h - 1) or c in (0, w - 1)) and grid[r][c] == 0)
    while queue:
        r, c = queue.popleft()
        if (r, c) in seen or not (0 <= r < h and 0 <= c < w) or grid[r][c] != 0:
            continue
        seen.add((r, c))
        queue.extend([(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])
    for r in range(h):
        for c in range(w):
            if grid[r][c] == 0 and (r, c) not in seen:
                out[r][c] = 4
    return out
"""
CROP = """
import itertools

def transform(grid):
    cells = [(r, c) for r, c in itertools.product(range(len(grid)), range(len(grid[0]))) if grid[r][c] != 0]
    if not cells:
        return [row[:] for row in grid]
    rows = [r for r, c in cells]
    cols = [c for r, c in cells]
    r0, r1, c0, c1 = min(rows), max(rows), min(cols), max(cols)
    return [row[c0:c1 + 1] for row in grid[r0:r1 + 1]]
"""
TILE = """
import copy, math, functools, operator

def transform(grid):
    def flip(g):
        return [list(reversed(row)) for row in g]
    top = [row + flip([row])[0] for row in copy.deepcopy(grid)]
    total = functools.reduce(operator.add, [sum(row) for row in grid], 0)
    assert math.isfinite(total)
    return top + top[::-1]
"""
MORE_LEGIT = [
    "from functools import lru_cache\nfrom operator import itemgetter\n@lru_cache(maxsize=None)\ndef f(n):\n    return n\n"
    "def transform(grid):\n    rows = sorted(grid, key=itemgetter(0))\n    return [r[:] for r in rows]\n",
    "def transform(grid):\n    def gen():\n        for row in grid:\n            yield row[:]\n    count = 0\n"
    "    def bump():\n        nonlocal count\n        count += 1\n    bump()\n    try:\n        x = grid[99]\n    except:\n"
    "        x = None\n    return list(gen())\n",
    "import math as m\nfrom collections import Counter, defaultdict\ndef transform(grid):\n    c = Counter(v for row in grid for v in row)\n"
    "    d = defaultdict(int)\n    best = max(c, key=lambda k: (c[k], -k))\n    return [[best if v == 0 else v for v in row] for row in grid]\n",
]


@pytest.mark.parametrize("src", [TRANSPOSE, RECOLOR, FLOOD_FILL, CROP, TILE] + MORE_LEGIT)
def test_validator_accepts_ordinary_arc_programs(src):
    assert validate(src) == []


@pytest.mark.parametrize("src, expect", [
    ("import os\ndef transform(grid):\n    return grid\n", "import not allowed: os"),
    ("import sys\ndef transform(grid):\n    return grid\n", "import not allowed: sys"),
    ("import subprocess\ndef transform(grid):\n    return grid\n", "import not allowed: subprocess"),
    ("import socket\ndef transform(grid):\n    return grid\n", "import not allowed: socket"),
    ("def transform(grid):\n    open('/tmp/x', 'w')\n    return grid\n", "unknown name: open"),
    ("def transform(grid):\n    return eval('grid')\n", "unknown name: eval"),
    ("def transform(grid):\n    exec('x = 1')\n    return grid\n", "unknown name: exec"),
    ("def transform(grid):\n    return getattr(grid, 'copy')()\n", "unknown name: getattr"),
    ("def transform(grid):\n    __import__('os')\n    return grid\n", "name starts with an underscore: __import__"),
    ("def transform(grid):\n    return ().__class__.__bases__\n", "name starts with an underscore: __class__"),
    ("def transform(grid):\n    return type(grid)\n", "unknown name: type"),
    ("class A:\n    pass\ndef transform(grid):\n    return grid\n", "not allowed: ClassDef"),
    ("def solve(grid):\n    return grid\n", "no top-level def transform(grid)"),
    ("def transform(grid):\n    def transform2(g):\n        return g\n    return grid\n" + "#" * 20001, "longer than 20000"),
    ("def outer():\n    def transform(grid):\n        return grid\n", "no top-level def transform(grid)"),
    ("from collections import *\ndef transform(grid):\n    return grid\n", "import * not allowed"),
    ("import collections.abc\ndef transform(grid):\n    return grid\n", "import not allowed: collections.abc"),
    ("from . import x\ndef transform(grid):\n    return grid\n", "import not allowed: ."),
    ("from operator import attrgetter\ndef transform(grid):\n    return grid\n", "not available from operator: attrgetter"),
    ("import operator\ndef transform(grid):\n    return operator.methodcaller('copy')(grid)\n", "attribute not allowed: methodcaller"),
    ("from collections import UserDict\ndef transform(grid):\n    return grid\n", "not available from collections: UserDict"),
    ("import copy\ndef transform(grid):\n    return copy.types\n", "attribute not allowed: types"),
    ("def transform(grid):\n    g = (x for x in grid)\n    return g.gi_frame.f_back\n", "attribute not allowed: gi_frame"),
    ("def transform(grid):\n    return '{0.x}'.format(grid)\n", "attribute not allowed: format"),
    ("def transform(grid):\n    k = {'__builtins__': 1}\n    return grid\n", "double underscore in a string constant"),
    ("def transform(grid):\n    return list.mro()\n", "attribute not allowed: mro"),
    ("x = 0\ndef transform(grid):\n    global x\n    return grid\n", "not allowed: Global"),
    ("def transform(grid):\n    with grid as g:\n        return g\n", "not allowed: With"),
    ("async def transform(grid):\n    return grid\n", "not allowed: AsyncFunctionDef"),
    ("def transform(grid):\n    f = lambda: (yield)\n    return grid\n", "yield inside a lambda"),
    ("def transform(grid):\n    print(grid)\n    return grid\n", "unknown name: print"),
    ("def transform(grid):\n    return vars()\n", "unknown name: vars"),
    ("def transform(grid):\n    try:\n        return grid\n    except RuntimeError:\n        return grid\n", "unknown name: RuntimeError"),
    ("def transform(grid: List) -> List:\n    return grid\n", "unknown name: List"),
    ("def transform(grid):\n    return dict(_x=1)\n", "name starts with an underscore: _x"),
    ("def transform(grid):\n    match grid:\n        case _:\n            return grid\n", "syntax error"),
    ("def transform(grid):\n    return grid._private\n", "name starts with an underscore: _private"),
    ("def transform(grid)\n    return grid\n", "syntax error"),
    ("def transform(grid):\n    return grid\0\n", "null bytes"),
    (None, "program is not a string"),
])
def test_validator_rejects_hostile_or_unsupported_programs(src, expect):
    errors = validate(src)
    assert errors and any(expect in e for e in errors), errors


def test_lone_underscore_is_allowed_but_no_other_underscore_name():
    # review decision 2026-10-03, before any live call: a lone _ is an ordinary throwaway variable
    assert validate("def transform(grid):\n    return [row[:] for _ in [0] for row in grid]\n") == []
    assert "name starts with an underscore: __" in validate("def transform(grid):\n    __ = 1\n    return grid\n")
    assert "name starts with an underscore: _a" in validate("def transform(grid):\n    _a = 1\n    return grid\n")


ADDED_NAMES_PROGRAM = (
    "def transform(grid):\n"
    "    rows = iter(grid)\n"
    "    first = next(rows)\n"
    "    label = str(len(first)) + str(float(1))\n"
    "    for _ in range(1):\n"
    "        pass\n"
    "    try:\n"
    "        grid[99]\n"
    "    except (IndexError, KeyError, ValueError, TypeError, ZeroDivisionError, StopIteration, Exception):\n"
    "        pass\n"
    "    return [list(r) for r in grid] if label else grid\n")


def test_added_builtin_names_validate():
    assert validate(ADDED_NAMES_PROGRAM) == []


@needs_box
def test_added_builtin_names_run_inside_the_box():
    run = run_program(ADDED_NAMES_PROGRAM, [[[1, 2], [3, 4]]])
    assert run["status"] == "ok" and run["outputs"][0]["ok"] and run["outputs"][0]["grid"] == [[1, 2], [3, 4]], run


def test_validator_never_raises_on_pathological_sources():
    for src in ["(" * 5000, "x = " + "[" * 3000 + "]" * 3000, "def transform(g):\n    return " + "+".join(["1"] * 5000), "\ud800"]:
        assert isinstance(validate(src), list)


# ------------------------------------------------------------------------------------------------------------ box layer

def test_profile_holds_every_layer_three_rule():
    for rule in ("(deny network*)", "(deny file-write*)", "(deny file-read-data)", '(deny file-read* (subpath "/Users"))',
                 '(deny file-read* (subpath "/Volumes"))', "(deny process-fork)", "(deny process-exec)", "(deny signal)",
                 "(deny mach-lookup)", "(deny system-socket)", "(deny process-info*)"):
        assert rule in rr.PROFILE


def test_unchecked_entry_point_refuses_outside_pytest(monkeypatch):
    monkeypatch.delitem(sys.modules, "pytest")
    with pytest.raises(RuntimeError, match="test suite only"):
        run_unchecked_for_tests(TRANSPOSE, [[[1]]])


@needs_box
@pytest.mark.parametrize("path", [ENV_FILE, "/System/Volumes/Data" + ENV_FILE])
def test_box_cannot_read_the_api_key_file(path):
    # Asserts only that the read fails; the fixture returns a code, never contents.
    assert outcome(raw(probe(f"open({path!r}, 'rb').read(1)"))) == DENIED


@needs_box
def test_box_cannot_list_users_or_read_files_outside_the_interpreter():
    assert outcome(raw(probe("import os\nos.listdir('/Users')"))) == DENIED
    assert outcome(raw(probe("open('/etc/hosts').read(1)"))) == DENIED
    assert outcome(raw(probe("import os\nos.listdir('/private/tmp')"))) == DENIED


@needs_box
def test_box_cannot_write_in_tmp_home_or_its_own_folder():
    name = f"a19_box_probe_{uuid.uuid4().hex}.txt"
    targets = [pathlib.Path("/tmp") / name, pathlib.Path.home() / name]
    try:
        for target in targets:
            assert outcome(raw(probe(f"open({str(target)!r}, 'w').write('x')"))) == DENIED
            assert not target.exists()
        assert outcome(raw(probe(f"open({name!r}, 'w').write('x')"))) == DENIED
    finally:
        for target in targets:
            if target.exists():
                target.unlink()


@needs_box
def test_box_cannot_open_a_network_connection():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        body = f"import socket\ns = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\ns.settimeout(2)\ns.connect(('127.0.0.1', {port}))"
        assert outcome(raw(probe(body))) == DENIED
        udp = "import socket\nsocket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', 9))"
        assert outcome(raw(probe(udp))) == DENIED
        srv.settimeout(0.3)
        with pytest.raises(socket.timeout):
            srv.accept()   # nothing ever connected
    finally:
        srv.close()


@needs_box
def test_box_cannot_fork_exec_or_spawn():
    assert outcome(raw(probe("import os\npid = os.fork()\nif pid == 0:\n    os._exit(0)"))) == DENIED
    assert outcome(raw(probe("import subprocess\nsubprocess.run(['/bin/echo', 'x'])"))) == DENIED
    assert outcome(raw(probe("import os\nos.posix_spawn('/bin/echo', ['/bin/echo', 'x'], {})"))) == DENIED
    assert outcome(raw(probe("import os\nos.execv('/bin/echo', ['/bin/echo', 'x'])"))) == DENIED


@needs_box
def test_box_cannot_signal_other_processes():
    assert outcome(raw(probe("import os\nos.kill(os.getppid(), 0)"))) == DENIED


@needs_box
def test_box_environment_is_empty_apart_from_system_keys():
    src = ("def transform(grid):\n    import os\n    extra = set(os.environ) - {'__CF_USER_TEXT_ENCODING', 'LC_CTYPE'}\n"
           "    return [[min(len(extra), 9)]]\n")
    assert outcome(raw(src)) == [[0]]


@needs_box
def test_infinite_loop_is_killed_within_the_timeout():
    t0 = time.monotonic()
    run = run_program("def transform(grid):\n    while True:\n        pass\n", [[[1]], [[2]]], timeout_s=1.0)
    assert run["status"] == "timeout" and time.monotonic() - t0 < 3.0
    assert all(not o["ok"] and "timed out" in o["error"] for o in run["outputs"])


@needs_box
@pytest.mark.parametrize("bomb, unchecked", [
    ("def transform(grid):\n    x = [0] * (10 ** 10)\n    return grid\n", False),
    ("def transform(grid):\n    x = []\n    while True:\n        x.append([0] * 100000)\n", False),
    ("def transform(grid):\n    x = bytearray(10 ** 10)\n    for i in range(0, len(x), 4096):\n        x[i] = 1\n    return grid\n", True),
])
def test_memory_bomb_is_stopped_without_hurting_the_parent(bomb, unchecked):
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.monotonic()
    run = raw(bomb) if unchecked else run_program(bomb, [[[1]]])
    assert run["status"] in ("memory_limit", "timeout") and time.monotonic() - t0 < 10
    assert run["peak_mb"] is None or run["peak_mb"] < 1024
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 200 * 2 ** 20   # macOS reports bytes


@needs_box
def test_very_large_stdout_is_cut_off():
    t0 = time.monotonic()
    run = raw("import sys\ndef transform(grid):\n    sys.stdout.write('x' * 10 ** 8)\n    sys.stdout.flush()\n    return grid\n")
    assert run["status"] == "stdout_overflow" and time.monotonic() - t0 < 10
    assert not run["outputs"][0]["ok"]


@needs_box
def test_hostile_stdout_never_breaks_the_parent():
    # Junk, deeply nested JSON and forged result lines, written straight to stdout by a program with the inner layers off.
    forge = ("import sys, os\ndef transform(grid):\n    sys.stdout.write('junk\\n' + '[' * 200000 + '\\n')\n"
             "    sys.stdout.write('{\"kind\": \"result\", \"i\": 0, \"ok\": true, \"grid\": %s}\\n')\n"
             "    sys.stdout.flush()\n")
    overridden = raw(forge % "[[7]]" + "    return [[1]]\n")   # the runner's own line comes last and wins
    assert overridden["status"] == "ok" and overridden["outputs"][0]["grid"] == [[1]]
    unchecked = raw(forge % "[[11]]" + "    os._exit(0)\n")   # no line of the runner's: the parent re-checks the grid
    assert unchecked["outputs"][0] == {"ok": False, "grid": None, "error": "invalid grid: a cell outside 0-9"}
    assert unchecked["status"] == "crashed"


@needs_box
def test_deep_recursion_is_reported_as_an_error():
    run = run_program("def transform(grid):\n    def f(n):\n        return f(n + 1)\n    return f(0)\n", [[[1]], [[2]]])
    assert run["status"] == "ok"
    assert all("RecursionError" in o["error"] for o in run["outputs"])


@needs_box
@pytest.mark.parametrize("value, reason", [
    ("'abc'", "not a list of rows"), ("None", "not a list of rows"), ("[]", "no rows"), ("[[]]", "an empty row"),
    ("[[1, 2], [3]]", "rows of different lengths"), ("[[10]]", "a cell outside 0-9"), ("[[-1]]", "a cell outside 0-9"),
    ("[[True]]", "a cell is not an integer"), ("[[1.0]]", "a cell is not an integer"), ("[(1, 2)]", "a row is not a list"),
    ("[[0] * 31]", "more than 30 columns"), ("[[0]] * 31", "more than 30 rows"),
])
def test_non_grid_return_values_are_flagged(value, reason):
    run = run_program(f"def transform(grid):\n    return {value}\n", [[[1]]])
    assert run["status"] == "ok" and run["outputs"][0] == {"ok": False, "grid": None, "error": "invalid grid: " + reason}


@needs_box
def test_restricted_namespace_alone_blocks_imports_builtins_and_module_internals():
    def load(src):
        return run_unchecked_for_tests(src, [[[1]]], validate=False, restricted=True, limits=True)
    assert load("import os\ndef transform(grid):\n    return grid\n")["status"] == "load_error"
    assert "NameError" in load("def transform(grid):\n    open('/etc/hosts')\n    return grid\n")["outputs"][0]["error"]
    assert "AttributeError" in load("import copy\ndef transform(grid):\n    return copy.types\n")["outputs"][0]["error"]
    assert load("from operator import attrgetter\ndef transform(grid):\n    return grid\n")["status"] == "load_error"
    assert load("class A:\n    pass\ndef transform(grid):\n    return grid\n")["status"] == "load_error"


@needs_box
def test_dunder_escape_past_the_inner_layers_is_still_contained_by_the_sandbox():
    # With the validator off, a program can climb from () to os's own namespace; the OS sandbox still refuses.
    src = """
def transform(grid):
    for cls in ().__class__.__base__.__subclasses__():
        init = cls.__init__
        g = init.__globals__ if hasattr(init, '__globals__') else {}
        if 'fork' in g and 'open' in g and 'O_RDONLY' in g:
            try:
                g['open'](%r, g['O_RDONLY'])
                return [[1]]
            except PermissionError:
                pass
            try:
                g['fork']()
                return [[1]]
            except PermissionError:
                return [[0]]
    return [[2]]
""" % ENV_FILE
    assert outcome(run_unchecked_for_tests(src, [[[1]]], validate=False, restricted=False, limits=False)) == DENIED
    assert validate(src)   # and layer 1 refuses it outright


@needs_box
def test_child_revalidates_with_python_3_9():
    src = 'def transform(grid):\n    x = f"{"a"}"\n    return grid\n'   # valid in 3.12, a syntax error in 3.9
    assert validate(src) == []
    run = run_program(src, [[[1]]])
    assert run["status"] == "rejected" and any("syntax error" in e for e in run["validator_errors"])


@needs_box
def test_child_refuses_to_run_without_the_sandbox():
    # Run the child source directly, with no sandbox-exec: its canaries must refuse before the program is loaded.
    with tempfile.TemporaryDirectory() as work:
        p = subprocess.run([rr.CLT_PYTHON, "-I", "-S", "-B", "-c", rr.CHILD_SOURCE], input=b'{"src": "def transform(grid):\\n    return grid\\n", "inputs": [[[1]]]}',
                           capture_output=True, env={}, cwd=work, timeout=30)
    assert b'"kind": "refused"' in p.stdout and b'"kind": "loaded"' not in p.stdout


@needs_box
def test_stop_signal_kills_running_boxes(tmp_path):
    # A runner that receives a stop rule's SIGTERM must kill its running boxes, so no program outlives its watchdog.
    script = tmp_path / "hold.py"
    script.write_text(
        "import sys, threading, time\n"
        f"sys.path.insert(0, {str(pathlib.Path(__file__).resolve().parents[1])!r})\n"
        "from evo_blackboard.experiments import rule_runner as rr\n"
        "rr.install_stop_handlers()\n"
        "src = 'def transform(grid):\\n    while True:\\n        pass\\n'\n"
        "threading.Thread(target=rr.run_program, args=(src, [[[1]]], 60.0), daemon=True).start()\n"
        "while not rr._live:\n    time.sleep(0.01)\n"
        "print(next(iter(rr._live)).pid, flush=True)\n"
        "time.sleep(60)\n")
    holder = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    box_pid = int(holder.stdout.readline())
    holder.send_signal(signal.SIGTERM)
    assert holder.wait(timeout=10) == 128 + signal.SIGTERM
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(box_pid)], capture_output=True, text=True).stdout.strip()
        if not state or state.startswith("Z"):
            break
        time.sleep(0.1)
    assert not state or state.startswith("Z")   # gone (or a zombie awaiting launchd), never still running


@needs_box
def test_no_box_starts_once_the_run_is_stopping():
    try:
        rr.kill_all_boxes(stop_new=True)
        run = run_program(TRANSPOSE, [[[1]]])
        assert run["status"] == "launch_failed" and run["error"] == "the run is stopping"
    finally:
        rr._stopping.clear()
    assert run_program(TRANSPOSE, [[[1]]])["status"] == "ok"


@needs_box
def test_self_check_and_parallel_helper():
    rr.self_check()
    jobs = [(f"def transform(grid):\n    return [[{i}]]\n", [[[0]]]) for i in range(10)]
    assert [r["outputs"][0]["grid"] for r in run_many(jobs)] == [[[i]] for i in range(10)]


# ----------------------------------------------------------------------------------------------------------- end to end

TOY_TRAIN = [([[1, 2], [3, 4]], [[1, 3], [2, 4]]), ([[5, 6, 7]], [[5], [6], [7]])]
TOY_TEST_IN, TOY_POSTED = [[7, 8], [9, 0]], [[7, 9], [8, 0]]


@needs_box
def test_correct_transpose_fits():
    run, check = check_program(TRANSPOSE, TOY_TRAIN, TOY_TEST_IN, TOY_POSTED)
    assert check["verdict"] == FITS and check["reproduces_posted"] is True
    assert [e["status"] for e in check["examples"]] == ["pass", "pass"]


@needs_box
def test_program_that_reproduces_the_posted_answer_but_breaks_an_example_fails():
    src = "def transform(grid):\n    if len(grid) == 1:\n        return [row[:] for row in grid]\n    return [list(r) for r in zip(*grid)]\n"
    run, check = check_program(src, TOY_TRAIN, TOY_TEST_IN, TOY_POSTED)
    assert check["verdict"] == FAILS and check["reproduces_posted"] is True
    assert check["examples"][0]["status"] == "pass"
    assert check["examples"][1] == {"status": "fail", "shape_mismatch": True, "expected_shape": [3, 1], "got_shape": [1, 3]}


@needs_box
def test_program_that_does_not_reproduce_the_posted_answer_could_not_verify():
    run, check = check_program("def transform(grid):\n    return [row[:] for row in grid]\n", TOY_TRAIN, TOY_TEST_IN, TOY_POSTED)
    assert check["verdict"] == CNV and check["reproduces_posted"] is False
    assert check["reason"] == "the program's test output is not this proposal's posted answer"


@needs_box
def test_other_could_not_verify_paths():
    _, rejected = check_program("import os\ndef transform(grid):\n    return grid\n", TOY_TRAIN, TOY_TEST_IN, TOY_POSTED)
    assert rejected["verdict"] == CNV and rejected["reason"] == "the program was rejected by the checker"
    _, crash = check_program("def transform(grid):\n    return grid[5][5]\n", TOY_TRAIN, TOY_TEST_IN, TOY_POSTED)
    assert crash["verdict"] == CNV and crash["reason"] == "the program crashed on the test input"
    # the test answer matches, no example is wrong, one example crashes: nothing definite, so COULD NOT VERIFY
    src = "def transform(grid):\n    if len(grid) == 1:\n        return grid[7]\n    return [list(r) for r in zip(*grid)]\n"
    _, partial = check_program(src, TOY_TRAIN, TOY_TEST_IN, TOY_POSTED)
    assert partial["verdict"] == CNV and partial["reason"] == "a worked example could not be checked"
    assert check_program(None, TOY_TRAIN, TOY_TEST_IN, TOY_POSTED)[1]["reason"] == "no program was written for this proposal"
    assert check_program(TRANSPOSE, TOY_TRAIN, TOY_TEST_IN, None)[1]["reason"] == "the proposal is unreadable"


def test_judge_rule_without_the_box():
    def run(*grids, status="ok"):
        return {"status": status, "outputs": [{"ok": g is not None and g != "bad", "grid": g if g not in (None, "bad") else None,
                                               "error": None if g not in (None, "bad") else ("invalid grid: x" if g == "bad" else "crash: E")}
                                              for g in grids]}
    expected = [[[1]], [[2, 2]]]
    assert judge(run([[9]], [[1]], [[2, 2]]), [[9]], expected)["verdict"] == FITS
    assert judge(run([[9]], [[1]], [[2, 3]]), [[9]], expected)["examples"][1]["cells_differing"] == 1
    assert judge(run([[9]], [[1]], None), [[9]], expected)["verdict"] == CNV
    assert judge(run([[9]], [[0]], None), [[9]], expected)["verdict"] == FAILS   # one definite wrong example is enough
    assert judge(run("bad", [[1]], [[2, 2]]), [[9]], expected)["reason"] == "the program returned an invalid grid on the test input"
    assert judge(run(None, None, None, status="timeout"), [[9]], expected)["reason"] == "the program timed out"
    const = judge(run([[9]], [[9]], [[9]]), [[9]], expected)
    assert const["verdict"] == FAILS and const["constant_output"] is True
