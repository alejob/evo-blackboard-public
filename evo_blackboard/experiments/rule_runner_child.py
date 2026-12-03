"""A19 rule runner, the inside of the box: the program validator and the child-side runner.

This one file is used in two places, so both sides apply the same rules:
  * the parent (the experiment, Python 3.12) imports `validate` and `grid_error` from it: the first layer;
  * the boxed child runs this exact source (`python3.9 -I -S -B -c <this file>` under sandbox-exec). The child reads one
    JSON payload on stdin, checks that the OS sandbox is active, sets resource limits, validates the program again,
    runs it in a restricted namespace and writes one JSON line per event to stdout.

It must stay Python 3.9-compatible (the Command Line Tools interpreter) and import only the standard library. The
layers, from the outside in, are described in rule_runner.py; this file holds layers 1 (validator) and 2 (restricted
namespace and child-side limits)."""
from __future__ import annotations

import ast

MAX_SOURCE_CHARS = 20000
MAX_SIDE = 30
RECURSION_LIMIT = 5000
ALLOWED_MODULES = ("copy", "itertools", "collections", "math", "functools", "operator")
BUILTIN_WHITELIST = ("len", "range", "enumerate", "zip", "min", "max", "sum", "sorted", "reversed", "list", "tuple", "dict",
                     "set", "frozenset", "abs", "any", "all", "map", "filter", "int", "bool", "divmod", "round", "isinstance",
                     # added 2026-10-03 at review, before any live call: harmless names that ordinary grid code uses
                     "str", "float", "iter", "next", "Exception", "ValueError", "IndexError", "KeyError", "TypeError",
                     "StopIteration", "ZeroDivisionError",
                     "True", "False", "None")
# What each allowed module exposes inside the box. None: every public name except DENIED_ATTRIBUTES. The program gets a
# fresh module object holding only these names, so module internals (copy.types, functools' imports) are absent.
MODULE_EXPORTS = {
    "copy": ("copy", "deepcopy"),
    "collections": ("ChainMap", "Counter", "OrderedDict", "defaultdict", "deque", "namedtuple"),
    "functools": ("cache", "cmp_to_key", "lru_cache", "partial", "reduce"),
    "itertools": None,
    "math": None,
    "operator": None,
}
# Attribute names refused anywhere in a program (and absent from the module objects): calls or attribute access by a
# runtime string, frames and code objects (a route back to the real builtins), type machinery and module internals.
DENIED_ATTRIBUTES = frozenset((
    "attrgetter", "methodcaller", "format", "format_map", "update_wrapper", "wraps",
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame", "ag_code", "ag_await",
    "f_back", "f_builtins", "f_code", "f_globals", "f_locals", "f_trace", "tb_frame", "tb_next", "with_traceback",
    "co_code", "co_consts", "co_names", "mro", "types", "weakref", "dispatch_table", "sys", "os", "builtins", "modules",
    "abc"))

_ALLOWED_NODES = tuple(getattr(ast, n) for n in (
    "Module", "FunctionDef", "Lambda", "arguments", "arg", "Return", "Assign", "AugAssign", "AnnAssign", "For", "While",
    "If", "Break", "Continue", "Pass", "Expr", "Try", "ExceptHandler", "Raise", "Assert", "Delete", "Import",
    "ImportFrom", "alias", "Nonlocal", "BoolOp", "BinOp", "UnaryOp", "IfExp", "Dict", "Set", "ListComp", "SetComp",
    "DictComp", "GeneratorExp", "comprehension", "Yield", "YieldFrom", "Compare", "Call", "keyword", "Constant",
    "Attribute", "Subscript", "Starred", "Name", "List", "Tuple", "Slice", "NamedExpr", "JoinedStr", "FormattedValue",
    "Load", "Store", "Del", "And", "Or", "Add", "Sub", "Mult", "MatMult", "Div", "Mod", "Pow", "LShift", "RShift",
    "BitOr", "BitXor", "BitAnd", "FloorDiv", "Invert", "Not", "UAdd", "USub", "Eq", "NotEq", "Lt", "LtE", "Gt", "GtE",
    "Is", "IsNot", "In", "NotIn") + tuple(n for n in ("Index", "ExtSlice") if hasattr(ast, n)))


def _exported(module: str, name: str) -> bool:
    names = MODULE_EXPORTS[module]
    if name.startswith("_") or name in DENIED_ATTRIBUTES:
        return False
    return names is None or name in names


def _check_tree(tree) -> list:
    errors = []
    bound = set()
    loaded = []
    lambdas = []
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            errors.append("not allowed: " + type(node).__name__)
            continue
        names = []
        if isinstance(node, ast.Name):
            names.append(node.id)
            if isinstance(node.ctx, ast.Load):
                loaded.append(node.id)
            else:
                bound.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
            if node.attr in DENIED_ATTRIBUTES:
                errors.append("attribute not allowed: " + node.attr)
        elif isinstance(node, ast.keyword):
            if node.arg is not None:
                names.append(node.arg)
        elif isinstance(node, ast.arg):
            names.append(node.arg)
            bound.add(node.arg)
        elif isinstance(node, ast.FunctionDef):
            names.append(node.name)
            bound.add(node.name)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                names.append(node.name)
                bound.add(node.name)
        elif isinstance(node, ast.Nonlocal):
            names.extend(node.names)
        elif isinstance(node, ast.Lambda):
            lambdas.append(node)
        elif isinstance(node, ast.Import):
            for a in node.names:
                names.extend([a.name] + ([a.asname] if a.asname else []))
                if a.name not in ALLOWED_MODULES:
                    errors.append("import not allowed: " + a.name)
                bound.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in ALLOWED_MODULES:
                errors.append("import not allowed: " + "." * (node.level or 0) + (node.module or ""))
            for a in node.names:
                names.extend([a.name] + ([a.asname] if a.asname else []))
                if a.name == "*":
                    errors.append("import * not allowed")
                elif node.module in ALLOWED_MODULES and not _exported(node.module, a.name):
                    errors.append("not available from " + node.module + ": " + a.name)
                bound.add(a.asname or a.name)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (str, bytes)) and ("__" in node.value if isinstance(node.value, str) else b"__" in node.value):
                errors.append("double underscore in a string constant")
        for n in names:
            if n.startswith("_") and n != "_":   # a lone _ (throwaway variable) is allowed; every other _name is not
                errors.append("name starts with an underscore: " + n)
    for lam in lambdas:
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(lam)):
            errors.append("yield inside a lambda")
    allowed = set(BUILTIN_WHITELIST)
    for n in sorted(set(loaded)):
        if n not in bound and n not in allowed:
            errors.append("unknown name: " + n)
    if not any(isinstance(s, ast.FunctionDef) and s.name == "transform" for s in tree.body):
        errors.append("no top-level def transform(grid)")
    seen = set()
    return [e for e in errors if not (e in seen or seen.add(e))]


def _parse(src):
    return ast.parse(src, filename="<program>", mode="exec", feature_version=(3, 9))


def validate(src) -> list:
    """Layer 1. Return the reasons a program is refused; an empty list means it may run in the box."""
    if not isinstance(src, str):
        return ["program is not a string"]
    if len(src) > MAX_SOURCE_CHARS:
        return ["program longer than %d characters" % MAX_SOURCE_CHARS]
    try:
        tree = _parse(src)
    except SyntaxError as e:
        return ["syntax error: " + str(e.msg)[:200]]
    except Exception as e:   # noqa: BLE001 - null bytes, nesting limits: refuse, never raise
        return ["unparseable: " + type(e).__name__]
    try:
        return _check_tree(tree)
    except Exception as e:   # noqa: BLE001
        return ["could not check the program: " + type(e).__name__]


def grid_error(g):
    """None if g is a rectangular list of lists of ints 0-9, at most 30 x 30; otherwise the reason it is not."""
    if type(g) is not list:
        return "not a list of rows"
    if not g:
        return "no rows"
    if len(g) > MAX_SIDE:
        return "more than %d rows" % MAX_SIDE
    width = None
    for row in g:
        if type(row) is not list:
            return "a row is not a list"
        if not row:
            return "an empty row"
        if len(row) > MAX_SIDE:
            return "more than %d columns" % MAX_SIDE
        if width is None:
            width = len(row)
        elif len(row) != width:
            return "rows of different lengths"
        for cell in row:
            if type(cell) is not int:
                return "a cell is not an integer"
            if not 0 <= cell <= 9:
                return "a cell outside 0-9"
    return None


# ------------------------------------------------------------------------------------------------ child side (layer 2)

def _module_proxy(name):
    import sys
    real = sys.modules[name]
    proxy = type(sys)(name)
    for attr in (MODULE_EXPORTS[name] or [a for a in dir(real) if not a.startswith("_")]):
        if _exported(name, attr) and hasattr(real, attr):
            setattr(proxy, attr, getattr(real, attr))
    return proxy


def _restricted_builtins(proxies):
    import builtins

    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in proxies:
            raise ImportError("import of %r is not allowed" % (name,))
        return proxies[name]

    table = {n: getattr(builtins, n) for n in BUILTIN_WHITELIST if n not in ("True", "False", "None")}
    table["__import__"] = safe_import
    return table


def _sandbox_canary():
    """Our own code, before any program runs: refuse to run if the OS sandbox is not in force."""
    import errno
    import os
    import socket
    failures = []
    try:
        os.listdir("/Users")
        failures.append("/Users is readable")
    except PermissionError:
        pass
    except OSError as e:
        failures.append("/Users probe: " + type(e).__name__)
    try:
        open("a19_canary_probe", "w").close()
        failures.append("the working folder is writable")
        os.remove("a19_canary_probe")
    except PermissionError:
        pass
    except OSError as e:
        failures.append("write probe: " + type(e).__name__)
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.settimeout(1.0)
            s.connect(("127.0.0.1", 9))
            failures.append("a loopback connection succeeded")
        except PermissionError:
            pass
        except OSError as e:
            if e.errno != errno.EPERM:
                failures.append("sockets are allowed")
        finally:
            s.close()
    except PermissionError:
        pass
    except OSError as e:
        failures.append("socket probe: " + type(e).__name__)
    return failures


def _set_limits(cpu_seconds):
    import resource
    applied = {}
    for name, value in (("RLIMIT_CPU", (cpu_seconds, cpu_seconds + 1)), ("RLIMIT_NPROC", (0, 0)), ("RLIMIT_CORE", (0, 0)),
                        ("RLIMIT_NOFILE", (64, 64)), ("RLIMIT_AS", (1 << 30, 1 << 30)), ("RLIMIT_DATA", (1 << 30, 1 << 30))):
        try:
            resource.setrlimit(getattr(resource, name), value)
            applied[name] = True
        except (ValueError, OSError, AttributeError):   # macOS refuses RLIMIT_AS and RLIMIT_DATA; the parent watches memory
            applied[name] = False
    return applied


def child_main():
    import builtins
    import copy
    import json
    import sys
    for m in ALLOWED_MODULES:
        __import__(m)
    out = sys.stdout

    def emit(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    payload = json.loads(sys.stdin.read())
    src, inputs = payload["src"], payload["inputs"]
    do_validate = payload.get("validate", True) is not False
    restricted = payload.get("restricted", True) is not False
    limits = payload.get("limits", True) is not False
    refused = _sandbox_canary()
    if refused:
        emit({"kind": "refused", "error": "sandbox not in force: " + "; ".join(refused)})
        return
    applied = _set_limits(int(payload.get("cpu_seconds", 6))) if limits else {}
    emit({"kind": "started", "limits": applied})
    if do_validate:
        errors = validate(src)
        if errors:
            emit({"kind": "rejected", "errors": errors})
            return
    if limits:
        sys.setrecursionlimit(RECURSION_LIMIT)
    proxies = {m: _module_proxy(m) for m in ALLOWED_MODULES}
    namespace = {"__builtins__": _restricted_builtins(proxies) if restricted else builtins.__dict__, "__name__": "program"}
    try:
        code = compile(_parse(src) if do_validate else src, "<program>", "exec")
        exec(code, namespace)
        fn = namespace.get("transform")
        if not callable(fn):
            raise NameError("transform is not defined")
    except BaseException as e:   # noqa: BLE001 - any failure to load is reported, never raised
        emit({"kind": "load_error", "error": (type(e).__name__ + ": " + str(e))[:300]})
        return
    emit({"kind": "loaded"})
    for i, grid in enumerate(inputs):
        try:
            result = fn(copy.deepcopy(grid))
            reason = grid_error(result)
            if reason:
                emit({"kind": "result", "i": i, "ok": False, "error": "invalid grid: " + reason})
            else:
                emit({"kind": "result", "i": i, "ok": True, "grid": result})
        except BaseException as e:   # noqa: BLE001 - RecursionError, MemoryError, anything the program raises
            emit({"kind": "result", "i": i, "ok": False, "error": ("crash: " + type(e).__name__ + ": " + str(e))[:300]})
    emit({"kind": "done"})


if __name__ == "__main__":
    child_main()
