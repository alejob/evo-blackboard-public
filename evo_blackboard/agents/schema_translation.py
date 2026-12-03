"""Strict structured-output translation and verification for API workers.

V10G's schema constraint defines the worker's legal action space, so it is
part of the protocol's scientific identity: it must be preserved exactly or
the run must fail. Two layers achieve that.

LAYER 1 -- translation (best expressible, exact only).
`translate_to_strict_schema` rewrites a canonical schema into the strict
OpenAI-dialect subset accepted by OpenRouter `response_format`. Only
provably equivalent rewrites are permitted:

  * integer `minimum`/`maximum` -> `enum` over the finite integer range.
    Equivalent on integers by enumeration.
  * `oneOf` -> `anyOf`, permitted ONLY when the branches are provably
    disjoint (distinct `const` discriminators), which the graph-coloring
    generator guarantees by construction. Verified, not assumed.

Constructs with no strict-dialect equivalent (`minItems`, `maxItems`,
`uniqueItems`, `minLength`, `maxLength`) are DROPPED FROM THE WIRE SCHEMA ONLY and recorded in
`unenforced_server_side`; layer 2 still enforces them. Any keyword outside
the audited vocabulary raises `SchemaTranslationError` -- an unrecognised
construct is never approximated or silently ignored.

LAYER 2 -- verification (complete, always on).
`validate_instance` checks a parsed completion against the ORIGINAL
untranslated schema. This is the actual guarantee. Some OpenRouter models
and providers accept `response_format` and then ignore it without raising,
so server-side enforcement alone cannot be fail-closed. Callers must treat a
validation failure as a hard run failure and must never fall back to
prompt-only JSON.
"""
from __future__ import annotations

from typing import Any

# Exhaustively enumerated from graph_coloring_structured_output_schema across
# 160 parameter combinations (all modes x minimal/single/parent-aware x
# required_node x excluded_moves x move bounds). Any keyword outside this set
# aborts translation; extend it only after re-running that audit. maxLength
# additionally covers the v3.1 ARC rationale contract, enforced locally.
AUDITED_KEYWORDS = frozenset({
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "const", "oneOf", "anyOf", "minimum", "maximum",
    "minItems", "maxItems", "uniqueItems", "minLength", "maxLength",
    "description", "title",
})

# Expressible in the strict dialect and kept on the wire.
_STRICT_SAFE = frozenset({
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "const", "anyOf", "description", "title",
})

# Audited, inexpressible in the strict dialect; enforced client-side only.
_CLIENT_ONLY = frozenset({"minItems", "maxItems", "uniqueItems", "minLength", "maxLength"})

_MAX_ENUM_EXPANSION = 4096


class SchemaTranslationError(ValueError):
    """A schema construct could not be translated exactly."""


class SchemaValidationError(ValueError):
    """A completion violated the original schema. Always fatal to the run."""


def translate_to_strict_schema(schema: Any, *, _path: str = "$") -> tuple[Any, list[str]]:
    """Return (strict_schema, unenforced_server_side_paths).

    Raises SchemaTranslationError on any construct outside the audited set.
    """
    if isinstance(schema, bool):
        return schema, []
    if not isinstance(schema, dict):
        raise SchemaTranslationError(f"{_path}: schema node must be an object")

    unknown = set(schema) - AUDITED_KEYWORDS
    if unknown:
        raise SchemaTranslationError(
            f"{_path}: unaudited schema keyword(s) {sorted(unknown)}; refusing to "
            "approximate. Extend the audit deliberately."
        )

    out: dict[str, Any] = {}
    dropped: list[str] = []

    for key in _CLIENT_ONLY & set(schema):
        dropped.append(f"{_path}.{key}")

    # integer bounds -> exact enum over the finite range
    has_bounds = "minimum" in schema or "maximum" in schema
    if has_bounds:
        if schema.get("type") != "integer":
            raise SchemaTranslationError(
                f"{_path}: minimum/maximum translation is defined only for integers"
            )
        lo, hi = schema.get("minimum"), schema.get("maximum")
        if lo is None or hi is None:
            raise SchemaTranslationError(
                f"{_path}: unbounded integer range cannot be enumerated exactly"
            )
        if int(lo) != lo or int(hi) != hi:
            raise SchemaTranslationError(f"{_path}: non-integer bound")
        span = int(hi) - int(lo) + 1
        if span <= 0:
            raise SchemaTranslationError(f"{_path}: empty integer range")
        if span > _MAX_ENUM_EXPANSION:
            raise SchemaTranslationError(
                f"{_path}: integer range of {span} exceeds enumeration cap"
            )
        out["type"] = "integer"
        out["enum"] = list(range(int(lo), int(hi) + 1))

    for key, value in schema.items():
        if key in _CLIENT_ONLY or key in {"minimum", "maximum"}:
            continue
        if key == "properties":
            props = {}
            for name, sub in value.items():
                sub_strict, sub_dropped = translate_to_strict_schema(
                    sub, _path=f"{_path}.{name}")
                props[name] = sub_strict
                dropped.extend(sub_dropped)
            out["properties"] = props
        elif key == "items":
            sub_strict, sub_dropped = translate_to_strict_schema(
                value, _path=f"{_path}[]")
            out["items"] = sub_strict
            dropped.extend(sub_dropped)
        elif key in {"oneOf", "anyOf"}:
            branches = []
            for i, sub in enumerate(value):
                sub_strict, sub_dropped = translate_to_strict_schema(
                    sub, _path=f"{_path}.{key}[{i}]")
                branches.append(sub_strict)
                dropped.extend(sub_dropped)
            if key == "oneOf":
                _require_disjoint(value, _path)
            out["anyOf"] = branches
        elif key in _STRICT_SAFE:
            if key == "type" and has_bounds:
                continue
            out[key] = value
        else:  # pragma: no cover - guarded by the unknown check above
            raise SchemaTranslationError(f"{_path}: unhandled keyword {key!r}")

    # The strict dialect requires an explicit `type` on every schema node. The
    # generator emits bare `{"const": ...}` discriminators (valid JSON Schema),
    # which the provider rejects with
    #   "In context=(...), schema must have a 'type' key".
    # Inferring the type from the literal is exact: {"const": "v1"} and
    # {"type": "string", "const": "v1"} accept exactly the same values.
    if "type" not in out and ("const" in out or "enum" in out):
        out["type"] = _infer_literal_type(out, _path)

    # strict mode requires closed objects with every property required
    if out.get("type") == "object" and "properties" in out:
        out.setdefault("additionalProperties", False)
        out["required"] = list(out["properties"])
    return out, dropped


_JSON_TYPES: list[tuple[type | tuple[type, ...], str]] = [
    (bool, "boolean"),      # before int: bool is a subclass of int
    (int, "integer"),
    (float, "number"),
    (str, "string"),
    (list, "array"),
    (dict, "object"),
]


def _infer_literal_type(node: dict[str, Any], path: str) -> str:
    values = [node["const"]] if "const" in node else list(node["enum"])
    if not values:
        raise SchemaTranslationError(f"{path}: empty enum has no inferable type")
    inferred = set()
    for value in values:
        if value is None:
            inferred.add("null")
            continue
        for python_type, json_type in _JSON_TYPES:
            if isinstance(value, python_type):
                inferred.add(json_type)
                break
        else:
            raise SchemaTranslationError(
                f"{path}: cannot infer a JSON type for literal {value!r}")
    if len(inferred) != 1:
        raise SchemaTranslationError(
            f"{path}: mixed-type enum {sorted(inferred)} has no single strict-dialect "
            "type; refusing to approximate")
    return inferred.pop()


def _require_disjoint(branches: list[Any], path: str) -> None:
    """oneOf -> anyOf is exact only when at most one branch can ever match.

    The graph-coloring generator discriminates branches by a `const` on a
    single property. Verify that rather than trusting it.
    """
    discriminators: list[set[tuple[str, Any]]] = []
    for i, branch in enumerate(branches):
        if not isinstance(branch, dict):
            raise SchemaTranslationError(f"{path}.oneOf[{i}]: non-object branch")
        consts = {
            (name, sub["const"])
            for name, sub in (branch.get("properties") or {}).items()
            if isinstance(sub, dict) and "const" in sub
        }
        if not consts:
            raise SchemaTranslationError(
                f"{path}.oneOf[{i}]: no const discriminator; oneOf->anyOf would "
                "not be exact"
            )
        discriminators.append(consts)
    for i in range(len(discriminators)):
        for j in range(i + 1, len(discriminators)):
            shared_keys = {k for k, _ in discriminators[i]} & {
                k for k, _ in discriminators[j]}
            if not shared_keys:
                raise SchemaTranslationError(
                    f"{path}.oneOf: branches {i},{j} share no discriminating property"
                )
            if any((k, v) in discriminators[j]
                   for k, v in discriminators[i] if k in shared_keys):
                raise SchemaTranslationError(
                    f"{path}.oneOf: branches {i},{j} are not disjoint"
                )


def validate_instance(instance: Any, schema: Any, *, _path: str = "$") -> None:
    """Validate against the ORIGINAL schema. Raises SchemaValidationError."""
    if isinstance(schema, bool):
        if not schema:
            raise SchemaValidationError(f"{_path}: schema forbids any value")
        return
    if not isinstance(schema, dict):
        raise SchemaValidationError(f"{_path}: malformed schema node")

    if "const" in schema and instance != schema["const"]:
        raise SchemaValidationError(
            f"{_path}: expected const {schema['const']!r}, got {instance!r}")
    if "enum" in schema and instance not in schema["enum"]:
        raise SchemaValidationError(
            f"{_path}: {instance!r} not in enum {schema['enum']!r}")

    for key in ("oneOf", "anyOf"):
        if key in schema:
            matches = 0
            for sub in schema[key]:
                try:
                    validate_instance(instance, sub, _path=_path)
                    matches += 1
                except SchemaValidationError:
                    pass
            if matches == 0:
                raise SchemaValidationError(f"{_path}: no {key} branch matched")
            if key == "oneOf" and matches > 1:
                raise SchemaValidationError(
                    f"{_path}: {matches} oneOf branches matched, expected exactly 1")

    expected = schema.get("type")
    if expected == "object":
        if not isinstance(instance, dict):
            raise SchemaValidationError(f"{_path}: expected object")
        props = schema.get("properties") or {}
        for name in schema.get("required") or []:
            if name not in instance:
                raise SchemaValidationError(f"{_path}: missing required {name!r}")
        if schema.get("additionalProperties") is False:
            extra = set(instance) - set(props)
            if extra:
                raise SchemaValidationError(
                    f"{_path}: additional properties {sorted(extra)}")
        for name, value in instance.items():
            if name in props:
                validate_instance(value, props[name], _path=f"{_path}.{name}")
    elif expected == "array":
        if not isinstance(instance, list):
            raise SchemaValidationError(f"{_path}: expected array")
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise SchemaValidationError(
                f"{_path}: {len(instance)} items < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise SchemaValidationError(
                f"{_path}: {len(instance)} items > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems") is True:
            seen: list[Any] = []
            for item in instance:
                if item in seen:
                    raise SchemaValidationError(f"{_path}: duplicate item {item!r}")
                seen.append(item)
        if "items" in schema:
            for i, item in enumerate(instance):
                validate_instance(item, schema["items"], _path=f"{_path}[{i}]")
    elif expected == "integer":
        if isinstance(instance, bool) or not isinstance(instance, int):
            raise SchemaValidationError(f"{_path}: expected integer")
        if "minimum" in schema and instance < schema["minimum"]:
            raise SchemaValidationError(f"{_path}: {instance} < minimum")
        if "maximum" in schema and instance > schema["maximum"]:
            raise SchemaValidationError(f"{_path}: {instance} > maximum")
    elif expected == "string":
        if not isinstance(instance, str):
            raise SchemaValidationError(f"{_path}: expected string")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise SchemaValidationError(f"{_path}: shorter than minLength")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise SchemaValidationError(f"{_path}: longer than maxLength")


def build_response_format(schema: Any, *, name: str = "worker_action") -> dict[str, Any]:
    """Wrap a canonical schema as an OpenRouter strict json_schema block."""
    strict, unenforced = translate_to_strict_schema(schema)
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": strict},
        # bookkeeping for the provider manifest; not sent on the wire
        "_unenforced_server_side": unenforced,
    }
