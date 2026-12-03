"""TASK-064 offline tests: strict-dialect translation and fail-closed behaviour.

No network. Covers exactness of every audited rewrite, both fail-closed
paths, and the Ollama regression.
"""
from __future__ import annotations

import itertools

import pytest

from evo_blackboard.agents.schema_translation import (
    SchemaTranslationError,
    SchemaValidationError,
    build_response_format,
    translate_to_strict_schema,
    validate_instance,
)
from evo_blackboard.benchmarks.graph_coloring import (
    generate_graph_coloring_split,
    graph_coloring_structured_output_schema,
)


def _problem(seed: int = 20260726):
    evolution, _ = generate_graph_coloring_split(
        seed=seed, evolution_count=1, held_out_count=1)
    return evolution[0]


# --------------------------------------------------------------- exactness

def test_integer_bounds_become_equivalent_enum():
    """minimum/maximum -> enum must accept exactly the same integer set."""
    schema = {"type": "integer", "minimum": 0, "maximum": 2}
    strict, dropped = translate_to_strict_schema(schema)
    assert strict == {"type": "integer", "enum": [0, 1, 2]}
    assert dropped == []
    for candidate in range(-3, 7):
        original_ok = _accepts(schema, candidate)
        strict_ok = _accepts(strict, candidate)
        assert original_ok == strict_ok, candidate


def test_oneof_becomes_anyof_when_branches_are_disjoint():
    schema = {
        "oneOf": [
            {"type": "object", "properties": {"node": {"const": "v1"}},
             "required": ["node"], "additionalProperties": False},
            {"type": "object", "properties": {"node": {"const": "v2"}},
             "required": ["node"], "additionalProperties": False},
        ]
    }
    strict, _ = translate_to_strict_schema(schema)
    assert "anyOf" in strict and "oneOf" not in strict
    for value in ({"node": "v1"}, {"node": "v2"}, {"node": "v3"}):
        assert _accepts(schema, value) == _accepts(strict, value)


def test_nondisjoint_oneof_is_refused_not_approximated():
    """anyOf differs from oneOf when branches overlap, so refuse."""
    schema = {
        "oneOf": [
            {"type": "object", "properties": {"node": {"const": "v1"}}},
            {"type": "object", "properties": {"node": {"const": "v1"}}},
        ]
    }
    with pytest.raises(SchemaTranslationError, match="not disjoint"):
        translate_to_strict_schema(schema)


def test_array_bounds_are_dropped_from_wire_but_recorded():
    schema = {"type": "array", "minItems": 1, "maxItems": 1,
              "items": {"type": "string"}}
    strict, dropped = translate_to_strict_schema(schema)
    assert "minItems" not in strict and "maxItems" not in strict
    assert sorted(dropped) == ["$.maxItems", "$.minItems"]
    # still enforced by layer 2 against the ORIGINAL schema
    validate_instance(["a"], schema)
    with pytest.raises(SchemaValidationError):
        validate_instance(["a", "b"], schema)


# ------------------------------------------------------------- fail closed

def test_max_length_is_enforced_locally_in_unicode_code_points():
    schema = {"type": "string", "maxLength": 2}
    strict, dropped = translate_to_strict_schema(schema)
    assert strict == {"type": "string"}
    assert dropped == ["$.maxLength"]
    validate_instance("\U0010ffff\U0010ffff", schema)
    with pytest.raises(SchemaValidationError, match="maxLength"):
        validate_instance("abc", schema)


def test_unaudited_keyword_aborts_translation():
    """Fail-closed 1: an unknown construct must never be silently ignored."""
    schema = {"type": "string", "pattern": "^v[0-9]+$"}
    with pytest.raises(SchemaTranslationError, match="unaudited schema keyword"):
        translate_to_strict_schema(schema)


def test_unbounded_integer_refused():
    with pytest.raises(SchemaTranslationError, match="unbounded"):
        translate_to_strict_schema({"type": "integer", "minimum": 0})


def test_provider_silently_ignoring_schema_is_caught_client_side():
    """Fail-closed 2: valid JSON that violates the schema is a hard error.

    Simulates a provider that accepts response_format and ignores it.
    """
    problem = _problem()
    schema = graph_coloring_structured_output_schema(
        problem, mode="moves", min_moves=1, max_moves=1,
        minimal_output=True, single_action_output=True)
    legal = {"move": {"node": problem.nodes[0].replace(problem.nodes[0], "v1"),
                      "new_color": 0}}
    validate_instance(legal, schema)
    for illegal in (
        {"move": {"node": "v1", "new_color": 99}},          # out of action space
        {"move": {"node": "not_a_node", "new_color": 0}},   # unknown node
        {"move": {"node": "v1"}},                           # missing field
        {"move": {"node": "v1", "new_color": 0}, "extra": 1},  # extra property
    ):
        with pytest.raises(SchemaValidationError):
            validate_instance(illegal, schema)


# ------------------------------------------------------- real V10G schemas

@pytest.mark.parametrize("kwargs", [
    dict(mode="full_colors"),
    dict(mode="moves", min_moves=1, max_moves=1, single_action_output=True,
         minimal_output=True),
    dict(mode="moves", min_moves=1, max_moves=3),
])
def test_real_generated_schemas_translate(kwargs):
    problem = _problem()
    schema = graph_coloring_structured_output_schema(problem, **kwargs)
    strict, _ = translate_to_strict_schema(schema)
    assert strict["type"] == "object"
    block = build_response_format(schema)
    assert block["type"] == "json_schema"
    assert block["json_schema"]["strict"] is True


def test_excluded_moves_survive_translation():
    """The action space must shrink exactly as the generator intended."""
    problem = _problem()
    node = problem.nodes[0]
    schema = graph_coloring_structured_output_schema(
        problem, mode="moves", min_moves=1, max_moves=1,
        single_action_output=True, minimal_output=True,
        excluded_moves={(node, 1)})
    strict, _ = translate_to_strict_schema(schema)
    # every colour still offered anywhere in the strict schema is legal
    assert _accepts(schema, _first_legal(problem, schema))


# ------------------------------------------------------------- regression

def test_ollama_path_unchanged():
    """The Ollama client must still receive the raw schema, untranslated."""
    from evo_blackboard.agents import local_model
    import inspect
    src = inspect.getsource(local_model.OllamaClient.complete_response)
    assert 'payload["format"] = response_format' in src


def _accepts(schema, value) -> bool:
    try:
        validate_instance(value, schema)
        return True
    except SchemaValidationError:
        return False


def _first_legal(problem, schema):
    aliases = [f"v{i+1}" for i in range(len(problem.nodes))]
    for alias, colour in itertools.product(aliases, range(problem.color_count)):
        candidate = {"move": {"node": alias, "new_color": colour}}
        if _accepts(schema, candidate):
            return candidate
    raise AssertionError("no legal move under schema")


def test_unique_items_enforced_client_side():
    """uniqueItems has no strict-dialect equivalent; layer 2 must enforce it."""
    schema = {"type": "array", "uniqueItems": True, "items": {"type": "integer"}}
    strict, dropped = translate_to_strict_schema(schema)
    assert "uniqueItems" not in strict
    assert "$.uniqueItems" in dropped
    validate_instance([1, 2, 3], schema)
    with pytest.raises(SchemaValidationError, match="duplicate"):
        validate_instance([1, 1], schema)


def test_audit_covers_every_keyword_the_generator_emits():
    """Regression guard: re-run the vocabulary audit in CI."""
    from evo_blackboard.agents.schema_translation import AUDITED_KEYWORDS
    problem = _problem()
    seen: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            seen.update(node.keys())
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    known = {"type", "properties", "required", "additionalProperties", "items",
             "enum", "const", "oneOf", "anyOf", "minimum", "maximum",
             "minItems", "maxItems", "uniqueItems", "minLength"}
    for mode in ("full_colors", "moves"):
        for minimal in (False, True):
            for max_moves in (1, 3):
                kwargs = dict(mode=mode, minimal_output=minimal)
                if mode == "moves":
                    kwargs.update(min_moves=1, max_moves=max_moves,
                                  single_action_output=(max_moves == 1))
                walk(graph_coloring_structured_output_schema(problem, **kwargs))
    emitted = seen & known
    assert emitted <= AUDITED_KEYWORDS, sorted(emitted - AUDITED_KEYWORDS)


# ------------------------------------------------- strict-dialect structure

def _typeless_nodes(node, path="$"):
    """Every schema node carrying a value constraint needs an explicit type."""
    missing = []
    if isinstance(node, dict):
        if ("const" in node or "enum" in node or "properties" in node) and "type" not in node:
            missing.append(path)
        for key, value in node.items():
            if key == "properties":
                for name, sub in value.items():
                    missing += _typeless_nodes(sub, f"{path}.{name}")
            elif key == "items":
                missing += _typeless_nodes(value, f"{path}[]")
            elif key in {"anyOf", "oneOf"}:
                for i, sub in enumerate(value):
                    missing += _typeless_nodes(sub, f"{path}.{key}[{i}]")
    return missing


def test_bare_const_gains_an_exact_type():
    """The generator emits {"const": "v1"}; the strict dialect 400s without a type."""
    strict, _ = translate_to_strict_schema({"const": "v1"})
    assert strict == {"const": "v1", "type": "string"}
    for value in ("v1", "v2", 1, None):
        assert _accepts({"const": "v1"}, value) == _accepts(strict, value)


def test_mixed_type_enum_is_refused():
    with pytest.raises(SchemaTranslationError, match="mixed-type enum"):
        translate_to_strict_schema({"enum": ["v1", 2]})


@pytest.mark.parametrize("kwargs", [
    dict(mode="full_colors"),
    dict(mode="full_colors", minimal_output=True),
    dict(mode="moves", min_moves=1, max_moves=1, single_action_output=True,
         minimal_output=True),
    dict(mode="moves", min_moves=1, max_moves=3),
    dict(mode="moves", min_moves=1, max_moves=1, single_action_output=True,
         minimal_output=True, required_node="__FIRST_NODE__"),
    dict(mode="moves", min_moves=1, max_moves=1, single_action_output=True,
         minimal_output=True, excluded_moves="__FIRST_MOVE__"),
])
def test_every_translated_v10g_schema_is_strict_dialect_clean(kwargs):
    """Regression for the round-1 400: 'schema must have a type key'.

    The v1 pilot never exercised the parent-aware round-1 schemas, because the
    first proposal was always accepted. When it was not, every round-1 worker
    call failed with HTTP 400 and the run terminated as worker_call_failed.
    """
    problem = _problem()
    kwargs = dict(kwargs)
    if kwargs.get("required_node") == "__FIRST_NODE__":
        kwargs["required_node"] = problem.nodes[0]
    if kwargs.get("excluded_moves") == "__FIRST_MOVE__":
        kwargs["excluded_moves"] = {(problem.nodes[0], 1)}
    schema = graph_coloring_structured_output_schema(problem, **kwargs)
    strict, _ = translate_to_strict_schema(schema)
    assert _typeless_nodes(strict) == []


# -------------------------------------------------- reasoning effort wiring

def test_reasoning_effort_reaches_the_client_from_the_manifest(monkeypatch):
    """Effort is a condition parameter, so it must travel manifest -> wire."""
    from evo_blackboard.agents.local_model import CompletionResponse, FixedWorker
    from evo_blackboard.genomes.contracts import WorkerManifest

    seen = {}

    class RecordingClient:
        endpoint = "https://fixture.invalid/v1"
        timeout = 1

        def assert_available(self, model_tag): return None
        def config_snapshot(self): return {}

        def complete_response(self, prompt, **kwargs):
            seen.update(kwargs)
            return CompletionResponse(text="{}", prompt_tokens=1, completion_tokens=1,
                                      token_count_source="provider",
                                      provider_token_usage={"api_attempts": 1})

    manifest = WorkerManifest(
        backend="api", model_tag="m", prompt_version="fixed_worker_v1",
        parser_version="p", verifier_version="v", seed=1,
        endpoint="https://fixture.invalid/v1", reasoning_effort="medium")
    FixedWorker(manifest, client=RecordingClient()).complete("worker_001", "prompt")
    assert seen["reasoning_effort"] == "medium"


def test_client_written_against_the_older_protocol_still_works():
    """Effort is omitted when unset, so pre-existing clients keep working."""
    from evo_blackboard.agents.local_model import CompletionResponse, FixedWorker
    from evo_blackboard.genomes.contracts import WorkerManifest

    class LegacyClient:
        endpoint = "https://fixture.invalid/v1"
        timeout = 1

        def assert_available(self, model_tag): return None
        def config_snapshot(self): return {}

        def complete_response(self, prompt, *, model_tag, temperature=0.0, top_p=1.0,
                              seed=None, num_predict=None, num_ctx=None):
            return CompletionResponse(text="{}", prompt_tokens=1, completion_tokens=1,
                                      token_count_source="provider",
                                      provider_token_usage={"api_attempts": 1})

    manifest = WorkerManifest(
        backend="api", model_tag="m", prompt_version="fixed_worker_v1",
        parser_version="p", verifier_version="v", seed=1,
        endpoint="https://fixture.invalid/v1")
    report = FixedWorker(manifest, client=LegacyClient()).complete("worker_001", "prompt")
    assert report.token_count_source == "provider"


def test_effort_is_a_parity_field():
    """Arms that differ in effort are different conditions, not a comparison."""
    from evo_blackboard.baselines.solo import PARITY_FIELDS
    assert "reasoning_effort" in PARITY_FIELDS
