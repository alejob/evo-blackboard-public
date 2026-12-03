from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from evo_blackboard.benchmarks.gpqa import (
    deterministic_split,
    extract_gpqa_answer,
    load_smoke_gpqa,
    parse_gpqa_response,
    render_gpqa_prompt,
)
from evo_blackboard.benchmarks.graph_coloring import (
    _planted_three_color_witness,
    generate_graph_coloring_split,
    parse_color_assignment,
    render_graph_coloring_prompt,
    validate_color_assignment,
    verify_color_assignment,
)
from evo_blackboard.benchmarks.open_ended import (
    TYPE2_PROMPT_VERSION,
    deterministic_type2_split,
    format_type2_visible_record,
    parse_type2_completion,
    render_type2_prompt,
)
from evo_blackboard.genomes.contracts import (
    BlackboardRecord,
    EvidenceStatus,
    ExperimentConfig,
    ExternalAdjudicationRecord,
    RunTrace,
    Type2AdjudicationOutcome,
    Type2AdjudicationType,
    Type2Problem,
    Type2ResolutionPackage,
    Type2ResolutionStatus,
    Type2SourceReference,
    WorkerBackendConfig,
    WorkerManifest,
)
from evo_blackboard.genomes.topology import static_topology
from evo_blackboard.experiments.smoke import _prepare_client
from evo_blackboard.orchestration.adjudication import (
    append_external_adjudication_to_trace,
    apply_external_adjudication,
)


def _type2_payload(**updates):
    payload = {
        "claim": "Use deterministic fixtures before external review.",
        "answer_type": "hypothesis",
        "supporting_arguments": ["The fixtures are auditable."],
        "assumptions": ["No verifier is attached."],
        "counterarguments": ["Fixtures may be too small."],
        "uncertainties": ["External validity remains unknown."],
        "suggested_checks": ["Request later human review."],
        "source_ids": ["src_allowed"],
        "confidence": 0.7,
    }
    payload.update(updates)
    return payload


def _experiment_payload() -> dict:
    return {
        "experiment_type": "gpqa_evolution",
        "seed": 7,
        "output_dir": "runs/test",
        "benchmark": {
            "family": "gpqa",
            "split_seed": 7,
            "evolution_count": 1,
            "held_out_count": 1,
        },
        "worker": {
            "backend": "ollama",
            "model_tag": "gemma3:4b",
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 7,
        },
        "ga": {"seed": 7},
        "execution": {"max_tokens": 512, "seed": 7},
        "baseline": {"token_budget": 512, "seed": 7},
    }


def test_generated_graphs_have_private_deterministic_three_color_witnesses() -> None:
    first = generate_graph_coloring_split(seed=41, evolution_count=4, held_out_count=3)
    second = generate_graph_coloring_split(seed=41, evolution_count=4, held_out_count=3)
    assert first == second
    evolution, held_out = first
    assert len(evolution) == 4
    assert len(held_out) == 3
    assert {problem.generator_seed for problem in evolution}.isdisjoint(
        problem.generator_seed for problem in held_out
    )
    assert {
        node_id
        for problem in evolution
        for node_id in problem.nodes
    }.isdisjoint(
        node_id
        for problem in held_out
        for node_id in problem.nodes
    )

    for problem in [*evolution, *held_out]:
        witness = _planted_three_color_witness(problem.nodes, seed=problem.generator_seed)
        assert set(witness.values()) <= {0, 1, 2}
        assert verify_color_assignment(problem, witness).is_semantically_correct
        prompt = render_graph_coloring_prompt(problem)
        assert "planted" not in prompt.lower()
        assert "Visible labeled blackboard records" in prompt


@pytest.mark.parametrize(
    ("kwargs", "error_type"),
    [
        ({"seed": True, "evolution_count": 1, "held_out_count": 1}, TypeError),
        ({"seed": 1, "evolution_count": 0, "held_out_count": 1}, ValueError),
        ({"seed": 1, "evolution_count": 1, "held_out_count": -1}, ValueError),
    ],
)
def test_graph_split_rejects_invalid_counts_and_seeds(kwargs, error_type) -> None:
    with pytest.raises(error_type):
        generate_graph_coloring_split(**kwargs)


def test_graph_colors_are_strict_integers_and_verifier_rechecks_contract() -> None:
    problem = generate_graph_coloring_split(seed=9, evolution_count=1, held_out_count=1)[0][0]
    witness = _planted_three_color_witness(problem.nodes, seed=problem.generator_seed)
    bool_payload = {**witness, problem.nodes[0]: True}
    assert parse_color_assignment(json.dumps({"colors": bool_payload})) is None
    assert not validate_color_assignment(problem, bool_payload).is_syntactically_valid

    incomplete = dict(witness)
    incomplete.pop(problem.nodes[-1])
    assert not verify_color_assignment(problem, incomplete).is_semantically_correct
    out_of_range = {**witness, problem.nodes[0]: problem.color_count}
    assert not verify_color_assignment(problem, out_of_range).is_semantically_correct


def test_gpqa_parser_accepts_only_explicit_formats_and_never_raises() -> None:
    assert extract_gpqa_answer("A") == "A"
    assert extract_gpqa_answer("(c)") == "C"
    assert extract_gpqa_answer("The answer is D.") == "D"
    assert extract_gpqa_answer("Answer: B") == "B"
    assert extract_gpqa_answer("I think option A is plausible") is None
    assert extract_gpqa_answer("Reasoning mentions A") is None

    assert parse_gpqa_response('{"answer":"A","confidence":0.5}') == {
        "answer": "A",
        "confidence": 0.5,
    }
    malformed_but_valid_json = (
        "[]",
        "null",
        '"A"',
        '{"answer":true}',
        '{"answer":"A","confidence":true}',
        '{"answer":"A","confidence":"high"}',
        '{"answer":"A","confidence":NaN}',
        '{"answer":"A","unexpected":1}',
    )
    assert all(parse_gpqa_response(value) is None for value in malformed_but_valid_json)
    huge_integer = '{"answer":"A","confidence":' + ("9" * 5000) + "}"
    assert parse_gpqa_response(huge_integer) is None
    assert "Visible labeled blackboard records" in render_gpqa_prompt(load_smoke_gpqa()[0])


def test_gpqa_split_validates_seed_fraction_and_problem_ids() -> None:
    questions = load_smoke_gpqa()
    with pytest.raises(TypeError):
        deterministic_split(questions, seed=True)
    with pytest.raises(ValueError):
        deterministic_split(questions, seed=1, held_out_fraction=1.0)
    with pytest.raises(ValueError):
        deterministic_split([questions[0]], seed=1)
    with pytest.raises(ValueError):
        deterministic_split([questions[0], questions[0]], seed=1)


def test_type2_source_registry_and_certification_checks_are_strict() -> None:
    problem = Type2Problem(
        problem_id="type2_registry_test",
        statement="Develop a provisional claim.",
        source_documents=[Type2SourceReference(source_id="src_allowed", title="Allowed")],
    )
    valid = parse_type2_completion(json.dumps(_type2_payload()), problem=problem)
    assert valid.validation_report.is_syntactically_valid

    invented = parse_type2_completion(
        json.dumps(_type2_payload(source_ids=["invented_source_999"])),
        problem=problem,
    )
    assert not invented.validation_report.is_syntactically_valid
    assert any("unknown source_id" in error for error in invented.validation_report.errors)

    future_check_only = parse_type2_completion(
        json.dumps(
            _type2_payload(
                claim="This result is proved and certified.",
                source_ids=[],
                suggested_checks=["Try to prove it later."],
            )
        ),
        problem=problem,
    )
    assert not future_check_only.validation_report.is_syntactically_valid
    assert any("future suggested_checks" in error for error in future_check_only.validation_report.errors)

    explicitly_unverified = parse_type2_completion(
        json.dumps(
            _type2_payload(
                claim="This proposal is not verified and requires future review.",
                source_ids=[],
            )
        ),
        problem=problem,
    )
    assert explicitly_unverified.validation_report.is_syntactically_valid


@pytest.mark.parametrize(
    ("kwargs", "error_type"),
    [
        ({"seed": True, "evolution_count": 1, "held_out_count": 1}, TypeError),
        ({"seed": 1, "evolution_count": 0, "held_out_count": 1}, ValueError),
        ({"seed": 1, "evolution_count": 1, "held_out_count": -1}, ValueError),
    ],
)
def test_type2_split_rejects_invalid_counts_and_seeds(kwargs, error_type) -> None:
    with pytest.raises(error_type):
        deterministic_type2_split(**kwargs)


def test_type2_v3_prompt_treats_future_checks_as_future_work() -> None:
    problem = Type2Problem(problem_id="prompt_policy", statement="Draft a claim.")
    prompt = render_type2_prompt(
        problem,
        node_id="worker_001",
        phase="independent_generation",
        step=0,
    )
    assert TYPE2_PROMPT_VERSION == "type2_worker_prompt_v3.0.0"
    assert "Suggested checks describe future work" in prompt
    assert "never supporting evidence" in prompt


def test_type2_visible_record_preserves_full_content_with_system_labels() -> None:
    content = _type2_payload()
    record = BlackboardRecord(
        record_id="r1",
        creator_node_id="worker_001",
        artifact_type="type2_provisional_answer",
        content=content,
        evidence_status=EvidenceStatus.VALIDATED,
        confidence=0.7,
        timestamp=1.0,
    )
    visible = format_type2_visible_record(record)
    for field in ("supporting_arguments", "assumptions", "suggested_checks"):
        assert visible[field] == content[field]
    assert visible["label"] == "PROVISIONAL_CLAIM_NOT_GROUND_TRUTH"
    assert visible["record_id"] == "r1"


def test_adjudication_requires_compatible_evidenced_upgrades() -> None:
    common = {
        "adjudication_id": "adj",
        "target_resolution_id": "resolution",
        "adjudication_source": "reviewer",
        "timestamp": 1.0,
    }
    with pytest.raises(ValidationError):
        ExternalAdjudicationRecord(
            **common,
            adjudication_type=Type2AdjudicationType.HUMAN_REVIEW,
            outcome=Type2AdjudicationOutcome.EXTERNALLY_VERIFIED,
            evidence_pointer="review://1",
        )
    with pytest.raises(ValidationError):
        ExternalAdjudicationRecord(
            **common,
            adjudication_type=Type2AdjudicationType.EXTERNAL_VERIFIER,
            outcome=Type2AdjudicationOutcome.EXTERNALLY_VERIFIED,
        )
    with pytest.raises(ValidationError):
        ExternalAdjudicationRecord(
            **common,
            adjudication_type=Type2AdjudicationType.OTHER,
            outcome=Type2AdjudicationOutcome.EXTERNALLY_VERIFIED,
            evidence_pointer="other://1",
        )

    adjudication = ExternalAdjudicationRecord(
        **common,
        adjudication_type=Type2AdjudicationType.EXTERNAL_VERIFIER,
        outcome=Type2AdjudicationOutcome.EXTERNALLY_VERIFIED,
        evidence_pointer="verifier://result/1",
    )
    package = Type2ResolutionPackage(resolution_id="resolution", problem_id="p")
    updated, _event = apply_external_adjudication(package, adjudication)
    assert package.status == Type2ResolutionStatus.PROVISIONAL
    assert updated.status == Type2ResolutionStatus.EXTERNALLY_VERIFIED


def test_adjudication_is_appended_to_trace_without_certified_candidate() -> None:
    problem = Type2Problem(problem_id="p", statement="Provisional question")
    record = BlackboardRecord(
        record_id="provisional",
        creator_node_id="worker_001",
        artifact_type="type2_provisional_answer",
        content=_type2_payload(source_ids=[]),
        evidence_status=EvidenceStatus.VALIDATED,
        confidence=0.7,
        timestamp=0.0,
    )
    trace = RunTrace(
        run_id="run",
        seed=1,
        genome=static_topology("fully_connected", node_count=1, seed=1),
        problem=problem.to_problem_specification(),
        records=[record],
        type2_resolution=Type2ResolutionPackage(
            resolution_id="resolution",
            problem_id="p",
            provenance_records=["provisional"],
        ),
    )
    adjudication = ExternalAdjudicationRecord(
        adjudication_id="adj_1",
        target_resolution_id="resolution",
        adjudication_source="human_1",
        adjudication_type=Type2AdjudicationType.HUMAN_REVIEW,
        outcome=Type2AdjudicationOutcome.HUMAN_ADJUDICATED,
        evidence_pointer="review://adj_1",
        timestamp=2.0,
    )
    updated = append_external_adjudication_to_trace(trace, adjudication)
    assert trace.type2_resolution is not None
    assert trace.type2_resolution.status == Type2ResolutionStatus.PROVISIONAL
    assert trace.adjudication_records == []
    assert updated.type2_resolution is not None
    assert updated.type2_resolution.status == Type2ResolutionStatus.HUMAN_ADJUDICATED
    assert updated.adjudication_records == [adjudication]
    assert updated.records == trace.records
    assert updated.final_candidate is None
    assert all(record.evidence_status != EvidenceStatus.VERIFIED_CERTIFIED for record in updated.records)
    assert updated.events[-1].event_type == "type2_external_adjudication"
    with pytest.raises(ValueError):
        append_external_adjudication_to_trace(updated, adjudication)


def test_scientific_configs_forbid_extras_seed_drift_and_non_openrouter_epochs() -> None:
    with pytest.raises(ValidationError):
        WorkerBackendConfig(
            model_tag="gemma3:4b",
            seed=1,
            unexpected_field=True,
        )

    seed_drift = _experiment_payload()
    seed_drift["worker"] = {**seed_drift["worker"], "seed": 8}
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(seed_drift)

    direct_openai = _experiment_payload()
    direct_openai["worker"] = {
        **direct_openai["worker"],
        "backend": "api",
        "endpoint": "https://api.openai.com/v1/chat/completions",
        "api_key_env": "OPENAI_API_KEY",
    }
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(direct_openai)

    openrouter = _experiment_payload()
    openrouter["worker"] = {
        **openrouter["worker"],
        "backend": "api",
        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
        "api_key_env": "OPENROUTER_API_KEY",
    }
    assert ExperimentConfig.model_validate(openrouter).worker.backend == "api"


def test_worker_manifest_prompt_hash_is_optional_and_validated() -> None:
    payload = {
        "model_tag": "gemma3:4b",
        "prompt_version": "worker_prompt_v2",
        "parser_version": "parser_v1",
        "verifier_version": "verifier_v1",
        "seed": 1,
    }
    assert WorkerManifest.model_validate(payload).prompt_content_hash is None
    valid_hash = "sha256:" + ("a" * 64)
    assert WorkerManifest.model_validate(
        {**payload, "prompt_content_hash": valid_hash}
    ).prompt_content_hash == valid_hash
    with pytest.raises(ValidationError):
        WorkerManifest.model_validate({**payload, "prompt_content_hash": "sha256:not-a-hash"})


@pytest.mark.parametrize(
    ("endpoint", "api_key_env", "message"),
    [
        (
            "https://api.openai.com/v1/chat/completions",
            "OPENROUTER_API_KEY",
            "OpenRouter endpoint",
        ),
        (
            "http://openrouter.ai/api/v1/chat/completions",
            "OPENROUTER_API_KEY",
            "HTTPS OpenRouter endpoint",
        ),
        (
            "https://openrouter.ai/api/v1/chat/completions",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
        ),
    ],
)
def test_direct_live_api_runner_cannot_bypass_openrouter_policy(
    endpoint: str,
    api_key_env: str,
    message: str,
) -> None:
    manifest = WorkerManifest(
        backend="api",
        model_tag="provider/model",
        prompt_version="worker_prompt_v2",
        parser_version="parser_v1",
        verifier_version="verifier_v1",
        seed=1,
        endpoint=endpoint,
        api_key_env=api_key_env,
    )
    with pytest.raises(ValueError, match=message):
        _prepare_client("live_api", manifest, client=None, completion_fn=None)


def test_injected_live_api_client_cannot_bypass_openrouter_policy() -> None:
    class DirectClient:
        endpoint = "https://api.openai.com/v1/chat/completions"
        timeout = 30

        def assert_available(self, _model_tag: str) -> None:
            raise AssertionError("policy must reject this client before availability checking")

    manifest = WorkerManifest(
        backend="api",
        model_tag="provider/model",
        prompt_version="worker_prompt_v2",
        parser_version="parser_v1",
        verifier_version="verifier_v1",
        seed=1,
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        api_key_env="OPENROUTER_API_KEY",
    )
    with pytest.raises(ValueError, match="client must connect through"):
        _prepare_client(
            "live_api",
            manifest,
            client=DirectClient(),  # type: ignore[arg-type]
            completion_fn=None,
        )
