from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from evo_blackboard.agents.local_model import (
    APIClientError,
    OpenAICompatibleAPIClient,
)
from evo_blackboard.benchmarks.prompting import GRAPH_COLORING_TASK_PROMPT_VERSION
from evo_blackboard.experiments.graph_coloring_study import (
    DEFAULT_STUDY_CONFIG,
    build_study_plan,
    load_graph_coloring_study,
    run_graph_coloring_study,
)


def test_default_confirmatory_study_validates_without_provider_or_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "evo_blackboard.experiments.graph_coloring_study.run_evolution_smoke",
        lambda **_kwargs: pytest.fail("validation-only planning must not execute an experiment"),
    )
    bundle = load_graph_coloring_study(DEFAULT_STUDY_CONFIG)
    plan = build_study_plan(bundle)

    assert plan["design_tier"] == "confirmatory"
    assert plan["fixed_worker_count"] == 4
    assert plan["evolved_genomic_fields"] == ["visibility_graph.directed_edges"]
    assert plan["graph_task_prompt_version"] == GRAPH_COLORING_TASK_PROMPT_VERSION
    assert plan["graph_task_prompt_content_hash"].startswith("sha256:")
    assert plan["workload_upper_bound"] == {
        "evolution_problem_evaluations": 5760,
        "evolved_held_out_problem_evaluations": 300,
        "fixed_n_no_communication_problem_evaluations": 300,
        "solo_held_out_problem_evaluations": 300,
        "maximum_collective_worker_calls": 76320,
        "per_problem_token_ceiling": 8192,
        "maximum_total_tokens": 54558720,
        "note": "Token count is a conservative ceiling, not a cost forecast; verified runs stop early.",
    }
    assert len(plan["split_manifests"]) == 10
    assert not tmp_path.joinpath("provider-contact").exists()


def test_study_plan_has_globally_disjoint_seed_and_fingerprint_manifests() -> None:
    plan = build_study_plan(load_graph_coloring_study(DEFAULT_STUDY_CONFIG))
    seeds: list[int] = []
    fingerprints: list[str] = []
    for replicate in plan["split_manifests"]:
        for problem in replicate["evolution"] + replicate["held_out"]:
            seeds.append(problem["generator_seed"])
            fingerprints.append(problem["instance_fingerprint"])
            assert problem["token_budget"] == 8192
            assert 18 <= problem["node_count"] <= 28
    assert len(seeds) == len(set(seeds)) == 460
    assert len(fingerprints) == len(set(fingerprints)) == 460


def test_study_runner_requires_explicit_clean_output_and_passes_strict_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original = load_graph_coloring_study(DEFAULT_STUDY_CONFIG)
    pilot_study = original.study.model_copy(
        update={
            "design_tier": "pilot",
            "replicate_seeds": [41001],
            "output_dir": str(tmp_path / "study"),
        }
    )
    bundle = replace(
        original,
        study=pilot_study,
        fingerprint="sha256:" + "1" * 64,
    )
    calls: list[dict] = []

    def fake_run(**kwargs):
        calls.append(kwargs)
        return {
            "seed": kwargs["seed"],
            "summary_path": str(kwargs["summary_path"]),
            "champion_genome": {"genome_id": "champion"},
            "phase_metrics": {},
            "condition_comparison": {
                "replicate_id": f"graph_coloring_{kwargs['seed']}",
                "comparable": False,
                "comparability_reasons": [],
                "rows": [],
            },
        }

    monkeypatch.setattr(
        "evo_blackboard.experiments.graph_coloring_study.run_evolution_smoke",
        fake_run,
    )
    summary = run_graph_coloring_study(bundle, completion_mode="configured")

    assert summary["completion_status"] == "completed"
    assert len(calls) == 1
    assert calls[0]["completion_mode"] == "live_api"
    assert calls[0]["fail_on_worker_error"] is True
    assert calls[0]["require_provider_token_counts"] is True
    assert calls[0]["evaluate_no_communication_control"] is True
    assert calls[0]["ga_config"]["min_nodes"] == calls[0]["ga_config"]["max_nodes"] == 4
    replicate_summary = json.loads(
        (tmp_path / "study" / "replicate_001_seed_41001" / "summary.json").read_text()
    )
    assert replicate_summary["study_context"]["study_fingerprint"] == bundle.fingerprint

    with pytest.raises(FileExistsError, match="not empty"):
        run_graph_coloring_study(bundle, completion_mode="configured")


def test_study_resume_rejects_a_changed_fingerprint(tmp_path: Path) -> None:
    root = tmp_path / "existing"
    root.mkdir()
    (root / "study_manifest.json").write_text(
        json.dumps({"study_fingerprint": "sha256:" + "0" * 64}),
        encoding="utf-8",
    )
    original = load_graph_coloring_study(DEFAULT_STUDY_CONFIG)
    pilot = original.study.model_copy(
        update={"design_tier": "pilot", "replicate_seeds": [41001]}
    )
    bundle = replace(original, study=pilot, fingerprint="sha256:" + "2" * 64)

    with pytest.raises(ValueError, match="fingerprint"):
        run_graph_coloring_study(
            bundle,
            completion_mode="fake",
            resume=True,
            output_dir=root,
        )


def test_openrouter_preflight_checks_the_model_catalog_without_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_OPENROUTER_KEY", "secret-not-for-serialization")
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self) -> bytes:
            return json.dumps(
                {"data": [{"id": "google/gemma-3-4b-it"}]}
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleAPIClient(
        endpoint="https://openrouter.ai/api/v1/chat/completions",
        timeout=12,
        api_key_env="TEST_OPENROUTER_KEY",
    )
    client.assert_available("google/gemma-3-4b-it")
    assert requests[0][0].full_url == "https://openrouter.ai/api/v1/models"
    assert requests[0][0].method == "GET"
    assert "secret-not-for-serialization" not in json.dumps(client.config_snapshot())

    with pytest.raises(APIClientError, match="not present"):
        client.assert_available("missing/model")


def test_resume_quarantines_a_partial_replicate_before_locked_restart(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original = load_graph_coloring_study(DEFAULT_STUDY_CONFIG)
    study = original.study.model_copy(
        update={
            "design_tier": "pilot",
            "replicate_seeds": [41001],
            "output_dir": str(tmp_path / "resume-study"),
        }
    )
    bundle = replace(original, study=study, fingerprint="sha256:" + "3" * 64)

    def fail_after_artifact(**kwargs):
        Path(kwargs["output_dir"]).joinpath("partial.json").write_text("{}")
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(
        "evo_blackboard.experiments.graph_coloring_study.run_evolution_smoke",
        fail_after_artifact,
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_graph_coloring_study(bundle, completion_mode="fake")

    def successful_restart(**kwargs):
        return {
            "seed": kwargs["seed"],
            "summary_path": str(kwargs["summary_path"]),
            "champion_genome": {"genome_id": "restarted_champion"},
            "phase_metrics": {},
            "condition_comparison": {"comparable": False, "rows": []},
        }

    monkeypatch.setattr(
        "evo_blackboard.experiments.graph_coloring_study.run_evolution_smoke",
        successful_restart,
    )
    summary = run_graph_coloring_study(
        bundle,
        completion_mode="fake",
        resume=True,
    )
    assert summary["completion_status"] == "completed"
    quarantine = (
        tmp_path
        / "resume-study"
        / "failed_attempts"
        / "replicate_001_seed_41001_attempt_001"
    )
    assert quarantine.joinpath("partial.json").is_file()
    assert quarantine.joinpath("restart_record.json").is_file()


def test_replicate_failure_records_actionable_sanitized_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = load_graph_coloring_study(DEFAULT_STUDY_CONFIG)
    study = original.study.model_copy(
        update={
            "design_tier": "pilot",
            "replicate_seeds": [41001],
            "output_dir": str(tmp_path / "failed-study"),
        }
    )
    bundle = replace(original, study=study, fingerprint="sha256:" + "4" * 64)
    secret = "test-secret-value-that-must-not-be-logged"
    monkeypatch.setenv("TEST_FAILURE_API_KEY", secret)

    def fail_with_diagnostic_context(**_kwargs):
        raise RuntimeError(
            "worker request timed out on gpu=4; "
            f"Authorization: Bearer {secret}; "
            f"endpoint=https://user:{secret}@example.invalid/generate?token={secret}"
        )

    monkeypatch.setattr(
        "evo_blackboard.experiments.graph_coloring_study.run_evolution_smoke",
        fail_with_diagnostic_context,
    )

    with pytest.raises(RuntimeError, match="worker request timed out"):
        run_graph_coloring_study(bundle, completion_mode="fake")

    failure_path = (
        tmp_path / "failed-study" / "failure_replicate_001.json"
    )
    failure_text = failure_path.read_text(encoding="utf-8")
    failure = json.loads(failure_text)
    stderr = capsys.readouterr().err

    assert failure["failure_schema_version"] == "replicate_failure_v2"
    assert failure["error_type"] == "RuntimeError"
    assert "worker request timed out on gpu=4" in failure["message"]
    assert "fail_with_diagnostic_context" in failure["traceback"]
    assert "RuntimeError: worker request timed out on gpu=4" in failure["traceback"]
    assert failure["message_truncated"] is False
    assert failure["traceback_truncated"] is False
    assert failure["diagnostic_redaction"]["capture_locals"] is False
    assert failure["diagnostic_redaction"]["redaction_count"] > 0
    assert "EVO_REPLICATE_FAILURE" in stderr
    assert str(failure_path) in stderr
    assert secret not in failure_text
    assert secret not in stderr
