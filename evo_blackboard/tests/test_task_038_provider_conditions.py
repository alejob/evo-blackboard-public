from __future__ import annotations

import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from evo_blackboard.experiments.graph_coloring_study import (
    DEFAULT_OLLAMA_STUDY_CONFIG,
    DEFAULT_STUDY_CONFIG,
    _study_summary,
    build_study_plan,
    load_graph_coloring_study,
    run_graph_coloring_study,
)
from evo_blackboard.experiments.smoke import _prepare_client
from evo_blackboard.genomes.contracts import ExperimentConfig, WorkerManifest


ZOPI_CTX16K_STUDY_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "studies"
    / "graph_coloring_topology_study_ollama_zopi_8gpu_8parallel_ctx16k_2replicas_parallel_30perreplica_retry3_g50_quality_then_efficiency_v1.toml"
)


def test_openrouter_and_ollama_confirmatory_conditions_are_distinct_and_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_args, **_kwargs: pytest.fail(
            "provider-free study planning must not contact a provider"
        ),
    )
    openrouter = load_graph_coloring_study(DEFAULT_STUDY_CONFIG)
    ollama = load_graph_coloring_study(DEFAULT_OLLAMA_STUDY_CONFIG)
    openrouter_plan = build_study_plan(openrouter)
    ollama_plan = build_study_plan(ollama)

    assert openrouter.study.design_tier == ollama.study.design_tier == "confirmatory"
    assert openrouter.experiment.worker.backend == "api"
    assert ollama.experiment.worker.backend == "ollama"
    assert openrouter.study.provider_condition_id.startswith("openrouter.")
    assert ollama.study.provider_condition_id.startswith("ollama.")
    assert openrouter.study.provider_condition_id != ollama.study.provider_condition_id
    assert openrouter.study.study_id != ollama.study.study_id
    assert openrouter.study.output_dir != ollama.study.output_dir
    assert openrouter.fingerprint != ollama.fingerprint
    assert set(openrouter.study.replicate_seeds).isdisjoint(
        ollama.study.replicate_seeds
    )
    assert openrouter_plan["provider_condition"]["provider_name"] == "openrouter"
    assert ollama_plan["provider_condition"] == {
        "condition_id": "ollama.gemma3-4b.cluster-local.v1",
        "backend": "ollama",
        "provider_name": "ollama",
        "model_tag": "gemma3:4b",
        "endpoint": "http://localhost:11434/api/generate",
        "timeout": 180,
        "num_predict": 512,
        "num_ctx": None,
        "retry_policy_version": "bounded_worker_call_retry_v1",
        "max_call_attempts": 1,
        "retry_backoff_seconds": 1.0,
        "global_request_concurrency_limit": 4,
        "pooling_policy": "never_pool_across_provider_condition_id",
    }
    assert (
        openrouter_plan["workload_upper_bound"]
        == ollama_plan["workload_upper_bound"]
    )


def test_next_zopi_condition_freezes_16k_parallel_replicate_pool_identity() -> None:
    bundle = load_graph_coloring_study(ZOPI_CTX16K_STUDY_CONFIG)
    plan = build_study_plan(bundle)

    assert bundle.experiment.worker.backend == "ollama"
    assert bundle.experiment.worker.num_ctx == 16384
    assert bundle.experiment.worker.num_predict == 512
    assert bundle.experiment.worker.concurrency_limit == 30
    assert bundle.experiment.ga.generations == 50
    assert bundle.experiment.ga.max_generations == 50
    assert bundle.experiment.execution.genome_concurrency_limit == 6
    assert bundle.experiment.execution.worker_concurrency_limit == 10
    assert bundle.study.replicate_seeds == [510001, 520001]
    assert bundle.study.replicate_concurrency_limit == 2
    assert ".2replicas-parallel.30per-replica.60study-cap.ctx16384." in (
        bundle.study.provider_condition_id
    )
    assert plan["provider_condition"]["num_ctx"] == 16384
    assert plan["concurrency_policy"]["study_request_concurrency_upper_bound"] == 60
    assert {"context_window", "serving_parallelism"} <= set(plan["frozen_fields"])


def test_api_worker_rejects_ollama_specific_context_option() -> None:
    payload = load_graph_coloring_study(
        DEFAULT_OLLAMA_STUDY_CONFIG
    ).experiment.model_dump(mode="json")
    payload["worker"].update(
        {
            "backend": "api",
            "endpoint": "https://openrouter.ai/api/v1/chat/completions",
            "api_key_env": "OPENROUTER_API_KEY",
            "num_ctx": 16384,
        }
    )
    with pytest.raises(ValidationError, match="num_ctx"):
        ExperimentConfig.model_validate(payload)


def test_full_ollama_study_dispatches_configured_live_ollama_without_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original = load_graph_coloring_study(DEFAULT_OLLAMA_STUDY_CONFIG)
    pilot = original.study.model_copy(
        update={
            "design_tier": "pilot",
            "replicate_seeds": [61001],
            "output_dir": str(tmp_path / "ollama-study"),
        }
    )
    bundle = replace(
        original,
        study=pilot,
        fingerprint="sha256:" + ("8" * 64),
    )
    calls: list[dict] = []

    def fake_run(**kwargs):
        calls.append(kwargs)
        return {
            "seed": kwargs["seed"],
            "summary_path": str(kwargs["summary_path"]),
            "champion_genome": {"genome_id": "ollama-champion"},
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
    assert summary["provider_condition_id"] == pilot.provider_condition_id
    assert len(calls) == 1
    assert calls[0]["completion_mode"] == "live_ollama"
    assert calls[0]["worker_config"].backend == "ollama"
    assert calls[0]["worker_config"].api_key_env is None
    assert calls[0]["require_provider_token_counts"] is True
    replicate_summary = json.loads(
        (
            tmp_path
            / "ollama-study"
            / "replicate_001_seed_61001"
            / "summary.json"
        ).read_text(encoding="utf-8")
    )
    assert (
        replicate_summary["study_context"]["provider_condition_id"]
        == pilot.provider_condition_id
    )


def test_study_runs_two_replicates_concurrently_and_preserves_index_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original = load_graph_coloring_study(DEFAULT_OLLAMA_STUDY_CONFIG)
    pilot = original.study.model_copy(
        update={
            "design_tier": "pilot",
            "replicate_seeds": [61001, 62001],
            "replicate_concurrency_limit": 2,
            "output_dir": str(tmp_path / "parallel-study"),
        }
    )
    bundle = replace(
        original,
        study=pilot,
        fingerprint="sha256:" + ("7" * 64),
    )
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_run(**kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=5.0)
        finally:
            with lock:
                active -= 1
        return {
            "seed": kwargs["seed"],
            "summary_path": str(kwargs["summary_path"]),
            "champion_genome": {"genome_id": f"champion-{kwargs['seed']}"},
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

    assert peak == 2
    assert summary["completion_status"] == "completed"
    assert summary["completed_replicates"] == 2
    assert [item["replicate_index"] for item in summary["replicates"]] == [0, 1]
    assert [item["seed"] for item in summary["replicates"]] == [61001, 62001]


def test_provider_condition_label_must_match_backend() -> None:
    ollama = load_graph_coloring_study(DEFAULT_OLLAMA_STUDY_CONFIG)
    mislabeled = replace(
        ollama,
        study=ollama.study.model_copy(
            update={"provider_condition_id": "openrouter.mislabeled.v1"}
        ),
    )
    with pytest.raises(ValueError, match="provider_condition_id"):
        build_study_plan(mislabeled)


def test_study_summary_refuses_to_pool_another_provider_condition(
    tmp_path: Path,
) -> None:
    bundle = load_graph_coloring_study(DEFAULT_OLLAMA_STUDY_CONFIG)
    replicate = {
        "study_context": {
            "provider_condition_id": "openrouter.google-gemma-3-4b-it.v1"
        }
    }

    with pytest.raises(ValueError, match="cannot be pooled"):
        _study_summary(bundle, tmp_path / "study_manifest.json", [replicate])


@pytest.mark.parametrize(
    "worker_update",
    [
        {
            "backend": "api",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "api_key_env": "OPENROUTER_API_KEY",
        },
        {
            "backend": "api",
            "endpoint": "https://openrouter.ai/api/v1/chat/completions",
            "api_key_env": "OPENAI_API_KEY",
        },
        {
            "backend": "ollama",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "api_key_env": None,
        },
        {
            "backend": "ollama",
            "endpoint": "http://localhost:11434/api/generate",
            "api_key_env": "OPENAI_API_KEY",
        },
    ],
)
def test_experiment_contract_prohibits_openai_endpoint_and_key(
    worker_update: dict[str, object],
) -> None:
    payload = load_graph_coloring_study(
        DEFAULT_OLLAMA_STUDY_CONFIG
    ).experiment.model_dump(mode="json")
    payload["worker"].update(worker_update)
    with pytest.raises(ValidationError, match="OpenAI|OPENAI_API_KEY"):
        ExperimentConfig.model_validate(payload)


def test_direct_ollama_runner_cannot_disguise_openai_as_local_backend() -> None:
    manifest = WorkerManifest(
        backend="ollama",
        model_tag="not-an-ollama-model",
        prompt_version="worker_prompt_v2",
        parser_version="parser_v2",
        verifier_version="verifier_v2",
        seed=1,
        endpoint="https://api.openai.com/v1/chat/completions",
    )
    with pytest.raises(ValueError, match="OpenAI API"):
        _prepare_client(
            "live_ollama",
            manifest,
            client=None,
            completion_fn=None,
        )
