from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.analysis.progress import format_progress, read_latest_progress
from evo_blackboard.analysis.report import write_html_report_from_run_dir
from evo_blackboard.experiments.smoke import run_configured_smoke, run_evolution_smoke
from evo_blackboard.metrics.tracing import read_trace


class FakeProviderClient:
    def __init__(self, *, endpoint: str, backend: str) -> None:
        self.endpoint = endpoint
        self.backend = backend
        self.timeout = 7
        self.asserted_models: list[str] = []
        self.prompts: list[str] = []

    def assert_available(self, model_tag: str) -> None:
        self.asserted_models.append(model_tag)

    def config_snapshot(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "provider": "fake_provider",
            "endpoint": self.endpoint,
            "timeout": self.timeout,
            "api_key_env": "TEST_API_KEY" if self.backend == "api" else None,
            "api_key_value": "raw-secret-value",
        }

    def complete_response(self, prompt: str, **_: Any) -> CompletionResponse:
        self.prompts.append(prompt)
        return CompletionResponse(
            text="A",
            prompt_tokens=3,
            completion_tokens=1,
            token_count_source="provider",
            provider_token_usage={"prompt_tokens": 3, "completion_tokens": 1},
        )


def _write_config(tmp_path: Path, *, backend: str, endpoint: str, family: str = "gpqa") -> Path:
    config_path = tmp_path / f"{backend}_{family}.toml"
    experiment_type = "graph_coloring_evolution" if family == "graph_coloring" else "gpqa_evolution"
    run_dir = tmp_path / "run"
    config_path.write_text(
        f"""experiment_type = "{experiment_type}"
seed = 20260624
output_dir = "{run_dir}"

[benchmark]
family = "{family}"
split_seed = 20260624
evolution_count = 1
held_out_count = 1

[worker]
backend = "{backend}"
model_tag = "test-{backend}-model"
temperature = 0.0
top_p = 1.0
concurrency_limit = 1
endpoint = "{endpoint}"
timeout = 7
api_key_env = "OPENROUTER_API_KEY"
seed = 20260624

[ga]
population_size = 1
generations = 0
max_generations = 0
early_stopping_enabled = false
convergence_patience_generations = 1
min_relative_fitness_improvement = 0.0
min_genomic_diversity = 0.0
selection_mode = "scalar"
min_nodes = 1
max_nodes = 1
fixed_node_count = true
edge_probability = 0.0
seed = 20260624

[execution]
protocol = "synchronous_rounds"
max_rounds = 1
max_tokens = 128
transitive_visibility = false
seed = 20260624

[baseline]
baseline_type = "solo_token_matched"
token_budget = 128
comparable = true
seed = 20260624
""",
        encoding="utf-8",
    )
    return config_path


def test_configured_api_provider_records_redacted_metadata(tmp_path: Path) -> None:
    endpoint = "https://user:password@openrouter.ai/api/v1/chat/completions?api_key=raw-secret&safe=1"
    config_path = _write_config(tmp_path, backend="api", endpoint=endpoint)
    client = FakeProviderClient(endpoint=endpoint, backend="api")

    summary = run_configured_smoke(config_path, completion_mode="configured", client=client)  # type: ignore[arg-type]

    payload = json.dumps(summary, sort_keys=True)
    assert summary["completion_mode"] == "live_api"
    assert summary["provider_metadata"]["provider_mode"] == "live_api"
    assert summary["provider_metadata"]["backend"] == "api"
    assert summary["provider_metadata"]["credential_source"] == "env:OPENROUTER_API_KEY"
    assert "raw-secret" not in payload
    assert "password" not in payload
    assert "raw-secret-value" not in payload
    assert "api_key=REDACTED" in payload
    assert client.asserted_models == ["test-api-model"]

    trace = read_trace(summary["trace_paths"][0])
    assert trace.completion_mode == "live_api"
    assert trace.provider_metadata is not None
    assert trace.provider_metadata.provider_mode == "live_api"
    assert trace.worker_manifest is not None
    assert "raw-secret" not in json.dumps(trace.worker_manifest.model_dump(mode="json"))


def test_configured_ollama_status_output_and_dashboard(tmp_path: Path, capsys) -> None:
    endpoint = "http://localhost:11434/api/generate"
    config_path = _write_config(tmp_path, backend="ollama", endpoint=endpoint, family="graph_coloring")
    client = FakeProviderClient(endpoint=endpoint, backend="ollama")

    summary = run_configured_smoke(config_path, completion_mode="configured", client=client)  # type: ignore[arg-type]
    stderr_lines = capsys.readouterr().err.splitlines()
    status_events = [json.loads(line.removeprefix("EVO_STATUS ")) for line in stderr_lines if line.startswith("EVO_STATUS ")]

    assert summary["completion_mode"] == "live_ollama"
    assert summary["provider_metadata"]["provider_name"] == "ollama"
    assert summary["run_status"]["completion_status"] == "completed"
    assert (
        summary["run_status"]["completed_problem_count"]
        == summary["run_status"]["total_problem_count"]
        == 2
    )
    assert {event["event_type"] for event in status_events}.issuperset(
        {
            "run_started",
            "problem_completed",
            "baseline_started",
            "baseline_problem_completed",
            "baseline_completed",
            "run_finished",
        }
    )
    assert status_events[-1]["provider_mode"] == "live_ollama"
    assert status_events[-1]["completed_problem_count"] == 2

    progress_log = Path(summary["run_info"]["progress_log_path"])
    progress_snapshot = Path(summary["run_info"]["progress_snapshot_path"])
    progress_viewer = Path(summary["run_info"]["progress_viewer_path"])
    assert progress_log.is_file()
    assert progress_snapshot.is_file()
    assert progress_viewer.is_file()
    persisted_events = [
        json.loads(line)
        for line in progress_log.read_text(encoding="utf-8").splitlines()
    ]
    assert persisted_events[-1]["event_type"] == "run_finished"
    assert persisted_events[-1]["completion_status"] == "completed"
    assert json.loads(progress_snapshot.read_text(encoding="utf-8")) == persisted_events[-1]
    assert read_latest_progress(tmp_path / "run") == persisted_events[-1]
    assert "problems=2/2" in format_progress(persisted_events[-1])
    viewer_html = progress_viewer.read_text(encoding="utf-8")
    assert "Auto-refreshes every two seconds" in viewer_html
    assert "100.00%" in viewer_html

    dashboard = write_html_report_from_run_dir(tmp_path / "run", tmp_path / "run" / "dashboard.html")
    html = dashboard.read_text(encoding="utf-8")
    assert "Provider metadata" in html
    assert "Run status" in html
    assert "live_ollama" in html


def test_fake_completion_smoke_path_preserved_with_provider_metadata(tmp_path: Path) -> None:
    summary = run_evolution_smoke(
        family="gpqa",
        output_dir=str(tmp_path),
        ga_config={"population_size": 1, "generations": 0, "min_nodes": 1, "max_nodes": 1},
        benchmark_config={"evolution_count": 1, "held_out_count": 1},
        execution_config={"max_rounds": 1},
    )

    assert summary["completion_mode"] == "fake"
    assert summary["provider_metadata"]["provider_name"] == "fake_completion"
    assert summary["run_status"]["completion_status"] == "completed"
    trace = read_trace(summary["trace_paths"][0])
    assert trace.completion_mode == "fake"
    assert trace.provider_metadata is not None
    assert trace.provider_metadata.provider_name == "fake_completion"
