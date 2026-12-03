from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evo_blackboard.agents.local_model import APIClientError, OllamaClient, OllamaClientError, OllamaCompletion, OpenAICompatibleAPIClient
from evo_blackboard.analysis.report import write_html_report, write_html_report_from_run_dir
from evo_blackboard.experiments.smoke import _default_completion, run_evolution_smoke, run_type2_smoke
from evo_blackboard.metrics.tracing import read_trace, write_trace


class FakeLiveClient:
    def __init__(self) -> None:
        self.asserted_models: list[str] = []
        self.prompts: list[str] = []
        self.endpoint = "http://fake.local/api/generate"
        self.timeout = 9

    def assert_available(self, model_tag: str) -> None:
        self.asserted_models.append(model_tag)

    def config_snapshot(self) -> dict[str, Any]:
        return {"endpoint": self.endpoint, "tags_endpoint": "http://fake.local/api/tags", "timeout": self.timeout}

    def complete_response(self, prompt: str, **_: Any) -> OllamaCompletion:
        self.prompts.append(prompt)
        return OllamaCompletion(
            text=_default_completion(prompt),
            prompt_tokens=11,
            completion_tokens=3,
            token_count_source="provider",
            provider_token_usage={"prompt_eval_count": 11, "eval_count": 3},
        )


def test_ollama_client_payload_and_provider_token_counts(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"response": "A", "prompt_eval_count": 7, "eval_count": 2}).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OllamaClient(endpoint="http://localhost:11434/api/generate", timeout=42)
    result = client.complete_response(
        "prompt text",
        model_tag="test-model",
        temperature=0.25,
        top_p=0.75,
        seed=123,
        num_predict=64,
        num_ctx=16384,
    )

    assert captured["url"] == "http://localhost:11434/api/generate"
    assert captured["timeout"] == 42
    assert captured["payload"] == {
        "model": "test-model",
        "prompt": "prompt text",
        "stream": False,
        "options": {
            "temperature": 0.25,
            "top_p": 0.75,
            "seed": 123,
            "num_predict": 64,
            "num_ctx": 16384,
        },
    }
    assert result.text == "A"
    assert result.prompt_tokens == 7
    assert result.completion_tokens == 2
    assert result.token_count_source == "provider"


def test_ollama_client_sends_exact_structured_output_schema(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    schema = {
        "type": "object",
        "properties": {"colors": {"type": "object"}},
        "required": ["colors"],
        "additionalProperties": False,
    }

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "response": '{"colors":{}}',
                    "prompt_eval_count": 7,
                    "eval_count": 4,
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OllamaClient(
        endpoint="http://localhost:11434/api/generate",
        timeout=42,
    )
    client.complete_response(
        "prompt text",
        model_tag="test-model",
        response_format=schema,
    )

    assert captured["timeout"] == 42
    assert captured["payload"]["format"] == schema


def test_ollama_client_preserves_empty_response_for_deterministic_parser_rejection(monkeypatch) -> None:
    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"response": "", "prompt_eval_count": 5, "eval_count": 0}).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: Response())
    client = OllamaClient(endpoint="http://localhost:11434/api/generate", timeout=42)

    result = client.complete_response("prompt text", model_tag="test-model")

    assert result.text == ""
    assert result.prompt_tokens == 5
    assert result.completion_tokens == 0
    assert result.token_count_source == "provider"


def test_openai_compatible_api_client_payload_and_provider_token_counts(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setenv("TEST_API_KEY", "secret-token")

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [{"message": {"content": "A"}}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18},
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["authorization"] = request.get_header("Authorization")
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleAPIClient(
        endpoint="https://api.example.test/v1/chat/completions",
        timeout=42,
        api_key_env="TEST_API_KEY",
    )

    result = client.complete_response(
        "prompt text",
        model_tag="gemma3:4b",
        temperature=0.25,
        top_p=0.75,
        seed=123,
        num_predict=64,
    )

    assert captured["url"] == "https://api.example.test/v1/chat/completions"
    assert captured["timeout"] == 42
    assert captured["authorization"] == "Bearer secret-token"
    assert captured["payload"] == {
        "model": "gemma3:4b",
        "messages": [{"role": "user", "content": "prompt text"}],
        "temperature": 0.25,
        "top_p": 0.75,
        "seed": 123,
        "max_tokens": 64,
    }
    assert result.text == "A"
    assert result.prompt_tokens == 13
    assert result.completion_tokens == 5
    assert result.token_count_source == "provider"
    assert result.provider_token_usage == {"prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18, "api_attempts": 1}


def test_openai_compatible_api_client_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_API_KEY", raising=False)
    client = OpenAICompatibleAPIClient(api_key_env="MISSING_API_KEY")

    try:
        client.assert_available("gemma3:4b")
    except APIClientError as exc:
        assert "MISSING_API_KEY" in str(exc)
    else:  # pragma: no cover - defensive assertion branch
        raise AssertionError("expected missing API key to fail fast")


def test_live_mode_uses_client_without_fake_completion_and_writes_summary(tmp_path: Path) -> None:
    client = FakeLiveClient()
    summary = run_evolution_smoke(
        family="graph_coloring",
        completion_mode="live_ollama",
        client=client,  # type: ignore[arg-type]
        output_dir=str(tmp_path),
        model_tag="test-model",
        ga_config={"population_size": 1, "generations": 0, "min_nodes": 1, "max_nodes": 2},
        benchmark_config={"evolution_count": 1, "held_out_count": 1},
        execution_config={"max_rounds": 1},
    )

    summary_path = tmp_path / "summary.json"
    assert summary_path.exists()
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["completion_mode"] == "live_ollama"
    assert saved["summary_path"] == str(summary_path)
    assert saved["worker_manifest"]["model_tag"] == "test-model"
    assert saved["worker_client_config"]["endpoint"] == "http://fake.local/api/generate"
    assert saved["token_count_source"] == "provider"
    assert client.asserted_models == ["test-model"]
    assert client.prompts
    trace = read_trace(summary["trace_paths"][0])
    assert trace.completion_mode == "live_ollama"
    assert trace.token_count_source == "provider"
    assert trace.worker_client_config["endpoint"] == "http://fake.local/api/generate"


def test_live_api_mode_uses_api_backend_and_records_non_secret_config(tmp_path: Path) -> None:
    client = FakeLiveClient()
    client.endpoint = "https://openrouter.ai/api/v1/chat/completions"
    summary = run_evolution_smoke(
        family="gpqa",
        completion_mode="live_api",
        client=client,  # type: ignore[arg-type]
        output_dir=str(tmp_path),
        model_tag="google/gemma-3-4b-it",
        ga_config={"population_size": 1, "generations": 0, "min_nodes": 1, "max_nodes": 1},
        benchmark_config={"evolution_count": 1, "held_out_count": 1},
        execution_config={"max_rounds": 1},
    )

    assert summary["completion_mode"] == "live_api"
    assert summary["worker_manifest"]["backend"] == "api"
    assert summary["worker_manifest"]["model_tag"] == "google/gemma-3-4b-it"
    assert summary["worker_manifest"]["api_key_env"] == "OPENROUTER_API_KEY"
    assert "secret" not in json.dumps(summary).lower()
    assert client.asserted_models == ["google/gemma-3-4b-it"]
    trace = read_trace(summary["trace_paths"][0])
    assert summary["token_usage"]["api_attempts"] == 1
    assert trace.completion_mode == "live_api"
    assert trace.worker_manifest is not None
    assert trace.worker_manifest.backend == "api"
    assert trace.token_usage["api_attempts"] == 1


def test_html_report_escapes_trace_content_and_preserves_sources(tmp_path: Path) -> None:
    summary = run_evolution_smoke(
        family="gpqa",
        completion_fn=lambda _prompt: "<script>alert(1)</script>",
        output_dir=str(tmp_path),
        ga_config={"population_size": 1, "generations": 0, "min_nodes": 1, "max_nodes": 1},
        benchmark_config={"evolution_count": 1, "held_out_count": 1},
        execution_config={"max_rounds": 1},
    )
    summary_path = Path(summary["summary_path"])
    trace_path = Path(summary["trace_paths"][0])
    before = {summary_path: summary_path.read_bytes(), trace_path: trace_path.read_bytes()}

    output = write_html_report(summary_path, tmp_path / "report.html", trace_dir=tmp_path)
    html = output.read_text(encoding="utf-8")

    assert "gpqa_evolution" in html
    assert "live_ollama" not in html or "completion_mode" in html
    assert "<script>alert(1)</script>" not in html
    assert "\u003cscript" in html
    assert "src=\"http" not in html and "href=\"http" not in html and "@import" not in html
    assert summary_path.read_bytes() == before[summary_path]
    assert trace_path.read_bytes() == before[trace_path]



def test_explanatory_dashboard_run_dir_mode_preserves_sources(tmp_path: Path) -> None:
    summary = run_evolution_smoke(
        family="graph_coloring",
        output_dir=str(tmp_path),
        ga_config={"population_size": 1, "generations": 0, "min_nodes": 1, "max_nodes": 2},
        benchmark_config={"evolution_count": 1, "held_out_count": 1},
        execution_config={"max_rounds": 1},
    )
    summary_path = Path(summary["summary_path"])
    trace_path = Path(summary["trace_paths"][0])
    before = {summary_path: summary_path.read_bytes(), trace_path: trace_path.read_bytes()}

    output = write_html_report_from_run_dir(tmp_path, tmp_path / "dashboard.html")
    html = output.read_text(encoding="utf-8")

    assert "Plain-Language Result" in html
    assert "Champion Communication Topology" in html
    assert "Champion Visibility Graph" in html
    assert "Source worker" in html
    assert "Experiment Flow" in html
    assert "Trust And Evidence States" in html
    assert "VERIFIED_CERTIFIED" in html
    assert "graph_coloring_evolution" in html
    assert "held-out" in html
    assert "src=\"http" not in html and "href=\"http" not in html and "@import" not in html
    assert summary_path.read_bytes() == before[summary_path]
    assert trace_path.read_bytes() == before[trace_path]


def test_explanatory_dashboard_handles_legacy_and_trace_only_artifacts(tmp_path: Path) -> None:
    legacy_summary = tmp_path / "legacy_summary.json"
    legacy_summary.write_text(
        json.dumps(
            {
                "experiment_type": "legacy_smoke",
                "champion_genome": {
                    "genome_id": "legacy_g",
                    "node_ids": ["worker_001"],
                    "visibility_graph": {"adjacency": {"worker_001": {}}},
                },
            }
        ),
        encoding="utf-8",
    )
    legacy_html = write_html_report(legacy_summary, tmp_path / "legacy.html").read_text(encoding="utf-8")
    assert "legacy_smoke" in legacy_html
    assert "unavailable" in legacy_html
    assert "No trace paths were available" in legacy_html

    source_summary = run_evolution_smoke(
        family="gpqa",
        output_dir=str(tmp_path / "source"),
        ga_config={"population_size": 1, "generations": 0, "min_nodes": 1, "max_nodes": 1},
        benchmark_config={"evolution_count": 1, "held_out_count": 1},
        execution_config={"max_rounds": 1},
    )
    trace_only = tmp_path / "trace_only"
    trace_only.mkdir()
    trace_path = Path(source_summary["trace_paths"][0])
    (trace_only / trace_path.name).write_bytes(trace_path.read_bytes())

    trace_only_html = write_html_report_from_run_dir(trace_only, trace_only / "dashboard.html").read_text(encoding="utf-8")
    assert "trace_directory" in trace_only_html
    assert "gpqa" in trace_only_html
    assert "Trace Drill-Down" in trace_only_html


def test_explanatory_dashboard_marks_type2_as_provisional(tmp_path: Path) -> None:
    run_dir = tmp_path / "type2"
    run_type2_smoke(output_dir=str(run_dir), seed=17, execution_config={"max_rounds": 1})

    html = write_html_report_from_run_dir(run_dir, run_dir / "dashboard.html").read_text(encoding="utf-8")

    assert "Provisional Type 2 output" in html
    assert "must not be read as verified benchmark correctness" in html
    assert "Type 2 External Adjudication States" in html
    assert "provisional, not VERIFIED_CERTIFIED" in html
    assert "Held-out accuracy" in html
    assert "unavailable" in html


def _api_client_returning(monkeypatch, message: dict[str, Any]) -> OpenAICompatibleAPIClient:
    monkeypatch.setenv("TEST_API_KEY", "secret-token")

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [{"finish_reason": "stop", **message}],
                    "usage": {"prompt_tokens": 13, "completion_tokens": 900},
                }
            ).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: Response())
    return OpenAICompatibleAPIClient(
        endpoint="https://api.example.test/v1/chat/completions",
        timeout=42,
        api_key_env="TEST_API_KEY",
    )


def test_api_client_rejects_null_message_content(monkeypatch) -> None:
    """A provider may bill tokens and still return content: null.

    str(None) would enter the record as the literal answer "None" and be
    scored as a wrong answer instead of a failed call, so this must raise.
    """
    client = _api_client_returning(monkeypatch, {"message": {"content": None}})
    with pytest.raises(APIClientError, match="empty message content"):
        client.complete_response("prompt", model_tag="m", num_predict=64)


def test_api_client_rejects_whitespace_only_completion(monkeypatch) -> None:
    client = _api_client_returning(monkeypatch, {"message": {"content": "   \n"}})
    with pytest.raises(APIClientError, match="empty message content"):
        client.complete_response("prompt", model_tag="m", num_predict=64)


def _captured_api_call(monkeypatch, **kwargs) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    monkeypatch.setenv("TEST_API_KEY", "secret-token")

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({
                "choices": [{"message": {"content": "A"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            }).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleAPIClient(
        endpoint="https://api.example.test/v1/chat/completions",
        timeout=42,
        api_key_env="TEST_API_KEY",
    )
    client.complete_response("prompt", model_tag="m", **kwargs)
    return captured["payload"]


def test_reasoning_effort_is_sent_as_openrouter_unified_parameter(monkeypatch) -> None:
    payload = _captured_api_call(monkeypatch, reasoning_effort="medium")
    assert payload["reasoning"] == {"effort": "medium"}


def test_reasoning_effort_is_absent_when_unset(monkeypatch) -> None:
    """An unset effort must not appear on the wire at all.

    Sending a default would silently redefine every existing condition.
    """
    payload = _captured_api_call(monkeypatch)
    assert "reasoning" not in payload


def test_ollama_backend_refuses_reasoning_effort(monkeypatch) -> None:
    client = OllamaClient(endpoint="http://fixture.invalid/api/generate", timeout=1)
    with pytest.raises(OllamaClientError, match="only by the API backend"):
        client.complete_response("prompt", model_tag="gemma3:4b", reasoning_effort="high")


def test_dropped_connection_is_retried_then_reported(monkeypatch) -> None:
    """RemoteDisconnected is neither URLError nor HTTPError.

    Before this was handled it escaped the retry loop and killed long runs.
    """
    import http.client

    monkeypatch.setenv("TEST_API_KEY", "secret-token")
    attempts = {"n": 0}

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({
                "choices": [{"message": {"content": "A"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }).encode("utf-8")

    def flaky_urlopen(request, timeout):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise http.client.RemoteDisconnected("closed without response")
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", flaky_urlopen)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    client = OpenAICompatibleAPIClient(
        endpoint="https://api.example.test/v1/chat/completions",
        timeout=42, api_key_env="TEST_API_KEY")
    result = client.complete_response("prompt", model_tag="m", num_predict=8)
    assert result.text == "A"
    assert attempts["n"] == 3

    attempts["n"] = 0
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout: (_ for _ in ()).throw(
            http.client.RemoteDisconnected("always down")))
    with pytest.raises(APIClientError, match="connection failed"):
        client.complete_response("prompt", model_tag="m", num_predict=8)


def test_require_parameters_pins_provider_routing(monkeypatch) -> None:
    payload = _captured_api_call(monkeypatch, require_parameters=True)
    assert payload["provider"] == {"require_parameters": True}
    payload = _captured_api_call(monkeypatch)
    assert "provider" not in payload


def test_provider_routing_is_absent_by_default_and_merges_when_given(monkeypatch) -> None:
    payload = _captured_api_call(monkeypatch)
    assert "provider" not in payload
    payload = _captured_api_call(monkeypatch, provider_routing={"order": ["deepinfra"], "allow_fallbacks": False})
    assert payload["provider"] == {"order": ["deepinfra"], "allow_fallbacks": False}
    payload = _captured_api_call(monkeypatch, require_parameters=True, provider_routing={"order": ["deepinfra"]})
    assert payload["provider"] == {"require_parameters": True, "order": ["deepinfra"]}


def test_extra_body_is_absent_by_default_merges_when_given_and_none_removes(monkeypatch) -> None:
    """A16: extra request fields for local servers; defaults leave the request unchanged."""
    base = _captured_api_call(monkeypatch)
    payload = _captured_api_call(monkeypatch, extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}
    assert {k: v for k, v in payload.items() if k != "chat_template_kwargs"} == base
    payload = _captured_api_call(monkeypatch, reasoning_effort="medium", extra_body={"reasoning": None})
    assert "reasoning" not in payload
