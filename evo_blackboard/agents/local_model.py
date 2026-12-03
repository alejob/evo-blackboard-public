from __future__ import annotations

import hashlib
import json
import os
import time
import http.client
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from evo_blackboard.benchmarks.prompting import TYPE2_TASK_PROMPT_VERSION
from evo_blackboard.genomes.contracts import CompletionMode, ProviderRuntimeMetadata, SolverReport, WorkerManifest

DEFAULT_WORKER_MODEL = "gemma3:4b"
DEFAULT_GPQA_WORKER_MODEL = DEFAULT_WORKER_MODEL
DEFAULT_GRAPH_COLORING_WORKER_MODEL = DEFAULT_WORKER_MODEL
DEFAULT_API_WORKER_MODEL = "google/gemma-3-4b-it"
DEFAULT_OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"
DEFAULT_API_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_API_KEY_ENV = "OPENROUTER_API_KEY"
DEFAULT_OLLAMA_TIMEOUT = 30
DEFAULT_PROMPT_VERSION = "worker_prompt_v2"
DEFAULT_PARSER_VERSION = "parser_v2"
DEFAULT_VERIFIER_VERSION = "verifier_v2"


@dataclass(frozen=True)
class CompletionResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    token_count_source: Literal["provider", "estimated"]
    provider_token_usage: dict[str, int]


OllamaCompletion = CompletionResponse


class CompletionClient(Protocol):
    endpoint: str
    timeout: int

    def assert_available(self, model_tag: str) -> None:
        ...

    def complete_response(
        self,
        prompt: str,
        *,
        model_tag: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        response_format: str | dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResponse:
        ...

    def config_snapshot(self) -> dict[str, Any]:
        ...


class OllamaClientError(RuntimeError):
    pass


class APIClientError(RuntimeError):
    pass


_PROMPT_FILES = {
    "worker_prompt_v1": "worker_v1.txt",
    DEFAULT_PROMPT_VERSION: "worker_v2.txt",
    "type2_worker_prompt_v1": "type2_worker_v1.txt",
    "type2_worker_prompt_v2": "type2_worker_v2.txt",
    TYPE2_TASK_PROMPT_VERSION: "type2_worker_v3.txt",
}


def load_prompt_template(prompt_version: str = DEFAULT_PROMPT_VERSION) -> str:
    try:
        filename = _PROMPT_FILES[prompt_version]
    except KeyError as exc:
        raise ValueError(f"unknown prompt version: {prompt_version}") from exc
    return (Path(__file__).parent / "prompts" / filename).read_text(encoding="utf-8")


def prompt_content_hash(prompt_version: str = DEFAULT_PROMPT_VERSION) -> str:
    """Return the stable content identity recorded for a frozen prompt template."""

    template = load_prompt_template(prompt_version)
    return "sha256:" + hashlib.sha256(template.encode("utf-8")).hexdigest()


def render_fixed_worker_prompt(
    task_prompt: str,
    *,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    node_id: str,
    step: int,
) -> str:
    """Compose the externalized frozen worker prompt with audited call metadata."""

    template = load_prompt_template(prompt_version).rstrip()
    return f"{template}\n\nNode ID: {node_id}\nStep: {step}\n{task_prompt}"


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split())) if text else 0


def estimate_prompt_tokens_for_budget(text: str) -> int:
    """Return a conservative provider-agnostic prompt estimate for budget gating.

    Whitespace counts severely undercount compact JSON and graph edge lists. A
    UTF-8 byte heuristic with a fixed reserve avoids starting calls that are
    likely to overrun the remaining provider-reported budget.
    """

    if not text:
        return 0
    byte_estimate = (len(text.encode("utf-8")) + 1) // 2
    return max(estimate_tokens(text), byte_estimate + 64)


def _url_error_reason(exc: urllib.error.URLError) -> str:
    return str(getattr(exc, "reason", exc))


_SENSITIVE_URL_KEYS = {"api_key", "apikey", "key", "token", "access_token", "auth", "authorization", "password", "secret"}
_SENSITIVE_CONFIG_KEYS = {"authorization", "api_key", "api_key_value", "token", "password", "secret", "credential", "credentials"}


def redact_url(url: str | None) -> str | None:
    if not url:
        return url
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return "<redacted-url>"
    if not parsed.scheme or not parsed.netloc:
        return url
    host = parsed.hostname or ""
    try:
        parsed_port = parsed.port
    except ValueError:
        return "<redacted-url>"
    port = f":{parsed_port}" if parsed_port is not None else ""
    netloc = f"{host}{port}"
    if parsed.username or parsed.password:
        netloc = f"redacted@{netloc}"
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    redacted_query = urllib.parse.urlencode(
        [
            (key, "REDACTED" if key.lower() in _SENSITIVE_URL_KEYS else value)
            for key, value in query_pairs
        ]
    )
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, redacted_query, parsed.fragment))


def redact_client_config(config: dict[str, Any]) -> dict[str, Any]:
    redacted: dict[str, Any] = {}
    for key, value in config.items():
        lowered = key.lower()
        if lowered in {"endpoint", "tags_endpoint", "base_url", "url"} and isinstance(value, str):
            redacted[key] = redact_url(value)
        elif lowered in _SENSITIVE_CONFIG_KEYS or ("secret" in lowered or "password" in lowered or lowered.endswith("token")):
            redacted[key] = "REDACTED"
        elif isinstance(value, dict):
            redacted[key] = redact_client_config(value)
        else:
            redacted[key] = value
    return redacted


def manifest_for_recording(manifest: WorkerManifest) -> WorkerManifest:
    return manifest.model_copy(
        update={
            "endpoint": redact_url(manifest.endpoint),
            "prompt_content_hash": manifest.prompt_content_hash
            or prompt_content_hash(manifest.prompt_version),
        }
    )


def runtime_provider_metadata(
    manifest: WorkerManifest,
    completion_mode: CompletionMode,
    *,
    token_budget: int | None = None,
    availability_checked: bool = False,
) -> ProviderRuntimeMetadata:
    provider_name = "fake_completion"
    backend: str = "fake"
    endpoint = None
    timeout = None
    api_key_env = None
    credential_source = None
    if completion_mode != "fake":
        backend = manifest.backend
        endpoint = redact_url(manifest.endpoint)
        timeout = manifest.timeout
        if manifest.backend == "api":
            provider_name = "openrouter"
            api_key_env = manifest.api_key_env
            credential_source = f"env:{manifest.api_key_env}" if manifest.api_key_env else None
        else:
            provider_name = "ollama"
    return ProviderRuntimeMetadata(
        provider_mode=completion_mode,
        backend=backend,
        provider_name=provider_name,
        model_tag=manifest.model_tag,
        endpoint=endpoint,
        timeout=timeout,
        api_key_env=api_key_env,
        credential_source=credential_source,
        temperature=manifest.temperature,
        top_p=manifest.top_p,
        seed=manifest.seed,
        num_predict=manifest.num_predict,
        num_ctx=manifest.num_ctx,
        reasoning_effort=manifest.reasoning_effort,
        max_call_attempts=manifest.max_call_attempts,
        retry_backoff_seconds=manifest.retry_backoff_seconds,
        structured_output_policy=manifest.structured_output_policy,
        prompt_version=manifest.prompt_version,
        prompt_content_hash=manifest.prompt_content_hash
        or prompt_content_hash(manifest.prompt_version),
        parser_version=manifest.parser_version,
        verifier_version=manifest.verifier_version,
        token_budget=token_budget,
        availability_checked=availability_checked,
        availability_status="available" if availability_checked else "not_checked",
    )


class OllamaClient:
    def __init__(self, endpoint: str = DEFAULT_OLLAMA_ENDPOINT, timeout: int = DEFAULT_OLLAMA_TIMEOUT):
        self.endpoint = endpoint
        self.timeout = timeout

    @property
    def tags_endpoint(self) -> str:
        parsed = urllib.parse.urlparse(self.endpoint)
        path = parsed.path.rstrip("/")
        if path.endswith("/api/generate"):
            path = path[: -len("/api/generate")] + "/api/tags"
        else:
            path = path + "/api/tags"
        return urllib.parse.urlunparse(parsed._replace(path=path, query="", params="", fragment=""))

    def assert_available(self, model_tag: str) -> None:
        request = urllib.request.Request(self.tags_endpoint, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise OllamaClientError(
                f"Ollama endpoint unavailable at {self.tags_endpoint}: {_url_error_reason(exc)}"
            ) from exc
        except TimeoutError as exc:
            raise OllamaClientError(f"Ollama endpoint timed out at {self.tags_endpoint}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaClientError(f"Ollama tags endpoint returned malformed JSON: {self.tags_endpoint}") from exc
        models = payload.get("models", []) if isinstance(payload, dict) else []
        names = {
            str(item.get("name") or item.get("model"))
            for item in models
            if isinstance(item, dict) and (item.get("name") or item.get("model"))
        }
        if model_tag not in names:
            available = ", ".join(sorted(names)) or "none"
            raise OllamaClientError(
                f"configured Ollama model '{model_tag}' is not available at {self.tags_endpoint}; available models: {available}"
            )

    def complete_response(
        self,
        prompt: str,
        *,
        model_tag: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        response_format: str | dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResponse:
        if reasoning_effort is not None:
            raise OllamaClientError(
                "reasoning_effort is supported only by the API backend"
            )
        payload: dict[str, Any] = {
            "model": model_tag,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "top_p": top_p},
        }
        if seed is not None:
            payload["options"]["seed"] = seed
        if num_predict is not None:
            payload["options"]["num_predict"] = num_predict
        if num_ctx is not None:
            payload["options"]["num_ctx"] = num_ctx
        if response_format is not None:
            payload["format"] = response_format
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise OllamaClientError(f"Ollama generate endpoint unavailable at {self.endpoint}: {_url_error_reason(exc)}") from exc
        except TimeoutError as exc:
            raise OllamaClientError(f"Ollama generate endpoint timed out at {self.endpoint}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaClientError(f"Ollama generate endpoint returned malformed JSON: {self.endpoint}") from exc
        if not isinstance(body, dict):
            raise OllamaClientError("Ollama generate response must be a JSON object")
        text = str(body.get("response", ""))
        prompt_count = body.get("prompt_eval_count")
        completion_count = body.get("eval_count")
        if isinstance(prompt_count, int) and isinstance(completion_count, int):
            return CompletionResponse(
                text=text,
                prompt_tokens=prompt_count,
                completion_tokens=completion_count,
                token_count_source="provider",
                provider_token_usage={"prompt_eval_count": prompt_count, "eval_count": completion_count},
            )
        return CompletionResponse(
            text=text,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            token_count_source="estimated",
            provider_token_usage={},
        )

    def complete(
        self,
        prompt: str,
        *,
        model_tag: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        response_format: str | dict[str, Any] | None = None,
    ) -> str:
        return self.complete_response(
            prompt,
            model_tag=model_tag,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            num_predict=num_predict,
            num_ctx=num_ctx,
            response_format=response_format,
        ).text

    def config_snapshot(self) -> dict[str, Any]:
        return redact_client_config({"backend": "ollama", "provider": "ollama", "endpoint": self.endpoint, "tags_endpoint": self.tags_endpoint, "timeout": self.timeout})


class OpenAICompatibleAPIClient:
    def __init__(
        self,
        endpoint: str = DEFAULT_API_ENDPOINT,
        timeout: int = DEFAULT_OLLAMA_TIMEOUT,
        api_key_env: str = DEFAULT_API_KEY_ENV,
    ):
        self.endpoint = endpoint
        self.timeout = timeout
        self.api_key_env = api_key_env

    def _api_key(self) -> str:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise APIClientError(f"API key environment variable '{self.api_key_env}' is not set")
        return api_key

    @property
    def models_endpoint(self) -> str:
        parsed = urllib.parse.urlsplit(self.endpoint)
        path = parsed.path.rstrip("/")
        suffix = "/chat/completions"
        if path.endswith(suffix):
            path = path[: -len(suffix)] + "/models"
        else:
            path = path.rsplit("/", 1)[0] + "/models"
        return urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, path, "", "")
        )

    def assert_available(self, model_tag: str) -> None:
        api_key = self._api_key()
        if not model_tag:
            raise APIClientError("API model tag must not be empty")
        request = urllib.request.Request(
            self.models_endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise APIClientError(
                f"API model catalog unavailable at {self.models_endpoint}: "
                f"{_url_error_reason(exc)}"
            ) from exc
        except TimeoutError as exc:
            raise APIClientError(
                f"API model catalog timed out at {self.models_endpoint}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise APIClientError("API model catalog returned malformed JSON") from exc
        raw_models = body.get("data", []) if isinstance(body, dict) else []
        model_ids = {
            str(item.get("id"))
            for item in raw_models
            if isinstance(item, dict) and item.get("id")
        }
        if model_tag not in model_ids:
            raise APIClientError(
                f"configured API model {model_tag!r} is not present in the provider catalog"
            )

    def complete_response(
        self,
        prompt: str,
        *,
        model_tag: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        num_predict: int | None = None,
        num_ctx: int | None = None,
        response_format: str | dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        require_parameters: bool = False,
        provider_routing: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> CompletionResponse:
        if num_ctx is not None:
            raise APIClientError("num_ctx is supported only by the Ollama backend")
        payload: dict[str, Any] = {
            "model": model_tag,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "top_p": top_p,
        }
        if response_format is not None:
            # TASK-064: translate the canonical schema into OpenRouter's strict
            # json_schema dialect. Fail closed -- any construct that cannot be
            # expressed exactly raises rather than degrading to prompt-only
            # JSON. Server-side enforcement is an optimisation only; the caller
            # must still verify every completion against the ORIGINAL schema,
            # because some providers accept response_format and ignore it.
            from evo_blackboard.agents.schema_translation import (
                build_response_format,
            )

            if not isinstance(response_format, dict):
                raise APIClientError(
                    "OpenRouter structured output requires a JSON-schema object, "
                    f"got {type(response_format).__name__}"
                )
            block = build_response_format(response_format)
            block.pop("_unenforced_server_side", None)
            payload["response_format"] = block
        if seed is not None:
            payload["seed"] = seed
        if num_predict is not None:
            payload["max_tokens"] = num_predict
        if reasoning_effort is not None:
            # OpenRouter's unified reasoning parameter. The provider validates
            # the value and answers 400 on anything outside its enumeration,
            # so a typo fails the call rather than silently running at the
            # model default.
            payload["reasoning"] = {"effort": reasoning_effort}
        if require_parameters:
            # OpenRouter routes each request across several providers for the
            # same model, and not all providers support the same parameters. A
            # provider that rejects one (a strict schema, a seed) answers 400,
            # so failures are intermittent: the same payload succeeds or fails
            # depending on where it lands. This pins routing to providers that
            # support everything the request carries.
            payload["provider"] = {"require_parameters": True}
        if provider_routing:
            # OpenRouter provider preferences, e.g. {"order": ["deepinfra"], "allow_fallbacks": false}.
            # Pinning one provider freezes the serving condition (quantization, parameter support).
            # Absent by default, so existing conditions are unchanged.
            payload["provider"] = {**payload.get("provider", {}), **provider_routing}
        if extra_body:
            # Opt-in (A16, local servers such as vLLM): extra top-level request fields, e.g. a chat-template
            # switch for the model's thinking mode. A value of None removes that field from the request.
            # Absent by default, so existing requests are unchanged.
            for field, value in extra_body.items():
                if value is None:
                    payload.pop(field, None)
                else:
                    payload[field] = value
        body, attempt_count = self._post_payload(payload)
        if not isinstance(body, dict):
            raise APIClientError("API completion response must be a JSON object")
        text = self._extract_text(body)
        usage = body.get("usage", {})
        prompt_count = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        completion_count = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if isinstance(prompt_count, int) and isinstance(completion_count, int):
            provider_usage = {
                key: value
                for key, value in usage.items()
                if isinstance(key, str) and isinstance(value, int)
            }
            provider_usage["api_attempts"] = attempt_count
            return CompletionResponse(
                text=text,
                prompt_tokens=prompt_count,
                completion_tokens=completion_count,
                token_count_source="provider",
                provider_token_usage=provider_usage,
            )
        return CompletionResponse(
            text=text,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            token_count_source="estimated",
            provider_token_usage={"api_attempts": attempt_count},
        )

    def _post_payload(self, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Send one chat-completions request; return (response body, attempts made). The request is built and the
        response is read by complete_response either way, so a subclass that carries the request differently
        (A30: evo_blackboard.agents.batch_client.BatchAPIClient, OpenRouter's Batch API) changes nothing else."""
        data = json.dumps(payload).encode("utf-8")
        api_key = self._api_key()
        retryable_statuses = {429, 500, 502, 503, 504}
        max_attempts = 4
        attempt_count = 0
        body: dict[str, Any]
        try:
            for attempt in range(max_attempts):
                attempt_count = attempt + 1
                request = urllib.request.Request(
                    self.endpoint,
                    data=data,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        body = json.loads(response.read().decode("utf-8"))
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code in retryable_statuses and attempt < max_attempts - 1:
                        time.sleep(min(2**attempt, 8))
                        continue
                    raise
                except (
                    urllib.error.URLError,
                    http.client.HTTPException,
                    ConnectionError,
                ):
                    # A provider that closes the connection mid-request raises
                    # http.client.RemoteDisconnected, which is neither a
                    # URLError nor an HTTPError, so it escaped the retry loop
                    # and killed long runs outright. Transport failures are
                    # retried exactly like a retryable status code.
                    if attempt < max_attempts - 1:
                        time.sleep(min(2**attempt, 8))
                        continue
                    raise
            else:  # pragma: no cover - loop always breaks or raises
                raise APIClientError("API completion retry loop exited without a response")
        except urllib.error.URLError as exc:
            raise APIClientError(f"API completion endpoint unavailable at {self.endpoint}: {_url_error_reason(exc)}") from exc
        except (http.client.HTTPException, ConnectionError) as exc:
            raise APIClientError(
                f"API completion connection failed at {self.endpoint}: "
                f"{type(exc).__name__}") from exc
        except TimeoutError as exc:
            raise APIClientError(f"API completion endpoint timed out at {self.endpoint}") from exc
        except json.JSONDecodeError as exc:
            raise APIClientError(f"API completion endpoint returned malformed JSON: {self.endpoint}") from exc
        return body, attempt_count

    def _extract_text(self, body: dict[str, Any]) -> str:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            # Keep the provider's error object in the message (diagnostic only; the prefix is unchanged).
            detail = json.dumps(body.get("error"))[:300] if isinstance(body, dict) and body.get("error") is not None else ""
            raise APIClientError("API completion response did not include choices" + (f"; error={detail}" if detail else ""))
        choice = choices[0]
        if not isinstance(choice, dict):
            raise APIClientError("API completion choice must be a JSON object")
        message = choice.get("message")
        if isinstance(message, dict):
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict)
                )
            # Fail closed on an empty completion. A provider may return
            # `content: null` -- a refusal, a reasoning-only turn, or a cap
            # reached while reasoning -- and still report usage. `str(None)`
            # would turn that into the literal text "None", which is then
            # scored as a wrong answer rather than a failed call. The bounded
            # worker-call retry absorbs the transient case; a persistent one
            # must abort the run instead of entering the record as a result.
            if content is None or not str(content).strip():
                raise APIClientError(
                    "API completion returned empty message content "
                    f"(finish_reason={choice.get('finish_reason')!r}, "
                    f"native_finish_reason={choice.get('native_finish_reason')!r}); "
                    "refusing to score an empty completion"
                )
            return str(content)
        if "text" in choice:
            return str(choice.get("text", ""))
        raise APIClientError("API completion choice did not include message content")

    def config_snapshot(self) -> dict[str, Any]:
        return redact_client_config(
            {
                "backend": "api",
                "provider": "openai_compatible",
                "endpoint": self.endpoint,
                "models_endpoint": self.models_endpoint,
                "timeout": self.timeout,
                "api_key_env": self.api_key_env,
            }
        )


def client_from_manifest(manifest: WorkerManifest) -> CompletionClient:
    if manifest.backend == "api":
        return OpenAICompatibleAPIClient(
            endpoint=manifest.endpoint or DEFAULT_API_ENDPOINT,
            timeout=manifest.timeout or DEFAULT_OLLAMA_TIMEOUT,
            api_key_env=manifest.api_key_env or DEFAULT_API_KEY_ENV,
        )
    return OllamaClient(
        endpoint=manifest.endpoint or DEFAULT_OLLAMA_ENDPOINT,
        timeout=manifest.timeout or DEFAULT_OLLAMA_TIMEOUT,
    )


class FixedWorker:
    def __init__(
        self,
        manifest: WorkerManifest,
        completion_fn: Callable[[str], str] | None = None,
        client: CompletionClient | None = None,
    ) -> None:
        self.manifest = manifest
        self.completion_fn = completion_fn
        self.client = client or client_from_manifest(manifest)

    def complete(
        self,
        node_id: str,
        rendered_prompt: str,
        *,
        max_completion_tokens: int | None = None,
        response_format: str | dict[str, Any] | None = None,
    ) -> SolverReport:
        if self.completion_fn is not None:
            raw = self.completion_fn(rendered_prompt)
            prompt_tokens = estimate_tokens(rendered_prompt)
            completion_tokens = estimate_tokens(raw)
            token_count_source: Literal["provider", "estimated"] = "estimated"
            provider_token_usage: dict[str, int] = {}
        else:
            configured_limit = self.manifest.num_predict
            if max_completion_tokens is not None:
                configured_limit = (
                    max_completion_tokens
                    if configured_limit is None
                    else min(configured_limit, max_completion_tokens)
                )
            completion_kwargs: dict[str, Any] = {
                "model_tag": self.manifest.model_tag,
                "temperature": self.manifest.temperature,
                "top_p": self.manifest.top_p,
                "seed": self.manifest.seed,
                "num_predict": configured_limit,
                "num_ctx": self.manifest.num_ctx,
            }
            if response_format is not None:
                completion_kwargs["response_format"] = response_format
            if self.manifest.reasoning_effort is not None:
                # Sent only when configured, so clients written against the
                # older protocol keep working. The manifest validator already
                # refuses effort on a non-API backend, so nothing is lost.
                completion_kwargs["reasoning_effort"] = self.manifest.reasoning_effort
            completion = self.client.complete_response(
                rendered_prompt,
                **completion_kwargs,
            )
            raw = completion.text
            prompt_tokens = completion.prompt_tokens
            completion_tokens = completion.completion_tokens
            token_count_source = completion.token_count_source
            provider_token_usage = dict(completion.provider_token_usage)
            if self.manifest.backend == "api" and "api_attempts" not in provider_token_usage:
                provider_token_usage["api_attempts"] = 1
        return SolverReport(
            node_id=node_id,
            raw_response=raw,
            extracted_artifacts=[],
            confidence_claim=0.0,
            rendered_prompt=rendered_prompt,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            token_count_source=token_count_source,
            provider_token_usage=provider_token_usage,
        )


def default_gpqa_manifest(seed: int, run_id: str | None = None) -> WorkerManifest:
    return WorkerManifest(
        backend="ollama",
        model_tag=DEFAULT_GPQA_WORKER_MODEL,
        temperature=0.0,
        top_p=1.0,
        concurrency_limit=1,
        prompt_version=DEFAULT_PROMPT_VERSION,
        prompt_content_hash=prompt_content_hash(DEFAULT_PROMPT_VERSION),
        parser_version=DEFAULT_PARSER_VERSION,
        verifier_version=DEFAULT_VERIFIER_VERSION,
        seed=seed,
        run_id=run_id,
        endpoint=DEFAULT_OLLAMA_ENDPOINT,
        timeout=DEFAULT_OLLAMA_TIMEOUT,
    )
