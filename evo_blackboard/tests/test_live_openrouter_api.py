from __future__ import annotations

import os
from pathlib import Path

import pytest

from evo_blackboard.agents.local_model import (
    DEFAULT_API_ENDPOINT,
    DEFAULT_API_KEY_ENV,
    DEFAULT_API_WORKER_MODEL,
    OpenAICompatibleAPIClient,
)


def _load_api_key_from_dotenv() -> None:
    if os.environ.get(DEFAULT_API_KEY_ENV):
        return
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key == DEFAULT_API_KEY_ENV and value.strip():
            os.environ.setdefault(DEFAULT_API_KEY_ENV, value.strip())
            return


@pytest.mark.live_api
def test_live_openrouter_gemma3_4b_api_smoke() -> None:
    if os.environ.get("RUN_LIVE_API_TESTS") != "1":
        pytest.skip("set RUN_LIVE_API_TESTS=1 to call the live OpenRouter API")
    _load_api_key_from_dotenv()
    if not os.environ.get(DEFAULT_API_KEY_ENV):
        pytest.skip(f"{DEFAULT_API_KEY_ENV} is not set")

    client = OpenAICompatibleAPIClient(
        endpoint=DEFAULT_API_ENDPOINT,
        timeout=60,
        api_key_env=DEFAULT_API_KEY_ENV,
    )
    completion = client.complete_response(
        'Reply with exactly this token and nothing else: gemma3-api-ok',
        model_tag=DEFAULT_API_WORKER_MODEL,
        temperature=0.0,
        top_p=1.0,
        seed=20260706,
        num_predict=16,
    )

    assert completion.text.strip()
    assert completion.prompt_tokens >= 0
    assert completion.completion_tokens >= 0
    assert completion.prompt_tokens + completion.completion_tokens > 0
    assert completion.token_count_source in {"provider", "estimated"}
    assert client.config_snapshot() == {
        "backend": "api",
        "provider": "openai_compatible",
        "endpoint": DEFAULT_API_ENDPOINT,
        "timeout": 60,
        "api_key_env": DEFAULT_API_KEY_ENV,
    }
