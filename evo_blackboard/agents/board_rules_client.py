"""Single-attempt OpenRouter transport for the v3 durable request journal."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol
import urllib.request

from evo_blackboard.agents.local_model import CompletionResponse
from evo_blackboard.genomes.board_rules_study import BoardWorker


class BoardClient(Protocol):
    def prepare(self) -> None: ...
    def send(self, body: dict[str, Any]) -> CompletionResponse: ...


class SingleAttemptOpenRouter:
    """Credentials load only immediately before a new journaled request.

    No model/catalog preflight, SDK retry or fallback endpoint is used. Exceptions
    propagate to the checkpoint journal, which retains uncertain request intent.
    """

    def __init__(self, worker: BoardWorker, *, root: Path):
        self.worker = worker
        self.root = root
        self._key: str | None = None

    def prepare(self) -> None:
        if self._key is not None:
            return
        for raw in (self.root / ".env").read_text().splitlines():
            line = raw.strip().removeprefix("export ")
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == "OPENROUTER_API_KEY":
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                self._key = value or None
        if self._key is None:
            raise ValueError("repository .env does not supply an OpenRouter credential")

    def send(self, body: dict[str, Any]) -> CompletionResponse:
        if self._key is None:
            raise RuntimeError("transport not prepared")
        request = urllib.request.Request(self.worker.endpoint,
            data=json.dumps(body, sort_keys=True).encode(), method="POST",
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._key})
        # urllib does not retry failed POSTs. Reject redirects, including to a
        # different provider, so the exact endpoint and credential stay scoped.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=self.worker.timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        usage = payload.get("usage", {})
        if not isinstance(usage, dict):
            usage = {}
        prompt = usage.get("prompt_tokens", -1)
        completion = usage.get("completion_tokens", -1)
        counts = {k: v for k, v in usage.items() if type(v) is int}
        counts["api_attempts"] = 1
        counts["wire_response_json"] = 1
        details = usage.get("completion_tokens_details", {})
        if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
            counts["reasoning_tokens"] = details["reasoning_tokens"]
        # Missing usage is durably retained, then rejected by the ledger; never
        # fabricate an estimate or resubmit a response whose usage is unknown.
        # Keep the entire provider envelope (including raw reasoning, when
        # returned) in the durable receipt. Workers consume only message content.
        return CompletionResponse(text=raw,
            prompt_tokens=prompt, completion_tokens=completion,
            token_count_source="provider", provider_token_usage=counts)
