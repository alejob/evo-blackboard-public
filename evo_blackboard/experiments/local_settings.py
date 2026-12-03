"""Offline checks for A16 local sampling and the Cerberos Gemma BF16 condition.

This checks a frozen serving plan, not a running server. The launcher must still
verify model files/dependencies and start that exact plan when authorized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def check_local_sampling(endpoint: str | None, temperature: float, allow_zero: bool) -> None:
    """PR #15 guard; keep historical OpenRouter defaults unchanged."""
    if endpoint and temperature == 0.0 and not allow_zero:
        raise SystemExit(
            "refusing a local-server run at temperature 0: open models obey it and give near-identical "
            "answers; pass --temperature 1.0 (the A16 setting), or --allow-temperature-zero to insist"
        )


def add_local_settings_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--allow-temperature-zero", action="store_true",
                        help="Explicit legacy override; unavailable for the Gemma replication")
    parser.add_argument("--local-serving-manifest", type=Path, default=None,
                        help="Frozen Cerberos vLLM BF16 manifest; required for local Gemma 4 31B")


def _gemma31(model: str) -> bool:
    tag = model.lower().replace("_", "-")
    return "gemma4" in tag.replace("-", "") and "31b" in tag


def _endpoint_key(endpoint: str) -> tuple[str, str | None, int | None, str]:
    parsed = urlsplit(endpoint)
    host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
    return parsed.scheme, host, parsed.port, parsed.path.rstrip("/")


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read local serving evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"local serving evidence must be a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_local_settings(*, model: str, endpoint: str | None, temperature: float,
                            top_p: float = 1.0, allow_zero: bool = False,
                            extra_body: dict[str, Any] | None = None,
                            serving_manifest: str | Path | None = None) -> dict[str, Any] | None:
    """Fail before data loading or inference; return provenance for run manifests."""
    check_local_sampling(endpoint, temperature, allow_zero)
    body = {} if extra_body is None else extra_body
    if not isinstance(body, dict):
        raise SystemExit("--extra-body-json must be a JSON object")
    if endpoint:
        # The API client merges these fields after the normal decoding settings.
        if "temperature" in body:
            check_local_sampling(endpoint, body["temperature"], allow_zero)
            if body["temperature"] != temperature:
                raise SystemExit("extra-body temperature must match --temperature")
    if not endpoint:
        if serving_manifest:
            raise SystemExit("--local-serving-manifest requires --endpoint")
        return None
    if not _gemma31(model) and not serving_manifest:
        return None
    if temperature != 1.0 or isinstance(temperature, bool):
        raise SystemExit("Gemma replication requires --temperature 1.0; the legacy zero override does not apply")
    if top_p != 1.0:
        raise SystemExit("Gemma replication requires --top-p 1.0")
    template = body.get("chat_template_kwargs")
    if not isinstance(template, dict) or template.get("enable_thinking") is not True:
        raise SystemExit("Gemma replication requires chat_template_kwargs.enable_thinking=true")
    overridden = set(body) & {"model", "messages", "temperature", "top_p", "seed", "max_tokens",
                              "max_completion_tokens", "response_format", "chat_template"}
    if overridden:
        raise SystemExit(f"Gemma replication forbids extra-body overrides of {sorted(overridden)}")
    if not serving_manifest:
        raise SystemExit("Gemma replication requires --local-serving-manifest with vLLM BF16 evidence")
    path = Path(serving_manifest).resolve()
    manifest = _json_object(path)
    if not _gemma31(str(manifest.get("model_repo", ""))) or model != manifest.get("served_model"):
        raise SystemExit("Gemma model must match the BF16 manifest's served_model")
    if _endpoint_key(endpoint) not in [_endpoint_key(e) for e in manifest.get("endpoints", [])]:
        raise SystemExit("local endpoint is not a replica recorded in the serving manifest")
    args = manifest.get("server_args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise SystemExit("invalid vLLM server_args in serving manifest")
    def option(flag: str) -> str | None:
        values = [a.split("=", 1)[1] if "=" in a else
                  (args[i + 1] if i + 1 < len(args) else None)
                  for i, a in enumerate(args) if a == flag or a.startswith(flag + "=")]
        return values[0] if len(values) == 1 else None
    if not manifest.get("vllm_version") or manifest.get("engine", "vllm") != "vllm":
        raise SystemExit("Gemma replication requires a prepared vLLM server")
    if option("--dtype") not in ("bfloat16", "bf16"):
        raise SystemExit("Gemma replication requires explicit vLLM BF16 dtype")
    if any(a.split("=", 1)[0] in ("--quantization", "-q", "--load-format", "--chat-template",
                                  "--chat-template-kwargs") for a in args):
        raise SystemExit("Gemma BF16 plan must not override quantization, loading or the thinking template")
    if option("--reasoning-parser") != "gemma4" or option("--generation-config") != "vllm":
        raise SystemExit("Gemma plan requires the gemma4 reasoning parser and vllm generation config")
    decoding = manifest.get("decoding", {})
    if (decoding.get("temperature"), decoding.get("top_p")) != (1.0, 1.0) or decoding.get("enable_thinking") is not True:
        raise SystemExit("serving manifest must freeze temperature 1, top_p 1 and thinking on")
    receipt_path = path.parent / "weights_receipt.json"
    receipt = _json_object(receipt_path)
    digest = _sha256(receipt_path)
    if digest != manifest.get("runtime_sha256", {}).get("weights_receipt.json"):
        raise SystemExit("BF16 weights receipt checksum differs from the frozen manifest")
    counts = receipt.get("dtype_counts", {})
    if set(counts) != {"BF16"} or not isinstance(counts["BF16"], int) or counts["BF16"] <= 0:
        raise SystemExit("Gemma replication requires unquantized BF16 weight tensors")
    if not manifest.get("revision") or receipt.get("revision") != manifest["revision"]:
        raise SystemExit("BF16 weight revision differs from the serving manifest")
    if receipt.get("remote_path") != manifest.get("model_path"):
        raise SystemExit("BF16 weight path differs from the serving manifest")
    return {"manifest_path": str(path), "manifest_sha256": _sha256(path),
            "weights_receipt_sha256": digest, "condition": manifest.get("condition"),
            "engine": "vllm", "vllm_version": manifest["vllm_version"],
            "model_repo": manifest["model_repo"], "revision": manifest["revision"],
            "served_model": model, "endpoint": endpoint, "dtype": "BF16",
            "temperature": temperature, "top_p": top_p, "enable_thinking": True}


def local_model_options(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Validate CLI options before any environment, task or output setup."""
    check_local_sampling(args.endpoint, args.temperature, args.allow_temperature_zero)
    try:
        body = json.loads(args.extra_body_json) if args.extra_body_json else None
    except ValueError as exc:
        raise SystemExit(f"invalid --extra-body-json: {exc}") from exc
    evidence = validate_local_settings(model=args.model, endpoint=args.endpoint,
        temperature=args.temperature, top_p=getattr(args, "top_p", 1.0),
        allow_zero=args.allow_temperature_zero, extra_body=body,
        serving_manifest=args.local_serving_manifest)
    options = {k: v for k, v in (("endpoint", args.endpoint), ("api_key_env", args.api_key_env),
                                 ("extra_body", body)) if v is not None}
    if args.allow_temperature_zero:
        options["allow_temperature_zero"] = True
    if args.local_serving_manifest:
        options["local_serving_manifest"] = args.local_serving_manifest
    return options, evidence
