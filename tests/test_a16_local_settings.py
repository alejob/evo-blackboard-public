"""Offline checks of the actual CLI and wire payload, without model execution."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from evo_blackboard.experiments.local_settings import check_local_sampling, validate_local_settings
from scripts.a16_cerberos.replication_settings import build_profile
from scripts.group_structure_evolution import LiveModel

MODEL = "google/gemma-4-31b-it"
ENDPOINT = "http://127.0.0.1:18010/v1/chat/completions"
BODY = {"reasoning": None, "chat_template_kwargs": {"enable_thinking": True}, "stream": False}
ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINTS = [
    ("scripts/a10/solo_calibrate.py", []),
    ("scripts/a12/curve_n.py", ["--seed", "7", "--split", "missing.json"]),
    ("scripts/group_structure_evolution.py", ["--replicate-seed", "7"]),
]


@pytest.fixture
def serving(tmp_path):
    receipt = {"revision": "pinned-revision", "dtype_counts": {"BF16": 1188}, "remote_path": "/weights/gemma"}
    receipt_path = tmp_path / "weights_receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    manifest = {"condition": "test-bf16", "model_repo": "google/gemma-4-31B-it",
        "served_model": MODEL, "revision": receipt["revision"], "model_path": receipt["remote_path"],
        "vllm_version": "0.30.0", "endpoints": [ENDPOINT],
        "server_args": ["--dtype", "bfloat16", "--reasoning-parser", "gemma4", "--generation-config", "vllm"],
        "decoding": {"temperature": 1.0, "top_p": 1.0, "enable_thinking": True},
        "runtime_sha256": {"weights_receipt.json": hashlib.sha256(receipt_path.read_bytes()).hexdigest()}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def validate(serving, **overrides):
    args = {"model": MODEL, "endpoint": ENDPOINT, "temperature": 1.0,
            "extra_body": deepcopy(BODY), "serving_manifest": serving}
    args.update(overrides)
    return validate_local_settings(**args)


def test_pr15_guard_preserves_openrouter_and_explicit_legacy_override():
    check_local_sampling(None, 0.0, False)
    check_local_sampling(ENDPOINT, 1.0, False)
    check_local_sampling(ENDPOINT, 0.0, True)
    with pytest.raises(SystemExit, match="temperature 0"):
        check_local_sampling(ENDPOINT, 0.0, False)
    with pytest.raises(SystemExit, match="temperature 0"):
        LiveModel("other/local-model", 100, endpoint=ENDPOINT)


@pytest.mark.parametrize("script,required", ENTRY_POINTS)
@pytest.mark.parametrize("flags,message", [
    ([], "temperature 0"),
    (["--temperature", "0.5", "--allow-temperature-zero"], "requires --temperature 1.0"),
    (["--temperature", "1.0"], "enable_thinking=true"),
    (["--temperature", "1.0", "--extra-body-json", json.dumps(BODY)], "requires --local-serving-manifest"),
    (["--temperature", "1.0", "--extra-body-json", '{"temperature":0}'], "temperature 0"),
])
def test_all_entry_points_reject_before_data_env_or_output(tmp_path, script, required, flags, message):
    out = tmp_path / "must-not-exist"
    result = subprocess.run([sys.executable, str(ROOT / script), "--mode", "fake", "--out", str(out),
                             "--model", MODEL, "--endpoint", ENDPOINT, *required, *flags],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and message in result.stderr
    assert not out.exists()
    assert "FileNotFoundError" not in result.stderr


@pytest.mark.parametrize("extra", [None, {}, {"chat_template_kwargs": {"enable_thinking": False}},
                                  {"chat_template_kwargs": {"enable_thinking": 1}}])
def test_thinking_must_be_explicit_true(serving, extra):
    with pytest.raises(SystemExit, match="enable_thinking=true"):
        validate(serving, extra_body=extra)


@pytest.mark.parametrize("field,value", [("temperature", 1.0), ("model", "ollama/gemma"),
    ("top_p", 0.1), ("max_tokens", 128), ("chat_template", "thinking off"), ("messages", [])])
def test_extra_body_cannot_override_frozen_request_fields(serving, field, value):
    with pytest.raises(SystemExit, match="extra-body"):
        validate(serving, extra_body={**deepcopy(BODY), field: value})


@pytest.mark.parametrize("changes,message", [
    ({"vllm_version": None}, "prepared vLLM"),
    ({"engine": "ollama"}, "prepared vLLM"),
    ({"served_model": "other-model"}, "served_model"),
    ({"endpoints": ["http://localhost:11434/v1/chat/completions"]}, "not a replica"),
    ({"server_args": ["--dtype", "auto"]}, "explicit vLLM BF16"),
    ({"server_args": ["--dtype", "bfloat16", "--quantization", "awq"]}, "must not override quantization"),
    ({"server_args": ["--dtype=bfloat16", "--quantization=bitsandbytes"]}, "must not override quantization"),
    ({"decoding": {"temperature": 0.0, "top_p": 1.0, "enable_thinking": True}}, "manifest must freeze"),
])
def test_unsafe_or_mismatched_serving_plan_is_rejected(serving, changes, message):
    manifest = json.loads(serving.read_text())
    manifest.update(changes)
    serving.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match=message):
        validate(serving)


def test_receipt_checksum_and_dtype_verified(serving):
    receipt_path = serving.parent / "weights_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["dtype_counts"] = {"BF16": 1187, "F8_E4M3": 1}
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(SystemExit, match="checksum"):
        validate(serving)
    manifest = json.loads(serving.read_text())
    manifest["runtime_sha256"]["weights_receipt.json"] = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    serving.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="unquantized BF16"):
        validate(serving)


def test_localhost_is_equivalent_but_other_port_or_alias_needs_manifest(serving):
    evidence = validate(serving, endpoint=ENDPOINT.replace("127.0.0.1", "localhost"))
    assert evidence["dtype"] == "BF16" and evidence["enable_thinking"] is True
    with pytest.raises(SystemExit, match="not a replica"):
        validate(serving, endpoint=ENDPOINT.replace("18010", "18011"))
    with pytest.raises(SystemExit, match="requires --local-serving-manifest"):
        validate(serving, model="gemma4_31B", serving_manifest=None)


def test_all_worker_requests_send_identical_settings_with_thinking_and_bf16_provenance(serving, monkeypatch):
    sent = []
    monkeypatch.setenv("LOCAL_SETTINGS_TEST_KEY", "unused")
    def fake_urlopen(request, **kwargs):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": '{"output":[[1]]}'},
                                                  "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 7, "completion_tokens": 9000}}).encode())
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    body = deepcopy(BODY)
    model = LiveModel(MODEL, 32768, temperature=1.0, endpoint=ENDPOINT,
                      api_key_env="LOCAL_SETTINGS_TEST_KEY", extra_body=body, local_serving_manifest=serving)
    body["chat_template_kwargs"]["enable_thinking"] = False
    for seed, prompt in enumerate(("screen", "blind curve proposal", "curve deliberation", "evolution deliberation")):
        text, pin, pout = model.complete(None, prompt, seed, {"type": "object"}, "medium")
        assert text == '{"output":[[1]]}' and (pin, pout) == (7, 9000)
    assert len(sent) == 4
    assert all(p["temperature"] == 1.0 and p["top_p"] == 1.0 and p["max_tokens"] == 32768
               and p["chat_template_kwargs"]["enable_thinking"] is True and p["model"] == MODEL for p in sent)
    assert all("reasoning" not in p for p in sent)
    assert model.local_serving["dtype"] == "BF16"


def test_profile_is_plan_only_and_freezes_all_three_group_sizes(serving):
    profile = build_profile(serving)
    assert profile["mode"] == "PREPARED ONLY"
    assert profile["gpu_model_loads"] == profile["real_inference_calls"] == 0
    assert [g["agents"] for g in profile["groups"]] == [10, 25, 50]
    common = profile["common_arguments"]
    assert common[common.index("--temperature") + 1] == "1.0"
    assert json.loads(common[common.index("--extra-body-json") + 1]) == BODY
    assert "--local-serving-manifest" in common
