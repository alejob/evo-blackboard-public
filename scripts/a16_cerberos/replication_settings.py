"""Prepare shared Gemma settings only: never start a server or send model calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evo_blackboard.experiments.local_settings import validate_local_settings


def build_profile(serving_manifest: Path, endpoint: str | None = None) -> dict:
    manifest = json.loads(serving_manifest.read_text())
    endpoint = endpoint or manifest["endpoints"][0]
    model = manifest["served_model"]
    extra = {"reasoning": None, "chat_template_kwargs": {"enable_thinking": True}, "stream": False}
    evidence = validate_local_settings(model=model, endpoint=endpoint, temperature=1.0,
        top_p=1.0, extra_body=extra, serving_manifest=serving_manifest)
    common = ["--model", model, "--endpoint", endpoint, "--api-key-env", "LOCAL_KEY",
              "--temperature", "1.0", "--max-tokens", "32768", "--effort", "medium",
              "--extra-body-json", json.dumps(extra, separators=(",", ":")),
              "--local-serving-manifest", str(serving_manifest.resolve())]
    return {"mode": "PREPARED ONLY", "gpu_model_loads": 0, "real_inference_calls": 0,
            "local_serving": evidence, "common_arguments": common,
            "screen": {"script": "scripts/a10/solo_calibrate.py",
                       "additional_arguments": ["--top-p", "1.0", "--skip-arc2", "--attempts", "4",
                           "--pool", "scripts/a16/screen_pool.json", "--seed", "116001"]},
            "groups": [{"agents": n, "curve": {"script": "scripts/a12/curve_n.py",
                            "additional_arguments": ["--agents", str(n)]},
                        "evolution": {"script": "scripts/group_structure_evolution.py",
                            "additional_arguments": ["--agents", str(n)]}} for n in (10, 25, 50)],
            "execution_prerequisites": [
                "A separately registered curve/evolution seed, split and fresh output path",
                "A launcher using this exact frozen BF16 serving plan",
                "Shared durable checkpoints and offline recovery validation for long-run execution",
                "Explicit authorization to launch; this profile does not execute anything"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serving-manifest", type=Path, required=True)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--out", type=Path, default=None, help="New settings JSON; refuse overwriting")
    args = parser.parse_args()
    profile = build_profile(args.serving_manifest, args.endpoint)
    rendered = json.dumps(profile, indent=2) + "\n"
    if args.out:
        with args.out.open("x") as f:
            f.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
