"""CPU-only, explicitly authorized replacement of calls lost in a node reboot."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from zoneinfo import ZoneInfo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--audit-module", type=Path, required=True)
    args = parser.parse_args()
    parent, root = args.parent.resolve(), args.root.resolve()
    if root == parent or root.exists():
        raise RuntimeError("Use a new, separate recovery root")
    sys.path.insert(0, str(parent / "source"))
    from evo_blackboard.experiments.checkpoint import atomic_json, content_hash, read_checkpoint
    from scripts.a16_cerberos.runtime import sha256, verify_files
    spec = importlib.util.spec_from_file_location("reboot_audit", args.audit_module)
    recovery = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = recovery
    spec.loader.exec_module(recovery)
    old = json.loads((parent / "manifest.json").read_text())
    verify_files(parent, old, full_weights=False)
    node = subprocess.check_output(["scontrol", "show", "node", "cerberos", "-o"], text=True, timeout=5)
    boot = re.search(r"BootTime=(\S+)", node)[1]
    uptime = subprocess.check_output(["uptime", "-s"], text=True).strip().replace(" ", "T")
    if boot != uptime or boot != "2026-10-08T20:54:37":
        raise RuntimeError("This authorized audit is bound to the confirmed October 8 reboot")
    boot_unix = datetime.fromisoformat(boot).replace(tzinfo=ZoneInfo(old["schedule"]["timezone"])).timestamp()
    with recovery.parent_locks(parent, old):
        missing = {}
        for curve in old["curves"]:
            cp = parent / "runs" / curve["name"] / "checkpoints"
            for path in (cp / "requests").glob("*/*.json"):
                if not (cp / "responses" / path.relative_to(cp / "requests")).exists():
                    request = read_checkpoint(path)
                    key = content_hash(["curve", request["request"]["namespace"], "value"])
                    route = read_checkpoint(cp / "routes" / key[:2] / (key + ".json"))
                    if not route["value"]["sent_unix"] < boot_unix:
                        raise RuntimeError("Missing call was not dispatched before the confirmed reboot")
                    missing[str(path.relative_to(parent))] = {"sha256": sha256(path),
                        "namespace": request["request"]["namespace"], "route": route["value"]}
        if len(missing) != 24:
            raise RuntimeError("Missing set differs from the 24 audited interrupted calls")
        authorization = {"parent_root": str(parent), "parent_manifest_sha256": sha256(parent / "manifest.json"),
            "boot_unix": boot_unix, "boot_time": boot, "uptime_confirmation": uptime,
            "node_evidence": node.strip(), "operator_authorized_replacement": True,
            "authorization": "user requested audit and relaunch on 2026-10-09",
            "requests": missing, "original_token_usage": None,
            "extra_completion_tokens_upper_bound": 24 * 32768,
            "analysis_policy": "24 original outcomes remain unrecoverable; replacement completions are new attempts; original partial tokens are unknown, never zero"}
        units, audit = recovery.inspect_parent(parent, old, interruption_audit=authorization)
        if audit["inherited_responses"] != 5749 or audit["excluded_context_rejections"]:
            raise RuntimeError("Known response set differs from the audited recovery")
        root.mkdir()
        for name in ("logs", "metrics", "operators"):
            (root / name).mkdir()
        (root / "source").symlink_to(parent / "source", target_is_directory=True)
        (root / ".venv").symlink_to((parent / ".venv").resolve(), target_is_directory=True)
        from shutil import copy2
        for name in set(old["runtime_sha256"]) | {"weights_receipt.json", "requirements.lock.txt"}:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(parent / name, target)
        manifest = deepcopy(old)
        manifest.update(condition="a16_gemma_bf16_curve25_reboot_recovery_20261009_v1",
            output_path=str(root / "runs"), previous_interrupted_study=str(parent),
            previous_responses_reused=5749,
            recovery={**audit, "parent_condition": old["condition"], "parent_max_model_len": old["max_model_len"],
                      "interruption_authorization": authorization})
        manifest["scientific_registration"] = {**old["scientific_registration"],
            "condition": manifest["condition"], "reboot_recovery": manifest["recovery"]}
        atomic_json(root / "manifest.json", manifest)
        atomic_json(root / "interruption_audit.json", authorization)
        verify_files(root, manifest, full_weights=False)
        recovery.import_units(root, manifest, units)
        receipt = {"source_host": "cerberos", "artifact_root": str(root), "parent_root": str(parent),
            "manifest_sha256": sha256(root / "manifest.json"), "parent_manifest_sha256": audit["parent_manifest_sha256"],
            "parent_snapshot_sha256": audit["checkpoint_snapshot_sha256"], "inherited_responses": 5749,
            "excluded_context_rejections": 0, "interrupted_original_attempts": 24,
            "replacement_policy": authorization["analysis_policy"], "inference_calls": 0,
            "remaining_real_calls": manifest["attempts"] - 5749,
            "weights_and_decoding_unchanged": True}
        atomic_json(root / "recovery_ready.json", receipt)
        recovery.verify_ready(root, manifest)
        # Re-read the whole original snapshot after import; a changed parent blocks launch.
        _, after = recovery.inspect_parent(parent, old, interruption_audit=authorization)
        if after != audit:
            raise RuntimeError("Original parent changed during preparation")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
