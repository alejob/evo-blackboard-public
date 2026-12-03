"""CPU-only recovery bound to the audited October 11 Slurm signal interruption."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo


def fixed_checkpoint_source(source: str) -> str:
    old = "            self.control.restore_handlers()\n            self._release()"
    new = "            if self.handle_signals:\n                self.control.restore_handlers()\n            self._release()"
    if source.count(old) != 2 or new in source:
        raise RuntimeError("Unexpected historical handler implementation")
    return source.replace(old, new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--operators", type=Path, required=True)
    args = parser.parse_args()
    parent, root = args.parent.resolve(), args.root.resolve()
    if root.exists() or parent == root:
        raise RuntimeError("A fresh independent recovery root is required")
    sys.path.insert(0, str(parent / "source"))
    from evo_blackboard.experiments.checkpoint import atomic_json, content_hash, read_checkpoint
    from scripts.a16_cerberos.runtime import sha256, verify_files
    spec = importlib.util.spec_from_file_location("signal_recovery_audit", args.operators / "recovery.py")
    recovery = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = recovery
    spec.loader.exec_module(recovery)
    old = json.loads((parent / "manifest.json").read_text())
    verify_files(parent, old, full_weights=False)
    allocation = json.loads((parent / "slurm_allocation_252_0.json").read_text())
    if "EndTime=2026-10-11T15:07:32" not in allocation["allocation"]:
        raise RuntimeError("Unexpected interrupted allocation")
    cutoff = datetime(2026, 10, 11, 13, 7, 32, tzinfo=ZoneInfo("America/Santiago")).timestamp()
    with recovery.parent_locks(parent, old):
        missing = {}
        for curve in old["curves"]:
            cp = parent / "runs" / curve["name"] / "checkpoints"
            for path in (cp / "requests").glob("*/*.json"):
                if (cp / "responses" / path.relative_to(cp / "requests")).exists():
                    continue
                request = read_checkpoint(path)
                key = content_hash(["curve", request["request"]["namespace"], "value"])
                route = read_checkpoint(cp / "routes" / key[:2] / (key + ".json"))["value"]
                if not request["started_unix"] < cutoff or not route["sent_unix"] < cutoff:
                    raise RuntimeError("Missing request does not precede signal interruption")
                missing[str(path.relative_to(parent))] = {
                    "sha256": sha256(path), "namespace": request["request"]["namespace"], "route": route}
        if len(missing) != 24:
            raise RuntimeError("Missing set differs from the 24 audited calls")
        authorization = {"parent_root": str(parent), "parent_manifest_sha256": sha256(parent / "manifest.json"),
            "boot_unix": cutoff, "interruption_unix": cutoff,
            "interruption_kind": "slurm_SIGUSR1_after_phase_removed_external_handlers",
            "outcome": "response_unrecoverable_after_confirmed_signal_interruption",
            "operator_authorized_replacement": True,
            "authorization": "user requested diagnosis and relaunch on 2026-10-12",
            "requests": missing, "original_token_usage": None,
            "extra_completion_tokens_upper_bound": 24 * 32768,
            "previous_interruption_audit": old["recovery"]["interruption_authorization"],
            "evidence": {"allocation": allocation, "status": json.loads((parent / "status.json").read_text()),
                         "scheduler_exit_record": "unavailable; sacct has no historical rows"},
            "analysis_policy": "24 lost responses stay unknown; replacements are new attempts; retain all ancestor unknown usage"}
        units, audit = recovery.inspect_parent(parent, old, interruption_audit=authorization)
        if audit["inherited_responses"] != 15267 or audit["excluded_context_rejections"]:
            raise RuntimeError("Audited saved response counts changed")
        root.mkdir()
        for name in ("logs", "metrics", "operators/slurm_v6"):
            (root / name).mkdir(parents=True)
        for name in old["source_sha256"]:
            target = root / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / "source" / name, target)
        (root / ".venv").symlink_to((parent / ".venv").resolve(), target_is_directory=True)
        for name in set(old["runtime_sha256"]) | {"weights_receipt.json", "requirements.lock.txt"}:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / name, target)
        checkpoint = root / "source/evo_blackboard/experiments/checkpoint.py"
        checkpoint.write_text(fixed_checkpoint_source(checkpoint.read_text()))
        manifest = deepcopy(old)
        manifest["source_sha256"]["evo_blackboard/experiments/checkpoint.py"] = sha256(checkpoint)
        manifest.update(condition="a16_gemma_bf16_curve25_signal_recovery_20261012_v1",
            output_path=str(root / "runs"), previous_interrupted_study=str(parent), previous_responses_reused=15267,
            recovery={**audit, "parent_condition": old["condition"], "parent_max_model_len": old["max_model_len"],
                      "interruption_authorization": authorization})
        manifest["checkpoint"]["safety_margin_seconds"] = 7200
        manifest["scientific_registration"] = {**old["scientific_registration"],
            "condition": manifest["condition"], "signal_recovery": manifest["recovery"],
            "checkpoint_signal_fix_sha256": sha256(checkpoint)}
        atomic_json(root / "manifest.json", manifest)
        atomic_json(root / "interruption_audit.json", authorization)
        verify_files(root, manifest, full_weights=False)
        recovery.import_units(root, manifest, units)
        receipt = {"source_host": "cerberos", "artifact_root": str(root), "parent_root": str(parent),
            "manifest_sha256": sha256(root / "manifest.json"), "inherited_responses": 15267,
            "interrupted_original_attempts": 24, "inference_calls": 0,
            "remaining_real_calls": manifest["attempts"] - 15267,
            "weights_decoding_prompts_seeds_context_unchanged": True,
            "parent_snapshot_sha256": audit["checkpoint_snapshot_sha256"],
            "allocation_margin_seconds": 7200, "replacement_policy": authorization["analysis_policy"]}
        atomic_json(root / "recovery_ready.json", receipt)
        recovery.verify_ready(root, manifest)
        _, after = recovery.inspect_parent(parent, old, interruption_audit=authorization)
        if after != audit:
            raise RuntimeError("Parent changed during import")
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
