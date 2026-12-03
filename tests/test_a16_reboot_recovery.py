"""Explicit interrupted-call replacement never mutates the original study."""
import json

import pytest

from evo_blackboard.experiments.checkpoint import CheckpointError, UnknownCallOutcome, content_hash, read_checkpoint
from scripts.a16_cerberos import curve, recovery
from test_a16_recovery import parent, destination, make_session, Tokenizer
from test_a16_elastic_curve import SyntheticPool, fake_response, toy
from scripts.a16_cerberos.context import ContextGuard


def interruption(parent):
    root, manifest = parent
    units, _ = recovery.inspect_parent(root, manifest)
    unit = next(u for u in units if "/blind_grid/" in u.namespace and not u.excluded)
    intent = read_checkpoint(unit.request_path)
    cp = unit.request_path.parents[2]
    key = content_hash(["curve", unit.namespace, "value"])
    # Simulate loss in the synthetic fixture, never in live recovery.
    unit.response_path.unlink()
    (cp / "calls" / key[:2] / (key + ".json")).unlink()
    return unit, {"parent_root": str(root), "parent_manifest_sha256": recovery.sha256(root / "manifest.json"),
        "operator_authorized_replacement": True, "boot_unix": intent["started_unix"] + 1,
        "requests": {str(unit.request_path.relative_to(root)): {"sha256": recovery.sha256(unit.request_path)}}}


def test_default_remains_blocked_and_explicit_replacement_replays_only_missing(tmp_path, parent):
    lost, authorization = interruption(parent)
    old_root, old = parent
    before = {str(p.relative_to(old_root)): p.read_bytes() for p in old_root.rglob("*.json")}
    with pytest.raises(UnknownCallOutcome):
        recovery.inspect_parent(old_root, old)
    units, audit = recovery.inspect_parent(old_root, old, interruption_audit=authorization)
    assert audit["unknown_outcomes"] == 1
    assert audit["interrupted_attempts"][0]["token_usage"] is None
    assert audit["interrupted_attempts"][0]["namespace"] == lost.namespace
    root, manifest = destination(tmp_path, parent, audit)
    recovery.import_units(root, manifest, units)
    sent = []
    def invoke(job, **kwargs):
        sent.append(job.payload)
        return fake_response(job)
    with make_session(root, manifest, old["curves"][0], resume=True) as cp:
        result = curve.run_curve(cp, [toy()], old["curves"][0], SyntheticPool(cp.control), "gemma", root,
            context_guard=ContextGuard(Tokenizer(), 65536), invoke=invoke)
    assert len(sent) == 2  # One known zero-token context rejection plus the interrupted attempt.
    assert lost.identity["payload"] in sent
    assert result["calls"] == 42
    assert before == {str(p.relative_to(old_root)): p.read_bytes() for p in old_root.rglob("*.json")}


@pytest.mark.parametrize("defect", ["hash", "boot", "extra", "parent", "authorization"])
def test_mismatched_interruption_audit_blocks(parent, defect):
    lost, authorization = interruption(parent)
    root, manifest = parent
    if defect == "hash":
        next(iter(authorization["requests"].values()))["sha256"] = "wrong"
    elif defect == "boot":
        authorization["boot_unix"] = 0
    elif defect == "extra":
        authorization["requests"]["another/request.json"] = {"sha256": "wrong"}
    elif defect == "parent":
        authorization["parent_root"] = "/other"
    else:
        authorization["operator_authorized_replacement"] = False
    with pytest.raises((CheckpointError, UnknownCallOutcome)):
        recovery.inspect_parent(root, manifest, interruption_audit=authorization)


def test_signal_source_fix_is_limited_to_handler_ownership():
    from scripts.a16_cerberos.prepare_signal_recovery import fixed_checkpoint_source
    source = "            self.control.restore_handlers()\n            self._release()\n" * 2
    fixed = fixed_checkpoint_source(source)
    assert fixed.count("if self.handle_signals:") == 2
    assert fixed.replace("            if self.handle_signals:\n                ", "            ") == source
    with pytest.raises(RuntimeError):
        fixed_checkpoint_source(fixed)


def test_recovery_preserves_ancestor_origin(tmp_path, parent):
    root, manifest = parent
    units, audit = recovery.inspect_parent(root, manifest)
    inherited = next(u for u in units if not u.excluded)
    ancestor = {"condition": "ancestor", "artifact_root": "/original"}
    cp = inherited.request_path.parents[2]
    key = content_hash(["curve", inherited.namespace, "value"])
    from evo_blackboard.experiments.checkpoint import write_checkpoint
    origin = cp / "origins" / key[:2] / (key + ".json")
    write_checkpoint(origin, {"phase": "curve", "namespace": inherited.namespace,
        "identity": content_hash(inherited.identity), "value": ancestor})
    new_root, new_manifest = destination(tmp_path, parent, audit)
    recovery.import_units(new_root, new_manifest, units)
    new_cp = new_root / "runs" / inherited.curve / "checkpoints"
    assert read_checkpoint(new_cp / "origins" / key[:2] / (key + ".json"))["value"] == ancestor
