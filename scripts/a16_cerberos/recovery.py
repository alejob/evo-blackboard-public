"""Explicit, CPU-only import of immutable responses with serving provenance."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path

from evo_blackboard.experiments.checkpoint import (
    CheckpointError, CheckpointSession, UnknownCallOutcome, atomic_bytes,
    content_hash, read_checkpoint,
)
from evo_blackboard.benchmarks.arc_agi import load_arc_tasks
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos.curve import audit_saved_calls, proposer_jobs, board_jobs
from scripts.a16_cerberos.runtime import sha256


@dataclass(frozen=True)
class ImportUnit:
    curve: str
    namespace: str
    identity: dict
    request_path: Path
    response_path: Path
    request_sha256: str
    response_sha256: str
    excluded: bool


def context_rejection(response: dict) -> bool:
    """Only an explicit pre-generation context 400 is eligible for a new call."""
    body = json.loads(response["text"])
    error = body.get("error", {})
    message = str(error.get("message", "")).lower()
    output_reservation_error = ("max_tokens" in message or
                                all(term in message for term in ("requested", "output tokens", "input tokens")))
    return (error.get("code") == 400 and error.get("type") == "BadRequestError"
            and output_reservation_error and "context" in message
            and response["completion_tokens"] == 0
            and not (body.get("usage") or {}).get("completion_tokens", 0)
            and not (response.get("provider_token_usage") or {}).get("completion_tokens", 0)
            and not body.get("choices"))


def tasks_for(root: Path, spec: dict) -> list:
    by = {t.problem_id: t for t in load_arc_tasks("evaluation", data_root=root / "source" / spec["data_root"])}
    ids = json.loads((root / "source" / spec["split"]).read_text())["evolution_pool"]
    tasks = [by[pid] for pid in ids]
    if {t.problem_id: content_hash(t.model_dump()) for t in tasks} != spec["task_fingerprints"]:
        raise CheckpointError("registered task content changed")
    return tasks


@contextmanager
def parent_locks(root: Path, manifest: dict):
    """Audit/import cannot race a resumed parent writer; never enter its session."""
    with ExitStack() as stack:
        paths = [root / "controller.lock"]
        paths += [root / "runs" / s["name"] / "checkpoints" / "writer.lock" for s in manifest["curves"]]
        for path in paths:
            if path.exists():
                handle = stack.enter_context(path.open("r"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    raise CheckpointError("parent study has an active writer; recovery refused") from None
        yield


def inspect_parent(root: Path, manifest: dict, *, interruption_audit: dict | None = None) -> tuple[list[ImportUnit], dict]:
    """Validate the complete snapshot before creating any destination checkpoint."""
    units = []
    snapshot = []
    interrupted = []
    authorized = {}
    if interruption_audit is not None:
        if (not interruption_audit.get("operator_authorized_replacement")
                or interruption_audit.get("parent_root") != str(root)
                or interruption_audit.get("parent_manifest_sha256") != sha256(root / "manifest.json")):
            raise CheckpointError("interruption authorization does not match this parent")
        authorized = interruption_audit["requests"]
    for spec in manifest["curves"]:
        cp = root / "runs" / spec["name"] / "checkpoints"
        if not cp.exists():
            continue
        expected = {"fingerprint": content_hash({"registration": manifest["scientific_registration"], "curve": spec}),
                    "seed": spec["seed"], "format": "durable_v1"}
        if read_checkpoint(cp / "identity.json") != expected:
            raise CheckpointError("parent study identity changed")
        for path in sorted(cp.rglob("*.json")):
            read_checkpoint(path)
            snapshot.append([str(path.relative_to(root)), sha256(path)])
        requests = {}
        for path in sorted((cp / "requests").glob("*/*.json")):
            intent = read_checkpoint(path)
            identity = intent["request"]
            ns = identity["namespace"]
            key = content_hash(["curve", ns, "completion"])
            relative = Path(key[:2]) / (key + ".json")
            if path.relative_to(cp / "requests") != relative or intent["request_hash"] != content_hash(identity):
                raise CheckpointError("parent request hash/path changed")
            response_path = cp / "responses" / relative
            if not response_path.exists():
                receipt = authorized.get(str(path.relative_to(root)))
                if (receipt is None or receipt["sha256"] != sha256(path)
                        or not intent["started_unix"] < interruption_audit["boot_unix"]):
                    raise UnknownCallOutcome(f"parent request has no durable response: {ns}")
                value_key = content_hash(["curve", ns, "value"])
                if (cp / "calls" / value_key[:2] / (value_key + ".json")).exists():
                    raise CheckpointError("interrupted request already has a scored response")
                requests[relative] = identity
                interrupted.append({"curve": spec["name"], "namespace": ns,
                    "request_path": str(path.relative_to(root)), "request_sha256": sha256(path),
                    "outcome": interruption_audit.get("outcome", "response_unrecoverable_after_confirmed_reboot"),
                    "token_usage": None, "replacement_is_new_attempt": True})
                continue
            saved = read_checkpoint(response_path)
            if saved["request_hash"] != intent["request_hash"]:
                raise CheckpointError("parent response belongs to a different request")
            row_key = content_hash(["curve", ns, "value"])
            for kind in ("calls", "routes"):
                row_path = cp / kind / row_key[:2] / (row_key + ".json")
                if row_path.exists():
                    row = read_checkpoint(row_path)
                    if row["identity"] != content_hash(identity) or row["namespace"] != ns or row["phase"] != "curve":
                        raise CheckpointError("parent scored call/route identity changed")
            excluded = context_rejection(saved["response"])
            if json.loads(saved["response"]["text"]).get("error") and not excluded:
                raise CheckpointError("non-context provider error requires explicit audit")
            requests[relative] = identity
            units.append(ImportUnit(spec["name"], ns, identity, path, response_path,
                                    sha256(path), sha256(response_path), excluded))
        for path in (cp / "responses").glob("*/*.json"):
            if path.relative_to(cp / "responses") not in requests:
                raise CheckpointError("parent response has no request")
        by_namespace = {identity["namespace"]: identity for identity in requests.values()}
        for kind in ("calls", "routes"):
            for path in (cp / kind).glob("*/*.json"):
                value = read_checkpoint(path)
                identity = by_namespace.get(value["namespace"])
                if identity is None or value["identity"] != content_hash(identity):
                    raise CheckpointError("parent scored call/route has no matching request")
        # Reconstruct the frozen payloads using the actual persisted proposals.
        tasks = tasks_for(root, spec)
        props = proposer_jobs(tasks, source=spec["source"], agents=spec["agents"], reps=spec["reps"], seed=spec["seed"])
        known = {j.namespace: j for j in props}
        rows = {}
        for path in (cp / "calls").glob("*/*.json"):
            envelope = read_checkpoint(path)
            row = envelope["value"]
            if row["phase"] == "propose":
                rows[(row["problem_id"], row["rep"], row["slot"])] = row
        if len(rows) == len(props):
            known.update({j.namespace: j for j in board_jobs(tasks, rows, source=spec["source"],
                         agents=spec["agents"], reps=spec["reps"], seed=spec["seed"])})
        for identity in requests.values():
            job = known.get(identity["namespace"])
            if job is None or job.identity(manifest["served_model"]) != identity:
                raise CheckpointError("saved payload differs from the frozen job/prompt/seed")
    excluded = [u for u in units if u.excluded]
    if {x["request_path"] for x in interrupted} != set(authorized):
        raise CheckpointError("interruption receipt does not match the entire missing outcome set")
    report = {"source_host": "cerberos", "parent_root": str(root),
              "parent_manifest_sha256": sha256(root / "manifest.json"),
              "checkpoint_snapshot_sha256": content_hash(snapshot), "responses_audited": len(units),
              "inherited_responses": len(units) - len(excluded), "excluded_context_rejections": len(excluded),
              "unknown_outcomes": len(interrupted), "interrupted_attempts": interrupted,
              "excluded": [{"curve": u.curve, "namespace": u.namespace,
                            "response_path": str(u.response_path), "response_sha256": u.response_sha256} for u in excluded]}
    return units, report


def import_units(root: Path, manifest: dict, units: list[ImportUnit], *, after_pair=None) -> None:
    """Idempotent import can repair its own interrupted copies before execution."""
    parent = manifest["recovery"]
    origin = {"condition": parent["parent_condition"], "max_model_len": parent["parent_max_model_len"],
              "manifest_sha256": parent["parent_manifest_sha256"], "artifact_root": parent["parent_root"]}
    for spec in manifest["curves"]:
        cp = root / "runs" / spec["name"] / "checkpoints"
        selected = [u for u in units if u.curve == spec["name"] and not u.excluded]
        fingerprint = content_hash({"registration": manifest["scientific_registration"], "curve": spec})
        with CheckpointSession(cp, fingerprint=fingerprint, phase="curve", seed=spec["seed"],
                              config=CheckpointConfig(**manifest["checkpoint"]),
                              resume=(cp / "curve_progress.json").exists(), handle_signals=False) as session:
            for unit in selected:
                # Persist provenance first, then both original envelopes byte for byte.
                key = content_hash(["curve", unit.namespace, "value"])
                old_cp = unit.request_path.parents[2]
                old_origin = old_cp / "origins" / key[:2] / (key + ".json")
                retained_origin = read_checkpoint(old_origin)["value"] if old_origin.exists() else origin
                session.save_value(unit.namespace, "origins", retained_origin, identity=unit.identity)
                for kind, source, digest in (("requests", unit.request_path, unit.request_sha256),
                                            ("responses", unit.response_path, unit.response_sha256)):
                    if sha256(source) != digest:
                        raise CheckpointError("parent changed after audit")
                    target = cp / kind / source.relative_to(source.parent.parent)
                    if target.exists():
                        if sha256(target) != digest:
                            raise CheckpointError("conflicting recovery copy")
                    else:
                        atomic_bytes(target, source.read_bytes())
                if after_pair:
                    after_pair(unit)
                # Preserve historical scoring and attach origin; missing scores are replayed later.
                for kind in ("calls", "routes"):
                    source = old_cp / kind / key[:2] / (key + ".json")
                    if source.exists():
                        value = read_checkpoint(source)["value"]
                        if kind == "calls":
                            value = {**value, "serving_origin": value.get("serving_origin", retained_origin)}
                        session.save_value(unit.namespace, kind, value, identity=unit.identity)
            audit_saved_calls(session)
            session.save_progress(stage="recovery_prepared", inherited_responses=len(selected))


def verify_ready(root: Path, manifest: dict) -> None:
    ready = json.loads((root / "recovery_ready.json").read_text())
    if ready["manifest_sha256"] != sha256(root / "manifest.json") or ready["inference_calls"] != 0:
        raise CheckpointError("recovery preparation receipt changed")
    # Read-only, all curves: an unknown/corrupt later outcome blocks before GPU startup.
    with parent_locks(root, manifest):
        for spec in manifest["curves"]:
            cp = root / "runs" / spec["name"] / "checkpoints"
            expected = {"fingerprint": content_hash({"registration": manifest["scientific_registration"], "curve": spec}),
                        "seed": spec["seed"], "format": "durable_v1"}
            if read_checkpoint(cp / "identity.json") != expected:
                raise CheckpointError("recovery identity changed")
            for path in cp.rglob("*.json"):
                read_checkpoint(path)
            for path in (cp / "requests").glob("*/*.json"):
                response_path = cp / "responses" / path.relative_to(cp / "requests")
                if not response_path.exists():
                    raise UnknownCallOutcome("recovery request has no durable response")
                intent, saved = read_checkpoint(path), read_checkpoint(response_path)
                if intent["request_hash"] != content_hash(intent["request"]) or saved["request_hash"] != intent["request_hash"]:
                    raise CheckpointError("recovery request/response mismatch")
            for path in (cp / "responses").glob("*/*.json"):
                if not (cp / "requests" / path.relative_to(cp / "responses")).exists():
                    raise CheckpointError("recovery response has no request")
