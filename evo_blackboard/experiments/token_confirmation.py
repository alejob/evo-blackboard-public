"""Offline plan/freeze and explicitly executed, token-budgeted ARC confirmation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import re
import socket
import tomllib
from typing import Any

import pydantic

from evo_blackboard.agents.board_rules_client import BoardClient, SingleAttemptOpenRouter
from evo_blackboard.analysis.token_confirmation import render_markdown, summarize
from evo_blackboard.benchmarks.arc_agi import parse_arc_response
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointError, CheckpointSession, PauseRequested, atomic_bytes, atomic_json, content_hash,
    durable_directory, fsync_directory, read_checkpoint, write_checkpoint,
)
from evo_blackboard.genomes.board_rules_study import PublicBoardProblem
from evo_blackboard.genomes.contracts import EvidenceStatus
from evo_blackboard.genomes.token_confirmation import ConfirmationConfig, ConfirmationSplit
from evo_blackboard.orchestration.board_rules import BudgetError, StudyLedger
from evo_blackboard.orchestration.token_confirmation import derived_seed, prompt_bundle, run_episode, trial_reservation


def load_config(path: Path) -> ConfirmationConfig:
    return ConfirmationConfig.model_validate(tomllib.loads(path.read_text()))


def historical_exposure(root: Path) -> tuple[set[str], dict[str, str]]:
    """Conservative local inventory, including split selection/calibration artifacts.

    A bare eight-hex-digit token may over-exclude. It must never certify the
    absence of exposures on other machines: those belong in the split manifest.
    """
    paths = set()
    for folder in (root / "docs", root / "runs", root / "scripts"):
        if folder.exists():
            paths.update(p for p in folder.rglob("*") if p.suffix in {".json", ".jsonl"})
    paths.update((root / "evo_blackboard/configs").rglob("*split*.json"))
    families: set[str] = set()
    hashes = {}
    for path in sorted(paths):
        # New manifests must live outside the historical inventory directories.
        if "token_confirmation" in path.parts:
            continue
        data = path.read_bytes()
        families.update(m.decode() for m in re.findall(rb'"([0-9a-f]{8})(?:_[0-9]+)?"', data))
        hashes[str(path.relative_to(root))] = hashlib.sha256(data).hexdigest()
    return families, hashes


def read_public(root: Path, config: ConfirmationConfig, names: list[str]) -> dict[str, PublicBoardProblem]:
    problems = {}
    for name in names:
        family, index = name.rsplit("_", 1)
        payload = json.loads((root / config.data_root / config.dataset_split / (family + ".json")).read_text())
        examples = [{"input": p["input"], "output": p["output"]} for p in payload["train"]]
        test_input = payload["test"][int(index)]["input"]
        if not examples:
            raise ValueError("ARC demonstrations are required")
        # Validate raw JSON before typed construction can coerce bools/floats.
        for grid in [test_input, *(g for pair in examples for g in pair.values())]:
            if parse_arc_response(json.dumps({"output": grid}))[2]:
                raise ValueError("invalid public ARC grid")
        problems[name] = PublicBoardProblem(problem_id=name, examples=examples, input=test_input)
    return problems


def plan(config: ConfirmationConfig, split: ConfirmationSplit) -> dict[str, Any]:
    planned = len(split.held_out) * config.replicates * 4 * sum(config.budgets)
    return {"condition_id": config.condition_id, "protocol": config.protocol, "execution": "not started",
        "arms": ["voting", "blackboard", "no_peer", "solo"], "held_out_instances": len(split.held_out),
        "replicates": config.replicates, "budgets": config.budgets, "primary_budget": config.primary_budget,
        "planned_token_upper_bound": planned, "study_token_limit": config.study_token_limit,
        "configured_for_execution": config.execution_ready,
        "next_step": "offline --freeze validates public feasibility and split before any --execute",
        "matching": "equal total-token allowance; measured consumption may differ"}


def preflight(config: ConfirmationConfig, split: ConfirmationSplit, *, root: Path) -> dict[str, Any]:
    if not split.held_out:
        raise ValueError("no held-out tasks registered; choose an independent final set")
    exposed, sources = historical_exposure(root)
    exposed.update(name.rsplit("_", 1)[0] for name in split.development + split.additional_exposed)
    overlap = exposed & {name.rsplit("_", 1)[0] for name in split.held_out}
    if overlap:
        raise ValueError("held-out task families appear in prior exposure inventory: " + ", ".join(sorted(overlap)))
    public = read_public(root, config, split.held_out)
    hashes = {name: content_hash(p.model_dump(exclude={"problem_id"})) for name, p in public.items()}
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("duplicate public held-out content")
    # Detect renamed copies of locally available previously used tasks.
    dataset = root / config.data_root / config.dataset_split
    excluded_hashes = set()
    missing = []
    for family in sorted(exposed):
        path = dataset / (family + ".json")
        if not path.exists():
            missing.append(family)
            continue
        payload = json.loads(path.read_text())
        for i in range(len(payload["test"])):
            p = read_public(root, config, [f"{family}_{i:02d}"])[f"{family}_{i:02d}"]
            excluded_hashes.add(content_hash(p.model_dump(exclude={"problem_id"})))
    if excluded_hashes & set(hashes.values()):
        raise ValueError("public held-out content duplicates an exposed task")
    reservations = {name: {arm: trial_reservation(p, arm, config, seed=config.seed).model_dump()
        for arm in ("voting", "blackboard", "no_peer", "solo")} for name, p in public.items()}
    minimum = max(bound["total"] for arms in reservations.values() for bound in arms.values())
    errors = []
    if config.budgets[0] < minimum:
        errors.append(f"smallest budget must admit every complete group: requires {minimum}")
    if plan(config, split)["planned_token_upper_bound"] > config.study_token_limit:
        errors.append("study token limit cannot cover all predeclared episode allowances")
    return {"feasible": not errors, "errors": errors, "minimum_allowance": minimum,
        "reservations": reservations, "public_input_hashes": hashes, "exposure_sources": sources,
        "exposed_task_families": sorted(exposed), "unavailable_exposed_files": missing,
        "exposure_limit": "local inventory plus declared external exposures; does not establish absence of model pretraining contamination"}


def scientific_identity(config: ConfirmationConfig, split: ConfirmationSplit, report: dict[str, Any],
                        *, root: Path) -> dict[str, Any]:
    package = Path(__file__).resolve().parents[1]
    sources = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(package.rglob("*.py")) if "tests" not in p.parts}
    datasets = {name: hashlib.sha256((root / config.data_root / config.dataset_split /
        (name.rsplit("_", 1)[0] + ".json")).read_bytes()).hexdigest() for name in split.held_out}
    return {"config": config.model_dump(exclude={"checkpoint"}), "split": split.model_dump(),
        "preflight": report, "dataset_file_hashes": datasets, "sources": sources, "prompt": prompt_bundle(),
        "python": platform.python_version(), "pydantic": pydantic.__version__}


def freeze(config: ConfirmationConfig, *, root: Path) -> Path:
    if not config.execution_ready:
        raise ValueError("example condition is not ready: choose provider, budgets and independent held-out tasks")
    split = ConfirmationSplit.model_validate(json.loads((root / config.split_path).read_text()))
    report = preflight(config, split, root=root)
    if not report["feasible"]:
        raise BudgetError("preflight failed: " + "; ".join(report["errors"]))
    identity = scientific_identity(config, split, report, root=root)
    # Only check that the deterministic oracle can score this frozen dataset.
    # Values never enter public inputs, admission, prompts or selection.
    for name in split.held_out:
        family, index = name.rsplit("_", 1)
        payload = json.loads((root / config.data_root / config.dataset_split / (family + ".json")).read_text())
        if parse_arc_response(json.dumps({"output": payload["test"][int(index)]["output"]}))[2]:
            raise ValueError("invalid final label in dataset")
    output = (root / config.output_dir).resolve()
    if output.is_relative_to(root.resolve()):
        raise ValueError("full study artifacts must use persistent storage outside the repository")
    # Freeze is create-only: reruns never replace a registration or study.
    if output.exists():
        raise FileExistsError("condition output exists; never overwrite a registration")
    durable_directory(output.parent)
    output.mkdir()
    fsync_directory(output.parent)
    value = {"fingerprint": content_hash(identity), "identity": identity,
        "source_host": socket.gethostname(), "complete_artifact_path": str(output), "plan": plan(config, split)}
    write_checkpoint(output / "registration.json", value)
    return output / "registration.json"


def publish(path: Path, value: Any) -> None:
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise CheckpointError("published artifact differs from durable data")
    else:
        atomic_json(path, value)


def execute(config: ConfirmationConfig, *, root: Path, resume: bool = False,
            client: BoardClient | None = None, control: AllocationControl | None = None) -> Path:
    if not config.execution_ready:
        raise ValueError("condition not ready for execution")
    output = (root / config.output_dir).resolve()
    registration = read_checkpoint(output / "registration.json")
    split = ConfirmationSplit.model_validate(json.loads((root / config.split_path).read_text()))
    identity = scientific_identity(config, split, preflight(config, split, root=root), root=root)
    if (content_hash(identity) != registration["fingerprint"] or registration["identity"] != identity
            or registration["complete_artifact_path"] != str(output)):
        raise CheckpointError("frozen condition, code, dataset or exposure inventory changed")
    public = read_public(root, config, split.held_out)
    checkpoints = output / "checkpoints"
    if resume and not (checkpoints / "identity.json").is_file():
        raise CheckpointError("original checkpoint required for resume; cannot reset scientific state")
    if not resume and checkpoints.exists():
        raise CheckpointError("existing study checkpoints require explicit --resume")
    with CheckpointSession(checkpoints, fingerprint=registration["fingerprint"], phase="evaluate",
            seed=config.seed, config=config.checkpoint, resume=resume, control=control) as session:
        execution_kind = "provider_run" if client is None else "injected_client_not_confirmatory"
        session.save_value("execution_kind", "runtime", {"kind": execution_kind},
                           identity={"fingerprint": session.fingerprint})
        ledger = StudyLedger(session, config.study_token_limit)
        provider = client or SingleAttemptOpenRouter(config.worker, root=root)
        rows = []
        jobs = [(b, pid, rep) for b in config.budgets for pid in split.held_out for rep in range(config.replicates)]
        random.Random(derived_seed(config.seed, "unit_order")).shuffle(jobs)
        for budget, pid, rep in jobs:
            arms = ["voting", "blackboard", "no_peer", "solo"]
            random.Random(derived_seed(config.seed, budget, pid, rep, "arm_order")).shuffle(arms)
            for arm in arms:
                namespace = f"{config.condition_id}/{budget}/{pid}/{rep}/{arm}"
                result = run_episode(public[pid], arm, budget, config,
                    seed=derived_seed(config.seed, budget, pid, rep, arm), namespace=namespace,
                    session=session, ledger=ledger, client=provider)
                # Oracle access is outside execution; no success-based stopping.
                family, index = pid.rsplit("_", 1)
                truth = json.loads((root / config.data_root / config.dataset_split /
                    (family + ".json")).read_text())["test"][int(index)]["output"]
                if parse_arc_response(json.dumps({"output": truth}))[2]:
                    raise ValueError("invalid final answer in frozen dataset")
                exact = result.output is not None and result.output == truth
                row = {**result.model_dump(mode="json", exclude={"records", "vote_record_ids", "output"}),
                    "replicate": rep, "exact": exact,
                    "evidence_status": (EvidenceStatus.VERIFIED_CERTIFIED if exact else EvidenceStatus.REJECTED).value,
                    "verifier": "exact_grid_equality_v1"}
                session.save_value(namespace, "rows", row, identity={"fingerprint": session.fingerprint, "unit": namespace})
                rows.append(row)
        rows.sort(key=lambda r: (r["allowance"], r["problem_id"], r["replicate"], r["arm"]))
        report = summarize(rows, config, expected_ids=split.held_out, seed=config.seed)
        if ledger.used != sum(r["total_tokens"] for r in rows):
            raise BudgetError("study receipts and episode totals do not reconcile")
        source_hosts = sorted({read_checkpoint(p)["source_host"]
            for p in (checkpoints / "responses").glob("*/*.json")})
        report.update(fingerprint=session.fingerprint, study_tokens=ledger.used,
            source_host=source_hosts[0], source_hosts=source_hosts, registration_host=registration["source_host"],
            complete_artifact_path=str(output),
            allocation_provenance=str(output / "checkpoints/allocations"),
            data_kind=execution_kind)
        session.save_value("report", "summaries", report, identity={"fingerprint": session.fingerprint})
        publish(output / "observations.json", rows)
        publish(output / "summary.json", report)
        markdown = render_markdown(report).encode()
        report_path = output / "report.md"
        if report_path.exists():
            if report_path.read_bytes() != markdown:
                raise CheckpointError("published Markdown report differs from durable data")
        else:
            atomic_bytes(report_path, markdown)
        session.completed = True
    return output / "summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    root = Path(__file__).resolve().parents[2]
    config = load_config(args.config)
    if args.execute:
        try:
            print(execute(config, root=root, resume=args.resume))
        except PauseRequested:
            print("Durable pause. Resume the same config/output with --execute --resume.")
            raise SystemExit(75) from None
    elif args.freeze:
        print(freeze(config, root=root))
    else:
        split = ConfirmationSplit.model_validate(json.loads((root / config.split_path).read_text()))
        report = preflight(config, split, root=root) if args.preflight else plan(config, split)
        print(json.dumps(report, indent=2))
        if args.preflight and not report["feasible"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
