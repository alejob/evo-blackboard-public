"""Explicit-phase cooperation study. The default CLI only prints a static plan."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import socket
import threading
import tomllib
from pathlib import Path
from statistics import mean
from typing import Any, Callable

import pydantic

from evo_blackboard.agents.local_model import CompletionClient, CompletionResponse, OllamaClient, OpenAICompatibleAPIClient
from evo_blackboard.analysis.cooperation import paired_comparison, summarize_arms
from evo_blackboard.benchmarks.cooperation import final_exact
from evo_blackboard.evolution.cooperation import BlindPopulation, initial_population, next_population, static_institution
from evo_blackboard.experiments.cooperation_data import arc_partition_ids, assert_disjoint, digest, load_partition
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointSession, CheckpointError, PauseRequested, atomic_json, atomic_bytes, durable_directory,
)
from evo_blackboard.genomes.contracts import BlackboardRecord, CandidateSolution, EvidenceStatus
from evo_blackboard.genomes.cooperation import CooperationConfig, EpisodeResult, Institution, SealedProblem
from evo_blackboard.orchestration.cooperation import JsonlTrace, prompt_template, run_episode
from evo_blackboard.metrics.cooperation import edge_recurrence


def load_config(path: Path) -> CooperationConfig:
    return CooperationConfig.model_validate(tomllib.loads(path.read_text()))


def study_plan(config: CooperationConfig) -> dict[str, Any]:
    """No credentials, directories, benchmark contents, or provider calls."""
    d, s = config.dataset, config.search
    levels = len(d.graph_node_counts) if config.family == "graph_coloring" else 1
    calibration = levels * d.calibration_count * d.calibration_attempts
    evolution = s.replicates * 4 * s.generations * s.population * s.tasks_per_generation
    validation = s.replicates * (5 * s.population + 6) * d.validation_count
    # Solo, two independent aggregators, six topologies, four evolved arms,
    # one generation-zero representative, and the full-genome channel ablation.
    final = s.replicates * 15 * d.final_count
    transfer = final if config.family == "graph_coloring" else 0
    return {"protocol": config.protocol, "condition_id": config.condition_id,
        "execution": "not started; --execute and an explicit --phase are required",
        "provider": config.worker.backend, "model": config.worker.model_tag,
        "effort": config.worker.reasoning_effort, "output_dir": config.output_dir,
        "token_allowance_per_episode": config.token_budget,
        "checkpoint": config.checkpoint.model_dump(),
        "resume": "add --resume to the same explicit execution command",
        "episode_upper_bounds": {"calibration_single_calls": calibration, "evolution": evolution,
            "validation": validation, "final": final, "transfer": transfer},
        "total_token_upper_bound": (calibration + evolution + validation + final + transfer) * config.token_budget,
        "arc_split": "disjoint task groups from official training only" if config.family == "arc_agi_1" else None,
        "phases": ["calibrate", "evolve", "evaluate"],
        "template_hash": digest(prompt_template(config.family, config.protocol))}


def _fingerprint(config: CooperationConfig) -> str:
    package = Path(__file__).resolve().parents[1]
    sources = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(package.rglob("*.py"))}
    return digest({"config": config.model_dump(exclude={"checkpoint"}), "sources": sources,
                   "prompt": prompt_template(config.family, config.protocol), "python": platform.python_version(),
                   "pydantic": pydantic.__version__})


def _write_json(path: Path, payload: Any, *, resume: bool = False) -> None:
    """Exclusive, atomic publication; never overwrite an existing artifact."""
    if resume and path.exists():
        if digest(_read_json(path)) != digest(payload):
            raise CheckpointError(f"refusing to change published result: {path}")
        return
    atomic_json(path, payload)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _make_live_client(config: CooperationConfig, root: Path) -> CompletionClient:
    """Reached only by explicit execution, after manifest and phase validation."""
    worker = config.worker
    if worker.backend == "ollama":
        return OllamaClient(endpoint=worker.endpoint, timeout=worker.timeout)
    # Read the repository-root .env without logging values or persisting it.
    loaded_key = False
    for raw in (root / ".env").read_text().splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == "OPENROUTER_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ["OPENROUTER_API_KEY"] = value
            loaded_key = True
    if not loaded_key or not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("repository .env does not supply an OpenRouter credential")
    return OpenAICompatibleAPIClient(endpoint=worker.endpoint, timeout=worker.timeout,
                                     api_key_env="OPENROUTER_API_KEY")


def _score_committed(problem: SealedProblem, result: EpisodeResult, *, seed: int,
                     checkpoint: CheckpointSession | None = None) -> bool:
    exact = final_exact(problem, result.output, seed=seed)
    path = Path(result.trace_path)
    if checkpoint is not None:
        checkpoint.repair_jsonl_tail(path)
    last = None
    with path.open() as handle:
        count = 0
        for line in handle:
            count += 1
            last = json.loads(line)
    if last is not None and last["event"] == "external_final_verification":
        if (last["exact"] != exact or last["seed"] != seed
                or digest(last["verifier_input"]) != digest(problem.model_dump())):
            raise CheckpointError("saved final verification disagrees with the sealed problem")
        return exact
    trace = JsonlTrace(path, count)
    certificate = None
    candidate = None
    if exact:
        # This standalone certificate depends only on the external check of
        # the complete output. Search parents remain descriptive lineage.
        certificate = BlackboardRecord(record_id="final_certificate", creator_node_id="external_verifier",
            artifact_type="independently_checked_answer", content={"output": result.output},
            evidence_status=EvidenceStatus.VERIFIED_CERTIFIED, timestamp=float(result.calls + 1),
            parent_ids=[result.selected_record_id] if result.selected_record_id else [], dependencies=[],
            problem_id=problem.public.problem_id, problem_family=problem.public.family)
        candidate = CandidateSolution(solution_id="final_solution", problem_id=problem.public.problem_id,
            final_output={"output": result.output}, provenance_records=[certificate.record_id])
    trace.append("external_final_verification", exact=exact, seed=seed,
        sealed_source_fingerprint=problem.source_fingerprint,
        verifier_input=problem.model_dump(),
        transitions=(["DRAFT", "FORMAT_VALID", "VERIFIED_CERTIFIED"] if exact else []),
        certificate=certificate.model_dump(mode="json") if certificate else None,
        candidate=candidate.model_dump() if candidate else None)
    return exact


def _episode_row(
    config: CooperationConfig, problem: SealedProblem, institution: Institution, *,
    client: CompletionClient, seed: int, directory: Path, label: str, replicate: int,
    mode: str = "cooperative", single_call: bool = False,
    checkpoint: CheckpointSession | None = None,
) -> dict[str, Any]:
    key = digest([label, replicate, problem.public.problem_id, seed]).split(":")[1][:24]
    identity = {"key": key, "source_fingerprint": problem.source_fingerprint,
        "institution": institution.model_dump(), "mode": mode, "single_call": single_call,
        "public_problem": problem.public.model_dump(), "token_budget": config.token_budget}
    if checkpoint is not None:
        checkpoint.control.check()
        row = checkpoint.load_value(key, "rows", identity=identity)
        if row is not None:
            _check_row_trace(row)
            return row
        checkpoint.save_progress(active_unit=key, arm=label, replicate=replicate,
                                 problem_id=problem.public.problem_id)
    result = run_episode(problem.public, institution, config, client=client, seed=seed,
        trace_path=directory / "traces" / f"{key}.jsonl", mode=mode, single_call=single_call,
        checkpoint=checkpoint, checkpoint_key=key,
        prepare_client=client.prepare if isinstance(client, _DeferredClient) else None)
    exact = _score_committed(problem, result, seed=seed, checkpoint=checkpoint)
    row = {**result.model_dump(), "tokens": result.tokens, "exact": exact, "certified": exact,
        "arm": label, "replicate": replicate, "seed": seed,
        "source_fingerprint": problem.source_fingerprint, "institution": institution.model_dump()}
    if checkpoint is not None:
        row["trace_checksum"] = hashlib.sha256(Path(result.trace_path).read_bytes()).hexdigest()
    if not result.calls:
        raise RuntimeError("no affordable call: revise the budget in a new condition")
    if checkpoint is not None:
        checkpoint.save_value(key, "rows", row, identity=identity)
    else:
        with (directory / "episodes.jsonl").open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def _check_row_trace(row: dict[str, Any]) -> None:
    trace_file = Path(row["trace_path"])
    if not trace_file.is_file():
        raise CheckpointError("completed unit trace is missing")
    if hashlib.sha256(trace_file.read_bytes()).hexdigest() != row["trace_checksum"]:
        raise CheckpointError("completed unit trace changed")


def calibration_decision(config: CooperationConfig, rows: list[dict[str, Any]]) -> dict[str, Any]:
    cells = []
    for level in sorted({r["level"] for r in rows}):
        subset = [r for r in rows if r["level"] == level]
        by_task = {task: [r["exact"] for r in subset if r["problem_id"] == task]
                   for task in sorted({r["problem_id"] for r in subset})}
        expected = config.dataset.calibration_attempts
        if len(by_task) != config.dataset.calibration_count or any(len(v) != expected for v in by_task.values()):
            raise ValueError("incomplete calibration; no window can be selected")
        calls = sum(r["calls"] for r in subset)
        rate = mean(r["exact"] for r in subset)
        failure = sum(r["invalid_calls"] for r in subset) / calls if calls else 1.0
        window_tasks = sum(0 < mean(v) < 1 for v in by_task.values())
        covered_tasks = (sum(any(v) for v in by_task.values()),
                         sum(not all(v) for v in by_task.values()))
        variation = (all(covered_tasks) if config.protocol in {"cooperation_v1.1.0", "cooperation_v1.2.0"}
                     else window_tasks >= 2)
        cells.append({"level": level, "solo_exact": rate, "invalid_rate": failure,
            "window_tasks": window_tasks,
            "eligible": (config.window_low <= rate <= config.window_high
                         and variation and failure <= config.parse_error_limit)})
    eligible = [cell for cell in cells if cell["eligible"]]
    selected = min(eligible, key=lambda cell: (abs(cell["solo_exact"] - 0.35), cell["level"])) if eligible else None
    return {"cells": cells, "selected_level": selected["level"] if selected else None,
            "passed": selected is not None, "rule": ("closest aggregate solo rate to 0.35, observed successes and failures across tasks"
            if config.protocol in {"cooperation_v1.1.0", "cooperation_v1.2.0"} else
            "closest aggregate solo rate to 0.35, at least two variable tasks")}


def _calibrate(config: CooperationConfig, *, client: CompletionClient, root: Path,
               directory: Path, manifest: dict, checkpoint: CheckpointSession | None = None) -> dict:
    levels = config.dataset.graph_node_counts if config.family == "graph_coloring" else [0]
    rows = []
    problem_manifests = []
    for level in levels:
        problems = load_partition(config, "calibration", root=root,
            graph_nodes=level if level else None, arc_ids=manifest.get("arc_partitions"))
        problem_manifests.extend({"id": p.public.problem_id, "fingerprint": p.source_fingerprint} for p in problems)
        for problem in problems:
            for attempt in range(config.dataset.calibration_attempts):
                seed = _seed(config.seed, "calibration", problem.public.problem_id, attempt)
                row = _episode_row(config, problem, static_institution("solo", workers=1, seed=seed),
                    client=client, seed=seed, directory=directory, label=f"calibration_{level}",
                    replicate=attempt, mode="independent", single_call=True, checkpoint=checkpoint)
                rows.append({**row, "level": level})
    return {**calibration_decision(config, rows), "problems": problem_manifests}


def _seed(*values: Any) -> int:
    return int(digest(values).split(":")[1][:8], 16) % (2**31)


def _quality(rows: list[dict]) -> tuple[float, float, float]:
    """External selection sees accuracy, public progress, then resource cost."""
    progress = [r["metrics"]["best_public_score"] for r in rows]
    return mean(r["exact"] for r in rows), mean(progress), -mean(r["tokens"] for r in rows)


def _guard_rows(config: CooperationConfig, rows: list[dict]) -> None:
    for arm in sorted({r["arm"] for r in rows}):
        sample = [r for r in rows if r["arm"] == arm]
        calls = sum(r["calls"] for r in sample)
        invalid = sum(r["invalid_calls"] for r in sample)
        if not calls or invalid / calls > config.parse_error_limit:
            rate = f"{invalid / calls:.4%}" if calls else "undefined (no calls)"
            raise RuntimeError(
                f"parse/protocol guard failed for arm={arm}: {invalid}/{calls} invalid calls "
                f"({rate}), limit={config.parse_error_limit:.2%}; "
                "retained results are diagnostic, not confirmatory")


def _evolve(config: CooperationConfig, *, client: CompletionClient, root: Path,
            directory: Path, manifest: dict, calibration: dict, checkpoint: CheckpointSession | None = None) -> dict:
    level = calibration["selected_level"]
    kwargs = {"root": root, "graph_nodes": level if level else None, "arc_ids": manifest.get("arc_partitions")}
    development = load_partition(config, "evolution", **kwargs)
    validation = load_partition(config, "validation", **kwargs)
    calibration_problems = load_partition(config, "calibration", **kwargs)
    assert_disjoint([calibration_problems, development, validation])
    s = config.search
    frozen: dict[str, Any] = {}
    static_names = ["ring", "star", "chain", "hierarchy", "fully_connected", "random_sparse"]
    scopes = {"topology": "topology", "topology_schedule": "topology_schedule",
              "full": "full", "random_parents": "full"}
    history: list[dict] = []
    for replicate in range(s.replicates):
        base = _seed(config.seed, "evolution", replicate)
        initial = initial_population(workers=config.workers, population=s.population, seed=base)
        populations = {arm: list(initial) for arm in scopes}
        for generation in range(s.generations):
            indexes = random.Random(_seed(base, generation, "tasks")).sample(range(len(development)), s.tasks_per_generation)
            samples: dict[str, list[list[dict]]] = {arm: [[] for _ in range(s.population)] for arm in scopes}
            # Interleave arms on the same task, with balanced deterministic order.
            jobs = [(arm, individual, index) for arm in scopes for individual in range(s.population) for index in indexes]
            random.Random(_seed(base, generation, "order")).shuffle(jobs)
            generation_rows = []
            for arm, individual, index in jobs:
                seed = _seed(base, generation, index, individual)
                row = _episode_row(config, development[index], populations[arm][individual], client=client,
                    seed=seed, directory=directory, label=f"{arm}_g{generation}_i{individual}", replicate=replicate,
                    checkpoint=checkpoint)
                samples[arm][individual].append(row)
                generation_rows.append({**row, "arm": arm})
            _guard_rows(config, generation_rows)
            for arm, scope in scopes.items():
                qualities = [_quality(rows) for rows in samples[arm]]
                order = sorted(range(s.population), key=lambda i: qualities[i], reverse=True)
                ranks = [order.index(i) for i in range(s.population)]
                blind = BlindPopulation(genomes=populations[arm], ranks=ranks)
                next_genomes = (next_population(blind, seed=_seed(base, generation, "constructor"),
                    survivors=s.survivors, scope=scope, random_parents=arm == "random_parents")
                    if generation + 1 < s.generations else populations[arm])
                record = {"replicate": replicate, "generation": generation, "arm": arm,
                    "constructor_input": blind.model_dump(), "quality": qualities,
                    "next_genomes": [g.model_dump() for g in next_genomes]}
                history.append(record)
                _write_json(directory / f"generation_r{replicate}_{arm}_g{generation}.json", record,
                            resume=bool(checkpoint and checkpoint.resume))
                populations[arm] = next_genomes
        # Final-generation nominees are selected on a disjoint validation set.
        # No final-set scores are available to this selection step.
        nominees: dict[str, Institution] = {}
        for arm in scopes:
            for individual, genome in enumerate(populations[arm]):
                nominees[f"{arm}_{individual}"] = genome
        for name in static_names:
            nominees[f"static_{name}"] = static_institution(name, workers=config.workers, seed=base)
        for individual, genome in enumerate(initial):
            nominees[f"generation_zero_{individual}"] = genome
        scores: dict[str, list[dict]] = {name: [] for name in nominees}
        jobs = [(name, index) for name in nominees for index in range(len(validation))]
        random.Random(_seed(base, "validation_order")).shuffle(jobs)
        for name, index in jobs:
            row = _episode_row(config, validation[index], nominees[name], client=client,
                seed=_seed(base, "validation", index), directory=directory,
                label=f"validation_{name}", replicate=replicate, checkpoint=checkpoint)
            scores[name].append(row)
        _guard_rows(config, [r for rows in scores.values() for r in rows])
        champions = {arm: max((f"{arm}_{i}" for i in range(s.population)), key=lambda name: _quality(scores[name]))
                     for arm in scopes}
        champions["best_static"] = max((f"static_{name}" for name in static_names), key=lambda name: _quality(scores[name]))
        initial_winner = max((f"generation_zero_{i}" for i in range(s.population)), key=lambda name: _quality(scores[name]))
        frozen[str(replicate)] = {"genomes": {arm: nominees[name].model_dump() for arm, name in champions.items()},
            "champion_nominee_ids": {**champions, "generation_zero": initial_winner},
            "generation_zero": nominees[initial_winner].model_dump(),
            "static_genomes": {name: nominees[f"static_{name}"].model_dump() for name in static_names}}
    return {"calibration_level": level, "replicates": frozen,
        "development_fingerprints": [p.source_fingerprint for p in development],
        "validation_fingerprints": [p.source_fingerprint for p in validation],
        "history": history, "final_set_opened": False}


def _evaluate(config: CooperationConfig, *, client: CompletionClient, root: Path,
              directory: Path, manifest: dict, freeze: dict, checkpoint: CheckpointSession | None = None) -> dict:
    all_rows = []
    comparisons = {}
    partitions = ["final", "transfer"] if config.family == "graph_coloring" else ["final"]
    previous_fingerprints = set(freeze["development_fingerprints"] + freeze["validation_fingerprints"])
    calibration = _read_json(directory.parent / "calibrate" / "summary.json")
    previous_fingerprints.update(p["fingerprint"] for p in calibration["problems"])
    for partition in partitions:
        level = config.dataset.graph_transfer_nodes if partition == "transfer" else freeze["calibration_level"]
        problems = load_partition(config, partition, root=root, graph_nodes=level if level else None,
                                  arc_ids=manifest.get("arc_partitions"))
        if any(p.source_fingerprint in previous_fingerprints for p in problems):
            raise ValueError("final task content overlaps an earlier partition")
        previous_fingerprints.update(p.source_fingerprint for p in problems)
        rows = []
        for replicate in range(config.search.replicates):
            frozen = freeze["replicates"][str(replicate)]
            institutions = {arm: Institution.model_validate(g) for arm, g in frozen["genomes"].items() if arm != "best_static"}
            institutions.update({f"static_{name}": Institution.model_validate(g) for name, g in frozen["static_genomes"].items()})
            institutions["generation_zero"] = Institution.model_validate(frozen["generation_zero"])
            institutions["no_peer"] = institutions["full"]
            institutions["solo"] = static_institution("solo", workers=1, seed=config.seed)
            institutions["independent_public"] = static_institution("independent", workers=config.workers, seed=config.seed)
            institutions["majority_vote"] = Institution.model_validate({
                **institutions["independent_public"].model_dump(), "aggregation": "plurality"})
            jobs = [(arm, i) for arm in institutions for i in range(len(problems))]
            random.Random(_seed(config.seed, partition, replicate, "order")).shuffle(jobs)
            for arm, index in jobs:
                mode = ("independent" if arm in {"majority_vote", "independent_public"} else
                        "no_peer" if arm == "no_peer" else "solo" if arm == "solo" else "cooperative")
                # The no-peer intervention shares the full arm's random stream.
                seed = _seed(config.seed, partition, replicate, index)
                row = _episode_row(config, problems[index], institutions[arm], client=client,
                    seed=seed, directory=directory, label=f"{partition}_{arm}", replicate=replicate, mode=mode,
                    checkpoint=checkpoint)
                rows.append({**row, "arm": arm, "partition": partition})
            # Alias the validation-selected static arm; no extra model calls.
            name = frozen["champion_nominee_ids"]["best_static"]
            rows.extend({**r, "arm": "best_static"} for r in list(rows)
                        if r["arm"] == name and r["replicate"] == replicate)
        _guard_rows(config, rows)
        comparisons[partition] = [paired_comparison(rows, "full", control,
            seed=_seed(config.seed, partition, control, "bootstrap"),
            bootstrap_samples=config.bootstrap_samples, consumption_tolerance=config.consumption_tolerance)
            for control in ("solo", "majority_vote", "independent_public", "best_static", "no_peer",
                            "random_parents", "topology", "topology_schedule", "generation_zero")]
        all_rows.extend(rows)
    _write_json(directory / "paired_rows.json", all_rows, resume=bool(checkpoint and checkpoint.resume))
    return {"comparisons": comparisons,
        "institution_recurrence": edge_recurrence([freeze["replicates"][str(r)]["genomes"]["full"]
                                                   for r in range(config.search.replicates)]),
        "arms": {partition: summarize_arms([r for r in all_rows if r["partition"] == partition]) for partition in partitions},
        "interpretation": "Pilot evidence only; success, null effects, copying and failed gates must all be reported."}


class _DeferredClient:
    """Do not load credentials or contact a provider just to replay checkpoints."""

    def __init__(self, factory: Callable[[], CompletionClient]) -> None:
        self.factory = factory
        self.client: CompletionClient | None = None
        self.lock = threading.Lock()

    def prepare(self) -> None:
        with self.lock:
            if self.client is None:
                self.client = self.factory()

    def complete_response(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        self.prepare()
        assert self.client is not None
        return self.client.complete_response(prompt, **kwargs)


def _check_phase_summary(checkpoint: CheckpointSession, phase: str, summary: dict[str, Any]) -> None:
    stored = checkpoint.load_value("phase", "summaries", phase=phase,
        identity={"fingerprint": checkpoint.fingerprint, "phase": phase})
    if stored is None or digest(stored) != digest(summary):
        raise CheckpointError(f"published {phase} summary differs from its durable checkpoint")


def _index_summary(config: CooperationConfig, root: Path, output: Path, phase: str,
                   manifest: dict, summary: dict, *, resume: bool) -> None:
    index = root / "runs" / "cooperation" / config.condition_id / manifest["source_host"]
    durable_directory(index)
    compact = {key: value for key, value in summary.items() if key != "history"}
    _write_json(index / f"{phase}_summary.json", {"source_host": manifest["source_host"],
        "complete_artifact_path": str(output), "phase_summary_path": str(output / phase / "summary.json"),
        "checkpoint_path": str(output / "checkpoints"), "fingerprint": manifest["fingerprint"],
        "summary": compact}, resume=resume)


def execute_phase(
    config: CooperationConfig, phase: str, *, root: Path, client: CompletionClient | None = None,
    resume: bool = False, control: AllocationControl | None = None,
) -> Path:
    """Start or explicitly resume a phase under one durable study writer lock."""
    if phase not in {"calibrate", "evolve", "evaluate"}:
        raise ValueError("unknown phase")
    output = (root / config.output_dir).resolve()
    fingerprint = _fingerprint(config)
    if not output.exists():
        if resume or phase != "calibrate":
            raise FileNotFoundError("the original study output is required for resume or later phases")
        durable_directory(output)
    elif phase == "calibrate" and not resume:
        raise FileExistsError("study directory exists; use --resume for its original condition")
    if (output / "manifest.json").exists() and _read_json(output / "manifest.json")["fingerprint"] != fingerprint:
        raise ValueError("frozen code/config/prompt/provider fingerprint changed")
    with CheckpointSession(output / "checkpoints", fingerprint=fingerprint, phase=phase, seed=config.seed,
                           config=config.checkpoint, resume=resume, control=control) as checkpoint:
        manifest_path = output / "manifest.json"
        if not manifest_path.exists():
            if phase != "calibrate":
                raise FileNotFoundError("original study manifest is missing")
            arc_ids = arc_partition_ids(config, root=root) if config.family == "arc_agi_1" else None
            manifest = {"fingerprint": fingerprint, "config": config.model_dump(),
                "plan": study_plan(config), "source_host": socket.gethostname(),
                "complete_artifact_path": str(output), "arc_partitions": arc_ids,
                # Hash sealed bytes without exposing their contents to selection.
                "arc_source_hashes": ({task: hashlib.sha256((root / config.dataset.arc_data_root /
                    "training" / f"{task}.json").read_bytes()).hexdigest()
                    for ids in arc_ids.values() for task in ids} if arc_ids else {})}
            _write_json(manifest_path, manifest)
        else:
            manifest = _read_json(manifest_path)
            if manifest["fingerprint"] != fingerprint:
                raise ValueError("frozen code/config/prompt/provider fingerprint changed")
        for task, expected in manifest.get("arc_source_hashes", {}).items():
            actual = hashlib.sha256((root / config.dataset.arc_data_root / "training" / f"{task}.json").read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError("sealed ARC dataset bytes changed after registration")
        calibration = _read_json(output / "calibrate" / "summary.json") if phase != "calibrate" else None
        if calibration is not None and not calibration["passed"]:
            raise ValueError("calibration failed: no measurable window under this frozen condition")
        if calibration is not None:
            _check_phase_summary(checkpoint, "calibrate", calibration)
        freeze = _read_json(output / "evolve" / "summary.json") if phase == "evaluate" else None
        if freeze is not None:
            _check_phase_summary(checkpoint, "evolve", freeze)
        directory = output / phase
        if directory.exists() and not resume:
            raise FileExistsError("phase exists; explicit --resume is required")
        durable_directory(directory)
        summary_identity = {"fingerprint": fingerprint, "phase": phase}
        try:
            summary = checkpoint.load_value("phase", "summaries", identity=summary_identity)
            if summary is None:
                live_client = client if client is not None else _DeferredClient(lambda: _make_live_client(config, root))
                if phase == "calibrate":
                    summary = _calibrate(config, client=live_client, root=root, directory=directory,
                                         manifest=manifest, checkpoint=checkpoint)
                elif phase == "evolve":
                    summary = _evolve(config, client=live_client, root=root, directory=directory,
                                      manifest=manifest, calibration=calibration, checkpoint=checkpoint)
                else:
                    summary = _evaluate(config, client=live_client, root=root, directory=directory,
                                        manifest=manifest, freeze=freeze, checkpoint=checkpoint)
                checkpoint.save_value("phase", "summaries", summary, identity=summary_identity)
            # Unit checkpoints are authoritative during execution. Build this
            # convenience index once, with no duplicate/partial appended rows.
            rows = list(checkpoint.values("rows"))
            for row in rows:
                _check_row_trace(row)
            encoded = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
            rows_path = directory / "episodes.jsonl"
            if resume and rows_path.exists():
                if rows_path.read_bytes() != encoded:
                    raise CheckpointError("episode index differs from durable unit records")
            else:
                atomic_bytes(rows_path, encoded)
            _write_json(directory / "summary.json", summary, resume=resume)
            _index_summary(config, root, output, phase, manifest, summary, resume=resume)
            checkpoint.completed = True
        except PauseRequested as exc:
            status = {"status": "paused", "reason": str(exc), "phase": phase,
                "allocation": checkpoint.allocation, "source_host": socket.gethostname(),
                "complete_artifact_path": str(output), "checkpoint_path": str(checkpoint.root)}
            _write_json(directory / f"pause_allocation_{checkpoint.allocation:06d}.json", status)
            index = root / "runs" / "cooperation" / config.condition_id / manifest["source_host"]
            durable_directory(index)
            _write_json(index / f"{phase}_pause_{checkpoint.allocation:06d}.json", status)
            raise
        except Exception as exc:
            _write_json(directory / f"incomplete_allocation_{checkpoint.allocation:06d}.json", {
                "error_type": type(exc).__name__, "status": "incomplete; inspect retained checkpoints"})
            raise
        return directory / "summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=["calibrate", "evolve", "evaluate"])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume the same frozen phase from durable checkpoints")
    args = parser.parse_args()
    if args.resume and not args.execute:
        parser.error("--resume requires --execute and an explicit --phase")
    config = load_config(args.config)
    if not args.execute:
        print(json.dumps(study_plan(config), indent=2))
        return
    if args.phase is None:
        parser.error("--execute requires an explicit --phase")
    root = Path(__file__).resolve().parents[2]
    try:
        print(execute_phase(config, args.phase, root=root, resume=args.resume))
    except PauseRequested as exc:
        print(f"Checkpoint saved; paused ({exc}). Re-run this command with --resume in the next allocation.")
        raise SystemExit(75) from exc


if __name__ == "__main__":
    main()
