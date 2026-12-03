"""Versioned board-rule studies; the CLI defaults to an inert static plan."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
import tomllib
from typing import Any

import pydantic

from evo_blackboard.agents.board_rules_client import BoardClient, SingleAttemptOpenRouter
from evo_blackboard.analysis.board_rules_budget import budget_report
from evo_blackboard.analysis.board_rules_preflight import episode_counts, load_public_problems, preflight_report
from evo_blackboard.benchmarks.arc_agi import ArcTask, load_arc_tasks
from evo_blackboard.evolution.board_rules_selection import nominate
from evo_blackboard.experiments.board_rules import (
    BoardRules, ConstructorInput, construct_next_generation, fitness, hand_written_board, initial_population,
)
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointError, CheckpointSession, PauseRequested, UnknownCallOutcome, atomic_json, content_hash,
    durable_directory, fsync_directory,
)
from evo_blackboard.genomes.board_rules_study import (
    COMPLETE_TRIAL_PROTOCOLS, BoardSplit, BoardStudyConfig, PublicBoardProblem)
from evo_blackboard.genomes.contracts import EvidenceStatus
from evo_blackboard.orchestration.board_rules import BudgetError, StudyLedger, prompt_bundle, run_board_unit


def load_config(path: Path) -> BoardStudyConfig:
    return BoardStudyConfig.model_validate(tomllib.loads(path.read_text()))


def derived_seed(seed: int, *parts: Any) -> int:
    return int(content_hash([seed, *parts])[:8], 16)


def study_plan(config: BoardStudyConfig, split: BoardSplit) -> dict[str, Any]:
    episodes = episode_counts(config, split)
    total = sum(episodes.values()) * config.budget.episode_tokens
    return {"condition_id": config.condition_id, "protocol": config.protocol, "execution": "not started",
        "phases": ["evolve", "validate", "evaluate"],
        "partition_sizes": {k: len(getattr(split, k)) for k in ("evolution", "validation", "final")},
        "episode_upper_bounds": episodes,
        "episode_allowance": config.budget.episode_tokens,
        "planned_token_upper_bound": total,
        "study_token_limit": config.budget.study_tokens,
        "study_cap_covers_plan": total <= config.budget.study_tokens,
        "feasibility": "not checked; use --preflight with the public dataset" if config.protocol in COMPLETE_TRIAL_PROTOCOLS else "legacy wave admission",
        "cost_estimate": "multiply measured provider prices by the frozen token plan; no assumed Batch discount",
        "resume": "same config, phase and persistent output with --execute --resume"}


def public_problem(task: ArcTask) -> PublicBoardProblem:
    return PublicBoardProblem(problem_id=task.problem_id, input=task.test_input,
        examples=[p.model_dump() for p in task.train_pairs])


def validate_tasks(config: BoardStudyConfig, split: BoardSplit, tasks: dict[str, ArcTask]) -> None:
    if config.search.tasks_per_generation > len(split.evolution):
        raise ValueError("generation task sample exceeds the evolution partition")
    signatures: list[set[str]] = []
    for partition in (split.evolution, split.validation, split.final):
        seen = set()
        for name in partition:
            task = tasks[name]
            if task.problem_id != name:
                raise ValueError("task registry key does not match its public identity")
            public = public_problem(task).model_dump(exclude={"problem_id"})
            key = content_hash(public)
            if key in seen:
                raise ValueError("duplicate public task content")
            seen.add(key)
        signatures.append(seen)
    if any(a & b for i, a in enumerate(signatures) for b in signatures[i + 1:]):
        raise ValueError("public benchmark content crosses partitions")


def scientific_fingerprint(config: BoardStudyConfig, split: BoardSplit, tasks: dict[str, ArcTask]) -> str:
    package = Path(__file__).resolve().parents[1]
    sources = {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(package.rglob("*.py")) if "tests" not in p.parts}
    return content_hash({"config": config.model_dump(exclude={"checkpoint"}), "split": split.model_dump(),
        "dataset": {k: tasks[k].model_dump() for k in sorted(split.evolution + split.validation + split.final)},
        "sources": sources, "prompt": prompt_bundle(config.protocol), "python": platform.python_version(),
        "pydantic": pydantic.__version__})


def publish(path: Path, value: Any) -> None:
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise CheckpointError("published artifact differs from durable state: " + str(path))
        return
    atomic_json(path, value)


def phase_identity(session: CheckpointSession, phase: str) -> dict[str, str]:
    return {"fingerprint": session.fingerprint, "phase": phase}


def require_summary(session: CheckpointSession, phase: str, output: Path) -> dict[str, Any]:
    value = session.load_value("phase", "summaries", identity=phase_identity(session, phase), phase=phase)
    if value is None:
        raise CheckpointError(phase + " must complete before this phase")
    publish(output / phase / "summary.json", value)
    return value


def episode(config: BoardStudyConfig, task: ArcTask, rules: BoardRules, *, namespace: str,
            seed: int, arm: str, replicate: int, mode: str, session: CheckpointSession,
            ledger: StudyLedger, client: BoardClient) -> dict[str, Any]:
    session.control.check()
    identity = {"task": task.model_dump(), "rules": rules.as_dict(), "seed": seed,
                "arm": arm, "replicate": replicate, "mode": mode, "fingerprint": session.fingerprint}
    row = session.load_value(namespace, "rows", identity=identity)
    if row is not None:
        if row["invalid_calls"] / row["calls"] > config.max_invalid_fraction:
            raise CheckpointError("saved episode invalid-response threshold exceeded; audit required")
        return row
    session.save_progress(arm=arm, replicate=replicate, problem_id=task.problem_id, active_unit=namespace)
    try:
        result = run_board_unit(public_problem(task), rules, config, seed=seed, namespace=namespace,
            mode=mode, session=session, ledger=ledger, client=client)
    finally:
        ledger.release(namespace)
    if not result.calls:
        raise BudgetError("no affordable initial wave; a new condition needs a feasible budget")
    # Oracle access is outside the episode; no exact-answer feedback reaches workers.
    exact = result.output == task.test_output
    row = {**result.model_dump(mode="json", exclude={"records"}), "arm": arm,
        "replicate": replicate, "exact": exact,
        "evidence_status": (EvidenceStatus.VERIFIED_CERTIFIED if exact else EvidenceStatus.REJECTED).value,
        "certificate": {"output": result.output, "verifier": "exact_grid_equality_v1"} if exact else None,
        "episode_namespace": namespace, "record_digest": content_hash([r.model_dump(mode="json") for r in result.records])}
    session.save_value(namespace, "rows", row, identity=identity)
    if result.invalid_calls / result.calls > config.max_invalid_fraction:
        raise CheckpointError("episode invalid-response threshold exceeded; audit required")
    return row


MAX_EPISODE_CONCURRENCY = 8


def run_episodes(jobs: list[Any], run: Any, concurrency: int) -> list[Any]:
    """Run independent episodes, preserving job order in the returned rows.

    Episode seeds, prompts and budgets derive from the job identity alone, so
    scheduling is operational, like the checkpoint settings. After the first
    failure no new episode starts; running ones drain and persist their saved
    responses, then the most informative error is raised for audit or resume.
    """
    if not 1 <= concurrency <= MAX_EPISODE_CONCURRENCY:
        raise ValueError("episode concurrency must be between 1 and 8")
    if concurrency == 1:
        return [run(job) for job in jobs]
    halted = threading.Event()

    def guarded(job: Any) -> Any:
        if halted.is_set():
            raise PauseRequested("not started after an earlier episode failed")
        try:
            return run(job)
        except BaseException:
            halted.set()
            raise

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(guarded, job) for job in jobs]
        results, errors = [], []
        for future in futures:
            try:
                results.append(future.result())
            except BaseException as exc:
                results.append(None)
                errors.append(exc)
    if errors:
        ranked = ([e for e in errors if isinstance(e, UnknownCallOutcome)]
                  or [e for e in errors if not isinstance(e, PauseRequested)] or errors)
        raise ranked[0]
    return results


def evolve(config: BoardStudyConfig, split: BoardSplit, tasks: dict[str, ArcTask], *,
           session: CheckpointSession, ledger: StudyLedger, client: BoardClient,
           episode_concurrency: int = 1) -> dict[str, Any]:
    s = config.search
    nominees: dict[str, list[dict[str, Any]]] = {}
    history = []
    for seed in s.selection_seeds:
        arms = ["selection", "random_parents"] if seed in s.control_seeds else ["selection"]
        populations = {arm: initial_population(seed, s.population) for arm in arms}
        per_arm = {arm: [] for arm in arms}
        for generation in range(s.generations):
            samples = random.Random(derived_seed(seed, "tasks", generation)).sample(split.evolution, s.tasks_per_generation)
            jobs = [(arm, i, task) for arm in arms for i in range(s.population) for task in samples]
            random.Random(derived_seed(seed, "order", generation)).shuffle(jobs)
            rows: dict[str, dict[int, list[dict[str, Any]]]] = {a: {i: [] for i in range(s.population)} for a in arms}
            def run_job(job: tuple[str, int, str]) -> dict[str, Any]:
                arm, i, task_id = job
                return episode(config, tasks[task_id], BoardRules.from_dict(populations[arm][i]),
                    namespace=f"{arm}_seed{seed}_g{generation}_i{i}_{task_id}",
                    seed=derived_seed(seed, generation, task_id, i), arm=arm,
                    replicate=seed, mode="board", session=session, ledger=ledger, client=client)

            for (arm, i, _), row in zip(jobs, run_episodes(jobs, run_job, episode_concurrency)):
                rows[arm][i].append(row)
            for arm in arms:
                evaluations = [{"rules": g, "fitness": fitness(mean(r["exact"] for r in rows[arm][i]),
                    mean(r["tokens"] for r in rows[arm][i]))} for i, g in enumerate(populations[arm])]
                order = sorted(range(s.population), key=lambda i: (-evaluations[i]["fitness"], i))
                ranks = [order.index(i) for i in range(s.population)]
                blind = ConstructorInput(genomes=populations[arm], ranks=ranks)
                next_genomes = (construct_next_generation(blind, seed=derived_seed(seed, "constructor", generation),
                    survivors=s.survivors, control="random_parents" if arm == "random_parents" else None)
                    if generation + 1 < s.generations else populations[arm])
                record = {"seed": seed, "arm": arm, "generation": generation, "task_sample": samples,
                    "rules": evaluations, "constructor_input": {"genomes": blind.genomes, "ranks": blind.ranks},
                    "next_genomes": next_genomes}
                key = f"{arm}_{seed}_{generation}"
                session.save_value(key, "generations", record, identity={"fingerprint": session.fingerprint, "key": key})
                history.append(record)
                per_arm[arm].append(record)
                populations[arm] = next_genomes
        nominees[str(seed)] = nominate(per_arm["selection"], last=s.nomination_generations, seed=seed)
    return {"nominees": nominees, "history": history, "final_set_opened": False,
            "nomination_rule": "present in every distinct trailing generation; no fallback"}


def freeze_champions(nominees: dict[str, list[dict[str, Any]]], rows: list[dict[str, Any]], *,
                     validation_ids: list[str], replicates: int, fingerprint: str, seed: int) -> dict[str, Any]:
    expected = {(p, r) for p in validation_ids for r in range(replicates)}
    if len(expected) != len(validation_ids) * replicates or not expected:
        raise CheckpointError("invalid common validation panel")
    if len({r["allowance"] for r in rows}) != 1:
        raise CheckpointError("validation allowances differ across candidates")
    for task, repetition in expected:
        if len({r["seed"] for r in rows if r["problem_id"] == task and r["replicate"] == repetition}) != 1:
            raise CheckpointError("validation seeds differ across candidates")
    winners = {}
    scores = {}
    for evolution_seed, candidates in sorted(nominees.items()):
        scored = []
        for candidate in candidates:
            identity = evolution_seed + ":" + candidate["candidate_id"]
            observations = [r for r in rows if r["candidate"] == identity]
            keys = [(r["problem_id"], r["replicate"]) for r in observations]
            if set(keys) != expected or len(keys) != len(expected):
                raise CheckpointError("incomplete or duplicate common validation observations")
            value = {**candidate, "candidate": identity,
                     "validation_exact": mean(r["exact"] for r in observations),
                     "validation_tokens": mean(r["tokens"] for r in observations)}
            scored.append(value)
            scores[identity] = value
        if not scored:
            raise CheckpointError("no nominees")
        winners[evolution_seed] = min(scored, key=lambda x: (-x["validation_exact"], x["validation_tokens"], x["candidate"]))
    if not winners:
        raise CheckpointError("no evolution seeds")
    primary = min(winners, key=lambda k: (-winners[k]["validation_exact"], winners[k]["validation_tokens"], winners[k]["candidate"]))
    return {"fingerprint": fingerprint, "seed": seed, "winner_seed": primary, "winners": winners,
            "scores": scores, "validation_ids": validation_ids, "validation_replicates": replicates,
            "observations": rows, "criterion": "validation accuracy descending, tokens ascending, candidate ID ascending",
            "final_set_opened": False}


def validate(config: BoardStudyConfig, split: BoardSplit, tasks: dict[str, ArcTask], *,
             nominees: dict[str, list[dict[str, Any]]], session: CheckpointSession,
             ledger: StudyLedger, client: BoardClient, episode_concurrency: int = 1) -> dict[str, Any]:
    jobs = [(seed, c, t, r) for seed, cs in nominees.items() for c in cs
            for t in split.validation for r in range(config.search.validation_replicates)]
    random.Random(derived_seed(config.seed, "validation_order")).shuffle(jobs)
    def run_job(job: tuple[str, dict[str, Any], str, int]) -> dict[str, Any]:
        origin, candidate, task_id, replicate = job
        identity = origin + ":" + candidate["candidate_id"]
        row = episode(config, tasks[task_id], BoardRules.from_dict(candidate["rules"]),
            namespace=f"validation_{identity}_{task_id}_{replicate}",
            seed=derived_seed(config.seed, "validation", task_id, replicate), arm=identity,
            replicate=replicate, mode="board", session=session, ledger=ledger, client=client)
        return {**row, "candidate": identity}

    rows = run_episodes(jobs, run_job, episode_concurrency)
    return freeze_champions(nominees, rows, validation_ids=split.validation,
        replicates=config.search.validation_replicates, fingerprint=session.fingerprint, seed=config.seed)


def evaluate(config: BoardStudyConfig, split: BoardSplit, tasks: dict[str, ArcTask], *,
             frozen: dict[str, Any], session: CheckpointSession, ledger: StudyLedger,
             client: BoardClient, episode_concurrency: int = 1) -> dict[str, Any]:
    if frozen["fingerprint"] != session.fingerprint or frozen["final_set_opened"]:
        raise CheckpointError("invalid frozen champion record")
    primary = "champion_" + frozen["winner_seed"]
    arms = {"champion_" + seed: (BoardRules.from_dict(c["rules"]), "board")
            for seed, c in frozen["winners"].items()}
    arms.update({"hand_written": (hand_written_board(), "board"),
                 "independent": (hand_written_board(), "independent"),
                 "no_peer": (arms[primary][0], "no_peer")})
    jobs = []
    for task_id in split.final:
        for replicate in range(config.search.final_replicates):
            order = list(arms)
            random.Random(derived_seed(config.seed, "final_order", task_id, replicate)).shuffle(order)
            jobs.extend((arm, task_id, replicate) for arm in order)

    def run_job(job: tuple[str, str, int]) -> dict[str, Any]:
        arm, task_id, replicate = job
        rules, mode = arms[arm]
        return episode(config, tasks[task_id], rules, namespace=f"final_{arm}_{task_id}_{replicate}",
            seed=derived_seed(config.seed, "final", task_id, replicate), arm=arm, replicate=replicate,
            mode=mode, session=session, ledger=ledger, client=client)

    rows = run_episodes(jobs, run_job, episode_concurrency)
    return {"frozen_champion_digest": content_hash(frozen), "primary_arm": primary, "rows": rows,
        "budget_report": budget_report(rows, primary_arm=primary, tolerance=config.budget.consumption_tolerance, seed=config.seed)}


def execute_phase(config: BoardStudyConfig, phase: str, *, root: Path, resume: bool = False,
                  client: BoardClient | None = None, tasks: dict[str, ArcTask] | None = None,
                  control: AllocationControl | None = None, episode_concurrency: int = 1) -> Path:
    if phase not in {"evolve", "validate", "evaluate"}:
        raise ValueError("unknown phase")
    split = BoardSplit.model_validate(json.loads((root / config.split_path).read_text()))
    preflight = None
    if config.protocol in COMPLETE_TRIAL_PROTOCOLS:
        # Validate public feasibility before creating outputs, loading labels or
        # preparing credentials. No final answer enters the reservation bound.
        public = ({k: public_problem(v) for k, v in tasks.items()} if tasks is not None else
                  load_public_problems(root / config.data_root, config.dataset_split, split, seed=config.seed))
        preflight = preflight_report(config, split, public, seed=config.seed)
        if not preflight["feasible"]:
            raise BudgetError("preflight failed: " + "; ".join(preflight["errors"]))
    if tasks is None:
        tasks = {t.problem_id: t for t in load_arc_tasks(config.dataset_split, seed=config.seed, data_root=root / config.data_root)}
    validate_tasks(config, split, tasks)
    fingerprint = scientific_fingerprint(config, split, tasks)
    output = (root / config.output_dir).resolve()
    if not output.exists():
        if resume or phase != "evolve":
            raise FileNotFoundError("original study required for resume or a later phase")
        durable_directory(output.parent)
        output.mkdir()
        fsync_directory(output.parent)
    elif phase == "evolve" and not resume:
        raise FileExistsError("existing output requires explicit resume")
    elif not (output / "checkpoints/identity.json").is_file():
        raise CheckpointError("existing output has no durable identity; audit required")
    with CheckpointSession(output / "checkpoints", fingerprint=fingerprint, phase=phase, seed=config.seed,
            config=config.checkpoint, resume=resume, control=control) as session:
        manifest_path = output / "manifest.json"
        original_host = json.loads(manifest_path.read_text())["source_host"] if manifest_path.exists() else socket.gethostname()
        manifest = {"fingerprint": fingerprint, "config": config.model_dump(exclude={"checkpoint"}),
            "split": split.model_dump(), "source_host": original_host, "complete_artifact_path": str(output),
            "plan": study_plan(config, split)}
        publish(output / "manifest.json", manifest)
        if preflight is not None:
            session.save_value("study", "preflights", preflight, identity={"fingerprint": fingerprint})
            publish(output / "preflight.json", preflight)
        ledger = StudyLedger(session, config.budget.study_tokens)
        previous = require_summary(session, "evolve", output) if phase != "evolve" else None
        frozen = require_summary(session, "validate", output) if phase == "evaluate" else None
        identity = phase_identity(session, phase)
        summary = session.load_value("phase", "summaries", identity=identity)
        if summary is None:
            provider = client or SingleAttemptOpenRouter(config.worker, root=root)
            if phase == "evolve":
                summary = evolve(config, split, tasks, session=session, ledger=ledger, client=provider,
                                 episode_concurrency=episode_concurrency)
            elif phase == "validate":
                summary = validate(config, split, tasks, nominees=previous["nominees"], session=session, ledger=ledger,
                                   client=provider, episode_concurrency=episode_concurrency)
            else:
                summary = evaluate(config, split, tasks, frozen=frozen, session=session, ledger=ledger, client=provider,
                                   episode_concurrency=episode_concurrency)
            summary.update(study_tokens_used=ledger.used, study_token_limit=ledger.limit)
            session.save_value("phase", "summaries", summary, identity=identity)
        publish(output / phase / "summary.json", summary)
        session.completed = True
    return output / phase / "summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--phase", choices=["evolve", "validate", "evaluate"], default="evolve")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--preflight", action="store_true", help="check complete trials offline using public task inputs")
    parser.add_argument("--data-root", type=Path, help="public dataset override for --preflight only")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--episode-concurrency", type=int, default=1,
        help="operational: independent episodes in flight (1-8); seeds, prompts and budgets do not depend on it")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = load_config(args.config)
    if args.data_root is not None and not args.preflight:
        parser.error("--data-root is only available with --preflight; execution uses the frozen config")
    if args.preflight:
        if args.resume:
            parser.error("--resume requires --execute")
        if config.protocol not in COMPLETE_TRIAL_PROTOCOLS:
            parser.error("--preflight requires a complete-trial condition (v3.1 or v3.2)")
        split = BoardSplit.model_validate(json.loads((root / config.split_path).read_text()))
        problems = load_public_problems(args.data_root or root / config.data_root,
                                        config.dataset_split, split, seed=config.seed)
        report = preflight_report(config, split, problems, seed=config.seed)
        print(json.dumps(report, indent=2))
        if not report["feasible"]:
            raise SystemExit(2)
        return
    if not args.execute:
        if args.resume:
            parser.error("--resume requires --execute")
        split = BoardSplit.model_validate(json.loads((root / config.split_path).read_text()))
        print(json.dumps(study_plan(config, split), indent=2))
        return
    try:
        path = execute_phase(config, args.phase, root=root, resume=args.resume,
                             episode_concurrency=args.episode_concurrency)
    except PauseRequested:
        print("Durable pause saved. Resume the same phase/config/output with --execute --resume.")
        raise SystemExit(75) from None
    print(path)


if __name__ == "__main__":
    main()
