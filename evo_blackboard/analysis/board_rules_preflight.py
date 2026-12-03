"""Offline complete-trial reservation bounds using only public ARC inputs."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path
from typing import Any

from evo_blackboard.benchmarks.arc_agi import parse_arc_response
from evo_blackboard.experiments.board_rules import BOARD_GENES, BoardRules
from evo_blackboard.experiments.checkpoint import content_hash
from evo_blackboard.genomes.board_rules_study import (
    COMPLETE_TRIAL_PROTOCOLS, BoardSplit, BoardStudyConfig, PublicBoardProblem)
from evo_blackboard.orchestration.board_rules import trial_budget


def episode_counts(config: BoardStudyConfig, split: BoardSplit) -> dict[str, int]:
    s = config.search
    return {
        "evolve": (len(s.selection_seeds) + len(s.control_seeds)) * s.generations * s.population * s.tasks_per_generation,
        "validate": len(s.selection_seeds) * s.population * len(split.validation) * s.validation_replicates,
        "evaluate": (len(s.selection_seeds) + 3) * len(split.final) * s.final_replicates,
    }


def load_public_problems(data_root: Path, dataset_split: str, split: BoardSplit, *,
                         seed: int) -> dict[str, PublicBoardProblem]:
    """Read selected demonstrations/test inputs; never access test outputs.

    This also accepts label-free copies of ARC files. No network or credentials
    are used. Public grids are checked without instantiating a labelled task.
    """
    if type(seed) is not int or dataset_split not in {"training", "evaluation"}:
        raise ValueError("explicit seed and valid dataset split required")
    result = {}
    for problem_id in sorted(split.evolution + split.validation + split.final):
        task_id, index = problem_id.rsplit("_", 1)
        if Path(task_id).name != task_id or not index.isdigit():
            raise ValueError("invalid public task identity")
        payload = json.loads((data_root / dataset_split / (task_id + ".json")).read_text())
        examples = [{"input": pair["input"], "output": pair["output"]} for pair in payload["train"]]
        test_input = payload["test"][int(index)]["input"]
        if not examples:
            raise ValueError("public task has no demonstrations")
        for grid in [test_input, *(g for p in examples for g in p.values())]:
            _, _, errors = parse_arc_response(json.dumps({"output": grid}))
            if errors:
                raise ValueError("invalid public grid in " + problem_id)
        result[problem_id] = PublicBoardProblem(problem_id=problem_id, examples=examples, input=test_input)
    return result


def preflight_report(config: BoardStudyConfig, split: BoardSplit,
                     problems: dict[str, PublicBoardProblem], *, seed: int) -> dict[str, Any]:
    if config.protocol not in COMPLETE_TRIAL_PROTOCOLS or type(seed) is not int:
        raise ValueError("complete-trial preflight requires v3.1 and an explicit seed")
    ids = split.evolution + split.validation + split.final
    if any(name not in problems or problems[name].problem_id != name for name in ids):
        raise ValueError("public preflight task registry is incomplete or inconsistent")
    rulesets = [BoardRules.from_dict(dict(zip(BOARD_GENES, values)))
                for values in product(*BOARD_GENES.values())]
    rows = []
    for phase in ("evolution", "validation", "final"):
        for name in getattr(split, phase):
            scenarios: dict[tuple[str, int], dict[str, Any]] = {}
            cache = {}
            for mode in ("board", "independent", "no_peer"):
                for rules in rulesets:
                    rounds = 0 if mode == "independent" else int(rules.board_rounds)
                    # Anchoring/unanimity do not increase the maximum record size;
                    # reserve all requested rounds even when a rule may skip them.
                    key = (mode, rounds, rules.post_content, rules.adopt_policy,
                           rules.read_scope if mode == "board" else None)
                    if key not in cache:
                        cache[key] = trial_budget(problems[name], rules, config, mode=mode, seed=seed)
                    bound = cache[key]
                    scenario = scenarios.setdefault((mode, rounds), {
                        "mode": mode, "board_rounds": rounds, "rules_checked": 0,
                        "required_tokens": 0, "limiting_rules": {},
                    })
                    scenario["rules_checked"] += 1
                    if bound.required_tokens > scenario["required_tokens"]:
                        scenario.update(required_tokens=bound.required_tokens, limiting_rules=rules.as_dict())
            for scenario in scenarios.values():
                scenario["fits"] = scenario["required_tokens"] <= config.budget.episode_tokens
            rows.append({"problem_id": name, "partition": phase, "scenarios": list(scenarios.values())})
    minimum = max(s["required_tokens"] for row in rows for s in row["scenarios"])
    episodes = episode_counts(config, split)
    total = sum(episodes.values()) * config.budget.episode_tokens
    suggested = ((minimum + 16383) // 16384) * 16384
    errors = []
    if minimum > config.budget.episode_tokens:
        errors.append(f"complete trials require at least {minimum} episode tokens; configured {config.budget.episode_tokens}")
    if total > config.budget.study_tokens:
        errors.append(f"planned episode ceilings require {total} study tokens; configured {config.budget.study_tokens}")
    if config.search.tasks_per_generation > len(split.evolution):
        errors.append("generation task sample exceeds the evolution partition")
    return {
        "protocol": config.protocol, "condition_id": config.condition_id, "seed": seed,
        "public_input_hash": content_hash({name: problems[name].model_dump() for name in sorted(ids)}),
        "config_hash": content_hash(config.model_dump(exclude={"checkpoint"})),
        "prompt_reservation": config.budget.prompt_reservation,
        "completion_cap": config.worker.max_completion_tokens,
        "content_limits": config.content.model_dump(), "rules_checked_per_task": len(rulesets),
        "episode_allowance": config.budget.episode_tokens, "minimum_episode_tokens": minimum,
        "suggested_episode_tokens": suggested,
        "minimum_study_tokens_at_suggested_allowance": sum(episodes.values()) * suggested,
        "episode_upper_bounds": episodes, "planned_token_upper_bound": total,
        "study_token_limit": config.budget.study_tokens, "feasible": not errors, "errors": errors,
        "interpretation": "reservation feasibility under enforced content limits; provider-tokenizer overruns still require audit",
        "tasks": rows,
    }
