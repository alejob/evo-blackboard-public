"""TASK-071 core: heritable blackboard-usage rules (the board is always on).

TASK-069 evolved WHETHER to use a board and found that it pays. TASK-071 fixes
the board as the institution and evolves only HOW it is used. Same contract as
TASK-069: within a generation the workers deliberate under their rule-set
(phenotype); only the seven-gene rule-set crosses generations (genotype); the
constructor is blind (genomes + fitness ranks only).

This module is deliberately separate from `charter_evolution.py` (the frozen
TASK-069 condition): a different genome, a different protocol version, never
pooled.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from evo_blackboard.benchmarks.arc_agi import (
    ArcTask, Grid, _render_grid, arc_structured_output_schema, render_arc_prompt)
from evo_blackboard.experiments.charter_evolution import (
    ADOPT_POLICY_TEXT, TOKEN_PENALTY_PER_TOKEN)

BOARD_GENES: dict[str, list[str]] = {
    "board_rounds": ["1", "2"],
    "anchoring": ["after_R1", "every_round"],
    "post_content": ["proposal", "proposal_rationale", "proposal_rationale_confidence"],
    "read_scope": ["all_peers", "random_2", "random_1"],
    "adopt_policy": ["free", "verify_first", "never_adopt"],
    "revise_when": ["always", "only_if_disagreement"],
}
# Amendment A2 (2026-09-09): `revise_effort` was removed from the genome. It was a
# compute knob, not a communication rule, and with a token penalty far below one
# task's worth of accuracy selection adopts it for free, which would let the
# "evolved rule beats hand-written rule" claim be read as "more compute beats
# less". Reasoning effort is now a frozen constant (medium on every call); a
# compute-matched baseline arm in the held-out evaluation checks the confound
# directly. The 7-gene pilot (seed 51001) is exploratory and keeps its data.
CONFIRMATORY_GENES = ("adopt_policy", "revise_when")   # P1, P2
EXPLORATORY_GENES = tuple(g for g in BOARD_GENES if g not in CONFIRMATORY_GENES)
GENE_ORDER = list(BOARD_GENES)
BOARD_PROTOCOL_VERSION = "board_rules_a2_r1fix"  # (not Alejandro's v3.x) a2_r1fix: round-1 wording fix, closing sentence aligned with the calibration arm
RATIONALE_DISPLAY_CAP = 300
CONFIDENCE_LEVELS = ["low", "medium", "high"]


@dataclass(frozen=True)
class BoardRules:
    board_rounds: str
    anchoring: str
    post_content: str
    read_scope: str
    adopt_policy: str
    revise_when: str

    def as_dict(self) -> dict[str, str]:
        return {g: getattr(self, g) for g in GENE_ORDER}

    @staticmethod
    def from_dict(payload: dict[str, str]) -> "BoardRules":
        # extra keys (e.g. the pilot's retired `revise_effort`) are ignored
        for g in GENE_ORDER:
            if payload.get(g) not in BOARD_GENES[g]:
                raise ValueError(f"invalid allele for {g}: {payload.get(g)!r}")
        return BoardRules(**{g: payload[g] for g in GENE_ORDER})


def hand_written_board() -> BoardRules:
    """The TASK-068/069 always-look board, as a corner of this genome."""
    return BoardRules("1", "after_R1", "proposal", "all_peers", "free", "always")


def task069_winner_43001() -> BoardRules:
    """TASK-069's winner projected onto this genome (its escalate_to_high gene
    is no longer heritable; see amendment A2)."""
    return BoardRules("1", "after_R1", "proposal_rationale", "all_peers", "free", "always")


def wants_rationale(r: BoardRules) -> bool:
    return r.post_content in ("proposal_rationale", "proposal_rationale_confidence")


def wants_confidence(r: BoardRules) -> bool:
    return r.post_content == "proposal_rationale_confidence"


# --------------------------------------------------------------------------
# schema and prompts
# --------------------------------------------------------------------------

def response_schema(task: ArcTask, rules: BoardRules) -> dict[str, Any]:
    schema = arc_structured_output_schema(task)
    if wants_rationale(rules):
        schema["properties"]["rationale"] = {"type": "string"}
    if wants_confidence(rules):
        schema["properties"]["confidence"] = {"type": "string", "enum": list(CONFIDENCE_LEVELS)}
    schema["required"] = list(schema["properties"])
    return schema


def _json_shape(rules: BoardRules) -> str:
    fields = ['"output": [[...], [...]]']
    if wants_rationale(rules):
        fields.append('"rationale": "<at most 60 tokens>"')
    if wants_confidence(rules):
        fields.append('"confidence": "low" | "medium" | "high"')
    return "Reply with JSON only: {" + ", ".join(fields) + "}"


def _reply_instruction(rules: BoardRules) -> str:
    # Same closing sentence as the TASK-069/070 charter board prompt so the
    # hand-written board is the calibration arm, byte for byte.
    return _json_shape(rules) + ". No prose, no code fences, no explanation."


def render_round1_prompt(task: ArcTask, rules: BoardRules) -> str:
    base = render_arc_prompt(task, mode="test_only").rstrip()
    marker = 'Reply with JSON only: {"output": [[...], [...]]}'
    if marker not in base:  # fail closed if the upstream wording changes
        raise ValueError("round-1 prompt marker not found; render_arc_prompt wording changed")
    # Replace only the JSON-shape fragment so the upstream sentence stays intact.
    # Under the hand-written rules this is byte-identical to render_arc_prompt,
    # i.e. to the TASK-070 calibration arm (v3 fix: v1/v2 glued two sentences).
    return base.replace(marker, _json_shape(rules))


def select_visible_peers(proposals: list[dict[str, Any]], worker_slot: int,
                         rules: BoardRules, rng: random.Random) -> list[dict[str, Any]]:
    peers = [p for p in proposals if p["slot"] != worker_slot]
    if rules.read_scope == "all_peers":
        return peers
    k = 2 if rules.read_scope == "random_2" else 1
    return peers if len(peers) <= k else rng.sample(peers, k)


def render_board_prompt(task: ArcTask, visible: list[dict[str, Any]], rules: BoardRules) -> str:
    """Board prompt: proposals only, no counts, no provenance, no scores.
    The rules vary only what TASK-071 declares evolvable."""
    blocks = [render_arc_prompt(task, mode="test_only").rstrip(), "", "---", "",
              f"{len(visible)} other workers independently attempted this task. "
              "Their proposals are listed below in no particular order. They are "
              "proposals, not answers: any, all, or none of them may be wrong, "
              "and none has been checked.", ""]
    for i, prop in enumerate(visible, start=1):
        grid = prop.get("grid")
        if grid is None:
            blocks += [f"## Proposal {i}", "(unreadable)", ""]
            continue
        blocks += [f"## Proposal {i} ({len(grid)}x{len(grid[0])})", _render_grid(grid)]
        if wants_rationale(rules) and prop.get("rationale"):
            blocks += [f"Rationale: {str(prop['rationale'])[:RATIONALE_DISPLAY_CAP]}"]
        if wants_confidence(rules) and prop.get("confidence"):
            blocks += [f"Stated confidence: {prop['confidence']}"]
        blocks += [""]
    blocks += [ADOPT_POLICY_TEXT[rules.adopt_policy], "", _reply_instruction(rules)]
    return "\n".join(blocks)


def board_source_round(rules: BoardRules, current_round: int) -> int:
    """after_R1: every board round shows round-1 proposals; every_round: latest."""
    return 1 if rules.anchoring == "after_R1" else current_round - 1


def worker_effort(rules: BoardRules, phase: str, base_effort: str,
                  revision_effort: str | None = None) -> str:
    """Effort is a frozen constant, not a gene. `revision_effort` exists only for
    the compute-matched baseline arm in the held-out evaluation."""
    return revision_effort if (phase == "board" and revision_effort) else base_effort


def canonical_phenotype(rules: BoardRules) -> tuple[str, ...]:
    """Phenotype after removing inert genes: `anchoring` has no effect when
    there is a single board round (round 2 sees round-1 proposals either way),
    so allele frequencies for it are reported on the canonical form."""
    anchoring = rules.anchoring if rules.board_rounds == "2" else "n/a(1 round)"
    return (rules.board_rounds, anchoring, rules.post_content, rules.read_scope,
            rules.adopt_policy, rules.revise_when)


def unanimous(grids: list[Grid | None]) -> bool:
    return all(g is not None for g in grids) and all(g == grids[0] for g in grids)


def planned_board_rounds(rules: BoardRules, round1_grids: list[Grid | None]) -> int:
    """Rounds that WILL run given round 1. The skip rule is a harness decision,
    so it stays reconcilable: expected calls = 5 * (1 + planned rounds)."""
    if rules.revise_when == "only_if_disagreement" and unanimous(round1_grids):
        return 0
    return int(rules.board_rounds)


def max_calls_per_task(rules: BoardRules, workers: int = 5) -> int:
    return workers * (1 + int(rules.board_rounds))


# --------------------------------------------------------------------------
# blind constructor (same algorithm as TASK-069, parametrised by gene table)
# --------------------------------------------------------------------------

@dataclass
class ConstructorInput:
    genomes: list[dict[str, str]]
    ranks: list[int]


def random_rules(rng: random.Random) -> BoardRules:
    return BoardRules(**{g: rng.choice(a) for g, a in BOARD_GENES.items()})


def _mutate(r: BoardRules, rng: random.Random) -> BoardRules:
    g = rng.choice(GENE_ORDER)
    cur = getattr(r, g)
    payload = r.as_dict()
    payload[g] = rng.choice([a for a in BOARD_GENES[g] if a != cur])
    return BoardRules.from_dict(payload)


def _crossover(a: BoardRules, b: BoardRules, rng: random.Random) -> BoardRules:
    point = rng.randrange(1, len(GENE_ORDER))
    return BoardRules.from_dict({g: getattr(a if i < point else b, g)
                                 for i, g in enumerate(GENE_ORDER)})


def construct_next_generation(blind: ConstructorInput, *, seed: int, survivors: int = 4,
                              mutation_prob: float = 0.6, control: str | None = None,
                              ) -> list[dict[str, str]]:
    rng = random.Random(seed)
    pop = len(blind.genomes)
    rules = [BoardRules.from_dict(g) for g in blind.genomes]
    if control == "random_parents":
        parents = [rng.choice(rules) for _ in range(survivors)]
        elites = [rng.choice(rules) for _ in range(survivors)]
    elif control is None:
        order = sorted(range(pop), key=lambda i: blind.ranks[i])
        parents = [rules[i] for i in order[:survivors]]
        elites = list(parents)
    else:
        raise ValueError(f"unknown control: {control!r}")
    offspring: list[BoardRules] = []
    while len(offspring) < pop - survivors:
        child = _crossover(rng.choice(parents), rng.choice(parents), rng)
        if rng.random() < mutation_prob:
            child = _mutate(child, rng)
        offspring.append(child)
    return [r.as_dict() for r in elites + offspring]


def initial_population(seed: int, population: int = 12) -> list[dict[str, str]]:
    """Generation 0: random rules plus the hand-written board and the TASK-069
    winner, so both reference corners are measured under identical conditions."""
    rng = random.Random(seed)
    rules = [hand_written_board(), task069_winner_43001()]
    while len(rules) < population:
        rules.append(random_rules(rng))
    return [r.as_dict() for r in rules]


def fitness(mean_exact: float, mean_tokens_per_task: float) -> float:
    return mean_exact - TOKEN_PENALTY_PER_TOKEN * mean_tokens_per_task


def allele_frequencies(genomes: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    n = len(genomes)
    return {g: {a: sum(1 for x in genomes if x[g] == a) / n for a in alleles}
            for g, alleles in BOARD_GENES.items()}
