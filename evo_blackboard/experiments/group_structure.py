"""Exploratory A3: evolve GROUP STRUCTURE under a fixed call budget.

Why this exists (evidence in docs/exploratory_a3_group_structure_2026-09-19.md):
the A2 replicates showed that (i) one fitness evaluation of a board-rule set
(8 tasks x 1 trial) is almost pure sampling noise, and (ii) across 3,072 trials
the only board-rule gene with a detectable effect is how many peers a worker
reads, and the hand-written rule already carries its best allele. So the search
space held nothing better than the baseline, and selection could not see what
little variation there was.

A3 changes both. Every group spends exactly BUDGET calls on a task. The genome
decides how: how many workers PROPOSE blind, how many DELIBERATE over the posted
proposals, how much of the board a deliberator reads, what the board shows, and
whose answers are counted. Pure sampling (all proposers, no board) and the
hand-written 5+5 rule are both points in the space, so the compute-matched
comparison is built into the search rather than bolted on afterwards.

Blind proposals are rule-independent, so they are drawn ONCE per (task,
replicate) as a pool of BUDGET proposals and shared by every rule-set in both
arms (common random numbers). A rule-set with p proposers uses the first p.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

from evo_blackboard.benchmarks.arc_agi import ArcTask, Grid, plurality_vote
from evo_blackboard.experiments.board_rules import (
    BoardRules, hand_written_board, render_board_prompt, render_round1_prompt, response_schema)

PROTOCOL_VERSION = "group_structure_a3_v1"
BUDGET = 10  # calls per group per task; the hand-written rule spends 5 + 5

STRUCTURE_GENES: dict[str, list[str]] = {
    "proposers": ["10", "8", "6", "5", "4", "2"],   # deliberators = BUDGET - proposers
    "read_scope": ["all", "half", "two"],            # proposals each deliberator sees
    "final_vote": ["deliberators", "everyone"],      # whose answers are counted
    "post_content": ["proposal", "proposal_rationale_confidence"],
    "adopt_policy": ["free", "verify_first"],        # NEUTRAL MARKER (A2: -1.5 pts, CI spans 0)
}
GENE_ORDER = list(STRUCTURE_GENES)
NEUTRAL_MARKER = "adopt_policy"


@dataclass(frozen=True)
class Structure:
    proposers: str
    read_scope: str
    final_vote: str
    post_content: str
    adopt_policy: str

    def __post_init__(self) -> None:
        for gene, alleles in STRUCTURE_GENES.items():
            if getattr(self, gene) not in alleles:
                raise ValueError(f"illegal allele {gene}={getattr(self, gene)!r}")

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, str]) -> "Structure":
        return cls(**{g: payload[g] for g in GENE_ORDER})

    @property
    def n_proposers(self) -> int:
        return int(self.proposers)

    @property
    def n_deliberators(self) -> int:
        return BUDGET - int(self.proposers)


def hand_written_structure() -> Structure:
    """The TASK-068..082 baseline expressed in this space: 5 propose, 5 deliberate,
    each reads every proposal, grids only, adopt freely, deliberators decide."""
    return Structure("5", "all", "deliberators", "proposal", "free")


def pure_sampling_structure() -> Structure:
    """Self-consistency with the same budget: ten blind proposals, no board."""
    return Structure("10", "all", "everyone", "proposal", "free")


def canonical_phenotype(s: Structure) -> tuple[str, ...]:
    """With no deliberators every other gene is inert."""
    if s.n_deliberators == 0:
        return ("10", "n/a", "n/a", "n/a", "n/a")
    return tuple(getattr(s, g) for g in GENE_ORDER)


def visible_count(s: Structure) -> int:
    p = s.n_proposers
    return p if s.read_scope == "all" else math.ceil(p / 2) if s.read_scope == "half" else min(2, p)


def select_visible(proposals: list[dict[str, Any]], s: Structure, rng: random.Random) -> list[dict[str, Any]]:
    """A deliberator is not a proposer, so every posted proposal is a peer's.
    Order is shuffled so position carries no information."""
    posted = list(proposals[: s.n_proposers])
    picked = rng.sample(posted, visible_count(s))
    rng.shuffle(picked)
    return picked


def _board_rules(s: Structure) -> BoardRules:
    # Reuse the frozen board-prompt renderer; only post_content and adopt_policy reach the prompt.
    base = hand_written_board().as_dict()
    base.update(post_content=s.post_content, adopt_policy=s.adopt_policy)
    return BoardRules.from_dict(base)


_ELICIT_ALL = BoardRules.from_dict({**hand_written_board().as_dict(),
                                    "post_content": "proposal_rationale_confidence"})


def render_proposer_prompt(task: ArcTask) -> str:
    """One elicitation for every pool: grid + short rationale + confidence. What the board
    SHOWS is the gene; what is elicited is constant (A2: eliciting more does not move blind accuracy)."""
    return render_round1_prompt(task, _ELICIT_ALL)


def proposer_schema(task: ArcTask) -> dict[str, Any]:
    return response_schema(task, _ELICIT_ALL)


def render_deliberator_prompt(task: ArcTask, visible: list[dict[str, Any]], s: Structure) -> str:
    return render_board_prompt(task, visible, _board_rules(s))


def deliberator_schema(task: ArcTask, s: Structure) -> dict[str, Any]:
    return response_schema(task, _board_rules(s))


def final_answer(s: Structure, proposer_grids: list[Grid | None],
                 deliberator_grids: list[Grid | None]) -> tuple[Grid | None, dict[str, Any]]:
    """Plurality; ties go to the earliest vote, and deliberators are listed first."""
    used = proposer_grids[: s.n_proposers]
    if s.n_deliberators == 0:
        return plurality_vote(used)
    votes = list(deliberator_grids) + (used if s.final_vote == "everyone" else [])
    return plurality_vote(votes)


# ------------------------------------------------------------------ evolution
@dataclass
class ConstructorInput:
    genomes: list[dict[str, str]]
    ranks: list[int]                      # the ONLY fitness information the constructor sees


def random_structure(rng: random.Random) -> Structure:
    return Structure(**{g: rng.choice(a) for g, a in STRUCTURE_GENES.items()})


def _mutate(s: Structure, rng: random.Random) -> Structure:
    g = rng.choice(GENE_ORDER)
    payload = s.as_dict()
    payload[g] = rng.choice([a for a in STRUCTURE_GENES[g] if a != payload[g]])
    return Structure.from_dict(payload)


def _crossover(a: Structure, b: Structure, rng: random.Random) -> Structure:
    return Structure(**{g: getattr(rng.choice((a, b)), g) for g in GENE_ORDER})


def construct_next_generation(blind: ConstructorInput, *, seed: int, survivors: int = 4,
                              mutation_prob: float = 0.6, control: str | None = None) -> list[dict[str, str]]:
    """Same algorithm as TASK-069/071: top `survivors` kept, the rest are uniform
    crossovers of two survivors, mutated with probability 0.6. The control arm
    draws parents and elites at random, ignoring ranks entirely."""
    rng = random.Random(seed)
    pop = len(blind.genomes)
    items = [Structure.from_dict(g) for g in blind.genomes]
    if control == "random_parents":
        parents = [rng.choice(items) for _ in range(survivors)]
        elites = [rng.choice(items) for _ in range(survivors)]
    elif control is None:
        order = sorted(range(pop), key=lambda i: blind.ranks[i])
        parents = [items[i] for i in order[:survivors]]
        elites = list(parents)
    else:
        raise ValueError(f"unknown control: {control!r}")
    offspring: list[Structure] = []
    while len(offspring) < pop - survivors:
        child = _crossover(rng.choice(parents), rng.choice(parents), rng)
        if rng.random() < mutation_prob:
            child = _mutate(child, rng)
        offspring.append(child)
    return [x.as_dict() for x in elites + offspring]


INITIAL_STARTS = ("default", "voters")


def initial_population(seed: int, population: int = 12, start: str = "default") -> list[dict[str, str]]:
    """Generation 0.

    default: random structures plus the two reference corners (hand-written 5+5, pure sampling).
    voters:  every member is a pure-voting group (10 blind proposers, no board). The inert genes
             are drawn at random, so a mutation that turns on deliberation lands on a random board
             structure (cryptic variation), not on the hand-written one. Added for A7; the default
             path is unchanged.
    """
    rng = random.Random(seed)
    if start == "default":
        items = [hand_written_structure(), pure_sampling_structure()]
        while len(items) < population:
            items.append(random_structure(rng))
    elif start == "voters":
        items = []
        while len(items) < population:
            payload = random_structure(rng).as_dict()
            payload["proposers"] = "10"
            items.append(Structure.from_dict(payload))
    else:
        raise ValueError(f"unknown start: {start!r}")
    return [x.as_dict() for x in items]


def genotype_key(genome: dict[str, str]) -> str:
    return "|".join(canonical_phenotype(Structure.from_dict(genome)))


def allele_frequencies(genomes: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    """On the canonical phenotype: a pure-sampling genome contributes 'n/a' to the inert genes."""
    n = len(genomes)
    out: dict[str, dict[str, float]] = {}
    for gi, g in enumerate(GENE_ORDER):
        vals = [canonical_phenotype(Structure.from_dict(x))[gi] for x in genomes]
        keys = list(STRUCTURE_GENES[g]) + (["n/a"] if g != "proposers" else [])
        out[g] = {a: vals.count(a) / n for a in keys}
    return out
