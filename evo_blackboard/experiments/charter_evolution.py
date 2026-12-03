"""TASK-069 core: heritable communication charters over the ARC window.

The evolution contract (registered in an internal task note, not included in the public release):
the ONLY thing that crosses a generation boundary is a six-gene charter.
Within a generation, workers interact under their charter (round-1 blind
proposals, then up to two board rounds whose shape the charter controls);
between generations a blind constructor selects and mutates charters on
fitness ranks alone. The conversation is phenotype; the charter is genotype.

Design amendment recorded before any run: TASK-069 originally described the
inheritance-ablation control as "charters reshuffled across lineages". In this
v1 there is no lineage-persistent state, so a label shuffle is a no-op. The
meaningful ablation is SELECTION REMOVAL: identical mutation/recombination
machinery, parents drawn uniformly at random ignoring fitness. Mean fitness
across generations should then be flat; any trend is drift/learning, not
selection. Implemented as constructor(control="random_parents").
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from evo_blackboard.benchmarks.arc_agi import (
    ArcTask, Grid, _render_grid, render_arc_prompt)

CHARTER_GENES: dict[str, list[str]] = {
    "consult_board": ["never", "after_R1", "every_round"],
    "board_rounds": ["0", "1", "2"],
    "post_content": ["proposal_only", "proposal_plus_rationale"],
    "read_scope": ["all_peers", "random_2", "none"],
    "adopt_policy": ["free", "verify_first", "never_adopt"],
    "revise_effort": ["same", "escalate_to_high"],
}
GENE_ORDER = list(CHARTER_GENES)
RATIONALE_DISPLAY_CAP = 300  # chars shown on the board; ~60 tokens
CHARTER_PROTOCOL_VERSION = "charter_evolution_v1"


@dataclass(frozen=True)
class Charter:
    consult_board: str
    board_rounds: str
    post_content: str
    read_scope: str
    adopt_policy: str
    revise_effort: str

    def as_dict(self) -> dict[str, str]:
        return {gene: getattr(self, gene) for gene in GENE_ORDER}

    def as_tuple(self) -> tuple[str, ...]:
        return tuple(getattr(self, gene) for gene in GENE_ORDER)

    @staticmethod
    def from_dict(payload: dict[str, str]) -> "Charter":
        for gene in GENE_ORDER:
            if payload.get(gene) not in CHARTER_GENES[gene]:
                raise ValueError(f"invalid allele for {gene}: {payload.get(gene)!r}")
        return Charter(**{gene: payload[gene] for gene in GENE_ORDER})


def effective_board_rounds(charter: Charter) -> int:
    """Canonical phenotype: number of board rounds that actually happen.

    never / 0 rounds / read nothing are all the blind ensemble; the remaining
    genes are then inert (neutral genotype variation -- standard, and kept so
    mutation operators stay uniform).
    """
    if charter.consult_board == "never":
        return 0
    if charter.read_scope == "none":
        return 0
    return int(charter.board_rounds)


def canonical_phenotype(charter: Charter) -> tuple[str, ...]:
    rounds = effective_board_rounds(charter)
    if rounds == 0:
        return ("blind_ensemble",)
    return (str(rounds), charter.consult_board, charter.post_content,
            charter.read_scope, charter.adopt_policy, charter.revise_effort)


def known_target_charter() -> Charter:
    """The registered known-good corner (TASK-068's verified-adoption reading)."""
    return Charter("after_R1", "1", "proposal_only", "all_peers",
                   "verify_first", "same")


def baseline_ensemble_charter() -> Charter:
    return Charter("never", "0", "proposal_only", "none", "free", "same")


def baseline_alwayslook_charter() -> Charter:
    return Charter("after_R1", "1", "proposal_only", "all_peers", "free", "same")


# --------------------------------------------------------------------------
# charter -> prompt rendering
# --------------------------------------------------------------------------

ADOPT_POLICY_TEXT = {
    "free": (
        "Consider these proposals against the examples, then give your final "
        "answer. Agreeing with a proposal is fine if you judge it correct, and "
        "so is disagreeing with all of them."),
    "verify_first": (
        "Before adopting or agreeing with ANY proposal, verify it: infer the "
        "transformation the proposal implies, apply it to every training input "
        "above, and check it reproduces every training output exactly. Only "
        "adopt a proposal that passes this check on all training pairs. If none "
        "passes, keep or improve your own answer."),
    "never_adopt": (
        "Do NOT copy any proposal. Use the proposals only to notice possible "
        "errors in your own reasoning; your final answer must be the result of "
        "your own analysis of the training examples, even if it happens to "
        "coincide with a proposal."),
}


def select_visible_peers(
    proposals: list[dict[str, Any]], worker_slot: int, charter: Charter,
    rng: random.Random) -> list[dict[str, Any]]:
    """Which peer proposals this worker sees, per read_scope. Deterministic
    given the caller's seeded rng."""
    peers = [p for p in proposals if p["slot"] != worker_slot]
    if charter.read_scope == "all_peers":
        return peers
    if charter.read_scope == "random_2":
        if len(peers) <= 2:
            return peers
        return rng.sample(peers, 2)
    return []


def render_charter_board_prompt(
    task: ArcTask, visible: list[dict[str, Any]], charter: Charter) -> str:
    """Board prompt under a charter. Mirrors render_arc_board_prompt's
    no-counts / no-provenance / no-scores discipline; the charter varies only
    what TASK-069 declares evolvable (content shown, adoption instruction)."""
    blocks = [render_arc_prompt(task, mode="test_only").rstrip(), "", "---", "",
              f"{len(visible)} other workers independently attempted this task. "
              "Their proposals are listed below in no particular order. They are "
              "proposals, not answers: any, all, or none of them may be wrong, "
              "and none has been checked.", ""]
    for index, prop in enumerate(visible, start=1):
        grid = prop.get("grid")
        if grid is None:
            blocks += [f"## Proposal {index}", "(unreadable)", ""]
        else:
            blocks += [f"## Proposal {index} ({len(grid)}x{len(grid[0])})",
                       _render_grid(grid)]
            rationale = prop.get("rationale")
            if charter.post_content == "proposal_plus_rationale" and rationale:
                blocks += [f"Rationale: {str(rationale)[:RATIONALE_DISPLAY_CAP]}"]
            blocks += [""]
    blocks += [ADOPT_POLICY_TEXT[charter.adopt_policy], ""]
    if charter.post_content == "proposal_plus_rationale":
        blocks += ['Reply with JSON only: {"output": [[...], [...]], '
                   '"rationale": "<at most 60 tokens>"}. No prose outside the '
                   "JSON, no code fences."]
    else:
        blocks += ['Reply with JSON only: {"output": [[...], [...]]}. No prose, '
                   "no code fences, no explanation."]
    return "\n".join(blocks)


def render_charter_round1_prompt(task: ArcTask, charter: Charter) -> str:
    """Round 1 is blind in every charter; rationale-posting charters are asked
    for the rationale field so round 2 has something to show."""
    base = render_arc_prompt(task, mode="test_only").rstrip()
    if charter.post_content == "proposal_plus_rationale":
        marker = 'Reply with JSON only: {"output": [[...], [...]]}'
        replacement = ('Reply with JSON only: {"output": [[...], [...]], '
                       '"rationale": "<at most 60 tokens>"}')
        if marker not in base:  # fail closed: never silently drop the gene
            raise ValueError("round-1 prompt marker not found; "
                             "render_arc_prompt wording changed")
        base = base.replace(marker, replacement)
    return base


def board_source_round(charter: Charter, current_round: int) -> int:
    """Which round's proposals a board round shows.

    after_R1: every board round anchors to ROUND-1 proposals (pre-convergence
    diversity). every_round: each board round shows the latest proposals.
    """
    if charter.consult_board == "after_R1":
        return 1
    return current_round - 1


def worker_effort(charter: Charter, phase: str, base_effort: str) -> str:
    if phase == "board" and charter.revise_effort == "escalate_to_high":
        return "high"
    return base_effort


def calls_per_task(charter: Charter, workers: int = 5) -> int:
    return workers * (1 + effective_board_rounds(charter))


# --------------------------------------------------------------------------
# the blind constructor
# --------------------------------------------------------------------------

@dataclass
class ConstructorInput:
    """Everything the constructor may see. Deliberately blind: genome dicts
    and fitness RANKS only -- no task text, no grids, no raw scores."""
    genomes: list[dict[str, str]]
    ranks: list[int]  # ranks[i] = 0 for best ... n-1 for worst


def random_charter(rng: random.Random) -> Charter:
    return Charter(**{gene: rng.choice(alleles)
                      for gene, alleles in CHARTER_GENES.items()})


def _mutate(charter: Charter, rng: random.Random) -> Charter:
    gene = rng.choice(GENE_ORDER)
    current = getattr(charter, gene)
    alleles = [a for a in CHARTER_GENES[gene] if a != current]
    payload = charter.as_dict()
    payload[gene] = rng.choice(alleles)
    return Charter.from_dict(payload)


def _crossover(a: Charter, b: Charter, rng: random.Random) -> Charter:
    point = rng.randrange(1, len(GENE_ORDER))
    payload = {}
    for index, gene in enumerate(GENE_ORDER):
        payload[gene] = getattr(a if index < point else b, gene)
    return Charter.from_dict(payload)


def construct_next_generation(
    blind: ConstructorInput, *, seed: int, survivors: int = 4,
    mutation_prob: float = 0.6, control: str | None = None,
) -> list[dict[str, str]]:
    """Truncation selection + one-point crossover + single-gene mutation.

    control="random_parents" is the selection-ablation arm: identical
    machinery, but parents are drawn uniformly at random and ranks are
    ignored entirely (elites too). Registered prediction P3: flat fitness.
    """
    rng = random.Random(seed)
    population = len(blind.genomes)
    charters = [Charter.from_dict(g) for g in blind.genomes]
    if control == "random_parents":
        parents = [rng.choice(charters) for _ in range(survivors)]
        elites = [rng.choice(charters) for _ in range(survivors)]
    elif control is None:
        by_rank = sorted(range(population), key=lambda i: blind.ranks[i])
        parents = [charters[i] for i in by_rank[:survivors]]
        elites = list(parents)
    else:
        raise ValueError(f"unknown control: {control!r}")
    offspring: list[Charter] = []
    while len(offspring) < population - survivors:
        child = _crossover(rng.choice(parents), rng.choice(parents), rng)
        if rng.random() < mutation_prob:
            child = _mutate(child, rng)
        offspring.append(child)
    return [c.as_dict() for c in elites + offspring]


def initial_population(seed: int, population: int = 12) -> list[dict[str, str]]:
    """Generation 0: random charters, with both baseline corners guaranteed
    present so the search starts no worse than the known baselines and their
    fitness is measured under identical conditions."""
    rng = random.Random(seed)
    charters = [baseline_ensemble_charter(), baseline_alwayslook_charter()]
    while len(charters) < population:
        charters.append(random_charter(rng))
    return [c.as_dict() for c in charters]


# --------------------------------------------------------------------------
# fitness (registered in TASK-069 section 4)
# --------------------------------------------------------------------------

TOKEN_PENALTY_PER_TOKEN = 1e-6  # 0.03 fitness per ~30k-token board round


def charter_fitness(mean_exact: float, mean_tokens_per_task: float) -> float:
    return mean_exact - TOKEN_PENALTY_PER_TOKEN * mean_tokens_per_task


def price_bookkeeping(
    genomes: list[dict[str, str]], fitnesses: list[float],
    next_genomes: list[dict[str, str]]) -> dict[str, Any]:
    """Per-gene, per-allele: covariance(fitness, allele indicator) this
    generation, and the realized allele-frequency change into the next.
    The exhibit that separates selection from drift (TASK-069 section 5.3)."""
    n = len(genomes)
    mean_fit = sum(fitnesses) / n
    out: dict[str, Any] = {}
    for gene, alleles in CHARTER_GENES.items():
        gene_stats = {}
        for allele in alleles:
            indicator = [1.0 if g[gene] == allele else 0.0 for g in genomes]
            freq = sum(indicator) / n
            cov = sum((ind - freq) * (fit - mean_fit)
                      for ind, fit in zip(indicator, fitnesses)) / n
            next_freq = sum(1 for g in next_genomes if g[gene] == allele) / len(next_genomes)
            gene_stats[allele] = {
                "freq": round(freq, 4), "next_freq": round(next_freq, 4),
                "delta_freq": round(next_freq - freq, 4),
                "cov_fitness": round(cov, 6),
            }
        out[gene] = gene_stats
    return out
