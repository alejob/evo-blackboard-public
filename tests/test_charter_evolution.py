"""TASK-069 G1 gate: offline unit tests for charter rendering, the blind
constructor, canonicalization, and the bookkeeping."""
from __future__ import annotations

import random

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.charter_evolution import (
    ADOPT_POLICY_TEXT, CHARTER_GENES, Charter, ConstructorInput,
    baseline_alwayslook_charter, baseline_ensemble_charter,
    board_source_round, calls_per_task, canonical_phenotype, charter_fitness,
    construct_next_generation, effective_board_rounds, initial_population,
    known_target_charter, price_bookkeeping, render_charter_board_prompt,
    render_charter_round1_prompt, select_visible_peers, worker_effort)


def toy_task() -> ArcTask:
    return ArcTask(
        task_id="toy", test_index=0,
        train_pairs=[ArcPair(input=[[1]], output=[[2]])],
        test_input=[[3]], test_output=[[4]])


def charter(**overrides) -> Charter:
    base = {"consult_board": "after_R1", "board_rounds": "1",
            "post_content": "proposal_only", "read_scope": "all_peers",
            "adopt_policy": "free", "revise_effort": "same"}
    base.update(overrides)
    return Charter.from_dict(base)


# ---- canonicalization -----------------------------------------------------

def test_never_zero_or_read_none_all_mean_blind_ensemble():
    for c in (charter(consult_board="never"), charter(board_rounds="0"),
              charter(read_scope="none")):
        assert effective_board_rounds(c) == 0
        assert canonical_phenotype(c) == ("blind_ensemble",)
        assert calls_per_task(c) == 5


def test_calls_per_task_scales_with_rounds():
    assert calls_per_task(charter(board_rounds="1")) == 10
    assert calls_per_task(charter(board_rounds="2")) == 15


def test_board_source_round_semantics():
    anchored, cascading = charter(consult_board="after_R1"), charter(consult_board="every_round")
    assert board_source_round(anchored, 2) == 1
    assert board_source_round(anchored, 3) == 1      # always the round-1 diversity
    assert board_source_round(cascading, 2) == 1
    assert board_source_round(cascading, 3) == 2     # latest proposals


# ---- rendering ------------------------------------------------------------

def test_adopt_policy_text_reaches_the_prompt():
    props = [{"slot": 1, "grid": [[4]], "rationale": None}]
    for policy, text in ADOPT_POLICY_TEXT.items():
        prompt = render_charter_board_prompt(toy_task(), props, charter(adopt_policy=policy))
        assert text in prompt


def test_rationale_shown_only_under_rationale_gene():
    props = [{"slot": 1, "grid": [[4]], "rationale": "the rule is add one"}]
    with_r = render_charter_board_prompt(
        toy_task(), props, charter(post_content="proposal_plus_rationale"))
    without = render_charter_board_prompt(toy_task(), props, charter())
    assert "the rule is add one" in with_r
    assert "the rule is add one" not in without
    assert '"rationale"' in with_r and '"rationale"' not in without


def test_round1_prompt_asks_for_rationale_only_when_gene_set():
    plain = render_charter_round1_prompt(toy_task(), charter())
    rat = render_charter_round1_prompt(
        toy_task(), charter(post_content="proposal_plus_rationale"))
    assert '"rationale"' not in plain
    assert '"rationale"' in rat


def test_board_prompt_carries_no_counts_or_provenance():
    props = [{"slot": i, "grid": [[4]], "rationale": None} for i in range(4)]
    prompt = render_charter_board_prompt(toy_task(), props, charter())
    for forbidden in ("vote", "score", "worker 0", "seed", "majority"):
        assert forbidden not in prompt.lower()


def test_read_scope_random_2_shows_at_most_two_peers_and_never_self():
    props = [{"slot": i, "grid": [[i]], "rationale": None} for i in range(5)]
    rng = random.Random(7)
    visible = select_visible_peers(props, 3, charter(read_scope="random_2"), rng)
    assert len(visible) == 2
    assert all(p["slot"] != 3 for p in visible)
    all_vis = select_visible_peers(props, 3, charter(), rng)
    assert len(all_vis) == 4 and all(p["slot"] != 3 for p in all_vis)


def test_worker_effort_escalation_applies_to_board_phase_only():
    esc = charter(revise_effort="escalate_to_high")
    assert worker_effort(esc, "board", "medium") == "high"
    assert worker_effort(esc, "blind", "medium") == "medium"
    assert worker_effort(charter(), "board", "medium") == "medium"


# ---- the blind constructor ------------------------------------------------

def test_constructor_input_is_blind_by_construction():
    assert set(ConstructorInput.__dataclass_fields__) == {"genomes", "ranks"}


def test_constructor_is_deterministic_and_preserves_population():
    genomes = initial_population(41001, 12)
    ranks = list(range(12))
    a = construct_next_generation(ConstructorInput(genomes, ranks), seed=5)
    b = construct_next_generation(ConstructorInput(genomes, ranks), seed=5)
    c = construct_next_generation(ConstructorInput(genomes, ranks), seed=6)
    assert a == b and a != c and len(a) == 12
    for genome in a:
        for gene, allele in genome.items():
            assert allele in CHARTER_GENES[gene]


def test_selection_keeps_top_ranked_as_elites():
    genomes = initial_population(41001, 12)
    ranks = list(range(12))  # genome 0 is best
    out = construct_next_generation(ConstructorInput(genomes, ranks), seed=5, survivors=4)
    assert out[:4] == genomes[:4]


def test_random_parents_control_ignores_ranks():
    genomes = initial_population(41001, 12)
    best_first = construct_next_generation(
        ConstructorInput(genomes, list(range(12))), seed=5, control="random_parents")
    best_last = construct_next_generation(
        ConstructorInput(genomes, list(range(11, -1, -1))), seed=5,
        control="random_parents")
    assert best_first == best_last  # ranks cannot influence the ablation arm


def test_initial_population_contains_both_baseline_corners():
    genomes = initial_population(41001, 12)
    assert baseline_ensemble_charter().as_dict() in genomes
    assert baseline_alwayslook_charter().as_dict() in genomes
    assert len(genomes) == 12


def test_known_target_is_a_legal_charter():
    target = known_target_charter()
    assert effective_board_rounds(target) == 1
    assert target.adopt_policy == "verify_first"


# ---- fitness and bookkeeping ---------------------------------------------

def test_fitness_penalty_prices_a_board_round_at_three_points():
    blind = charter_fitness(0.50, 30_000)
    boarded = charter_fitness(0.50, 60_000)
    assert blind - boarded == pytest.approx(0.03)


def test_price_bookkeeping_frequencies_and_covariance_sign():
    good = charter(adopt_policy="verify_first").as_dict()
    bad = charter(adopt_policy="free").as_dict()
    genomes = [good, good, bad, bad]
    fitnesses = [1.0, 1.0, 0.0, 0.0]
    next_genomes = [good, good, good, bad]
    price = price_bookkeeping(genomes, fitnesses, next_genomes)
    stats = price["adopt_policy"]["verify_first"]
    assert stats["freq"] == 0.5 and stats["next_freq"] == 0.75
    assert stats["delta_freq"] == 0.25
    assert stats["cov_fitness"] > 0
    assert price["adopt_policy"]["free"]["cov_fitness"] < 0
