"""TASK-071 G1 gate: offline tests for the board-rules genome, rendering,
skip logic, blind constructor, and the stratified split."""
from __future__ import annotations

import json, pathlib, random

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.board_rules import (
    ADOPT_POLICY_TEXT, BOARD_GENES, CONFIRMATORY_GENES, EXPLORATORY_GENES, BoardRules,
    ConstructorInput, allele_frequencies, canonical_phenotype,
    board_source_round, construct_next_generation, hand_written_board, initial_population,
    max_calls_per_task, planned_board_rounds, render_board_prompt, render_round1_prompt,
    response_schema, select_visible_peers, task069_winner_43001, unanimous, worker_effort)


def toy() -> ArcTask:
    return ArcTask(task_id="toy", test_index=0, train_pairs=[ArcPair(input=[[1]], output=[[2]])],
                   test_input=[[3]], test_output=[[4]])


def rules(**o) -> BoardRules:
    d = hand_written_board().as_dict(); d.update(o); return BoardRules.from_dict(d)


def test_reference_corners_are_legal_and_distinct():
    assert hand_written_board() != task069_winner_43001()
    for r in (hand_written_board(), task069_winner_43001()):
        BoardRules.from_dict(r.as_dict())


def test_skip_when_unanimous_only_under_that_gene():
    g = [[[4]]] * 5
    assert unanimous(g)
    assert planned_board_rounds(rules(revise_when="only_if_disagreement"), g) == 0
    assert planned_board_rounds(rules(revise_when="always"), g) == 1
    assert planned_board_rounds(rules(revise_when="only_if_disagreement", board_rounds="2"),
                                [[[4]], [[5]], [[4]], [[4]], [[4]]]) == 2
    assert not unanimous([[[4]], None, [[4]], [[4]], [[4]]])  # an unreadable grid breaks unanimity


def test_max_calls_and_expected_calls_are_reconcilable():
    assert max_calls_per_task(rules(board_rounds="1")) == 10
    assert max_calls_per_task(rules(board_rounds="2")) == 15


def test_anchoring_semantics():
    assert board_source_round(rules(anchoring="after_R1"), 3) == 1
    assert board_source_round(rules(anchoring="every_round"), 3) == 2


def test_schema_and_reply_instruction_follow_post_content():
    t = toy()
    for pc, keys in (("proposal", {"output"}), ("proposal_rationale", {"output", "rationale"}),
                     ("proposal_rationale_confidence", {"output", "rationale", "confidence"})):
        s = response_schema(t, rules(post_content=pc))
        assert set(s["properties"]) == keys and set(s["required"]) == keys
        p = render_round1_prompt(t, rules(post_content=pc))
        assert ('"rationale"' in p) == ("rationale" in keys)
        assert ('"confidence"' in p) == ("confidence" in keys)


def test_board_prompt_shows_rationale_and_confidence_only_when_genes_say_so():
    props = [{"slot": 1, "grid": [[4]], "rationale": "add one", "confidence": "high"}]
    p0 = render_board_prompt(toy(), props, rules(post_content="proposal"))
    p1 = render_board_prompt(toy(), props, rules(post_content="proposal_rationale"))
    p2 = render_board_prompt(toy(), props, rules(post_content="proposal_rationale_confidence"))
    assert "add one" not in p0 and "Stated confidence" not in p0
    assert "add one" in p1 and "Stated confidence" not in p1
    assert "add one" in p2 and "Stated confidence: high" in p2


def test_board_prompt_has_no_counts_provenance_or_scores():
    props = [{"slot": i, "grid": [[4]], "rationale": None, "confidence": None} for i in range(4)]
    p = render_board_prompt(toy(), props, rules()).lower()
    for bad in ("vote", "score", "worker 0", "seed", "majority"):
        assert bad not in p


def test_adopt_policy_text_reaches_prompt():
    props = [{"slot": 1, "grid": [[4]]}]
    for pol, txt in ADOPT_POLICY_TEXT.items():
        assert txt in render_board_prompt(toy(), props, rules(adopt_policy=pol))


def test_read_scope_sizes_and_never_self():
    props = [{"slot": i, "grid": [[i]]} for i in range(5)]
    rng = random.Random(3)
    for scope, k in (("all_peers", 4), ("random_2", 2), ("random_1", 1)):
        v = select_visible_peers(props, 2, rules(read_scope=scope), rng)
        assert len(v) == k and all(x["slot"] != 2 for x in v)


def test_effort_is_frozen_unless_the_heldout_override_is_given():
    r = rules()
    assert worker_effort(r, "board", "medium") == "medium"
    assert worker_effort(r, "board", "medium", revision_effort="high") == "high"
    assert worker_effort(r, "blind", "medium", revision_effort="high") == "medium"
    assert "revise_effort" not in BOARD_GENES  # amendment A2: compute is not a gene


def test_pilot_records_with_the_retired_gene_still_load():
    d = hand_written_board().as_dict(); d["revise_effort"] = "escalate_to_high"
    assert BoardRules.from_dict(d) == hand_written_board()


def test_canonical_phenotype_makes_anchoring_inert_with_one_round():
    a = rules(board_rounds="1", anchoring="after_R1"); b = rules(board_rounds="1", anchoring="every_round")
    assert canonical_phenotype(a) == canonical_phenotype(b)
    assert canonical_phenotype(rules(board_rounds="2", anchoring="after_R1")) != \
           canonical_phenotype(rules(board_rounds="2", anchoring="every_round"))


def test_confirmatory_and_exploratory_genes_partition_the_genome():
    assert set(CONFIRMATORY_GENES) | set(EXPLORATORY_GENES) == set(BOARD_GENES)
    assert not set(CONFIRMATORY_GENES) & set(EXPLORATORY_GENES)
    assert set(CONFIRMATORY_GENES) == {"adopt_policy", "revise_when"}


def test_constructor_blind_deterministic_and_valid():
    assert set(ConstructorInput.__dataclass_fields__) == {"genomes", "ranks"}
    g = initial_population(51001, 12)
    a = construct_next_generation(ConstructorInput(g, list(range(12))), seed=5)
    b = construct_next_generation(ConstructorInput(g, list(range(12))), seed=5)
    assert a == b and len(a) == 12 and a[:4] == g[:4]
    for x in a:
        for gene, allele in x.items():
            assert allele in BOARD_GENES[gene]
    r1 = construct_next_generation(ConstructorInput(g, list(range(12))), seed=5, control="random_parents")
    r2 = construct_next_generation(ConstructorInput(g, list(range(11, -1, -1))), seed=5, control="random_parents")
    assert r1 == r2  # ranks cannot influence the ablation arm


def test_initial_population_contains_both_reference_corners():
    g = initial_population(51001, 12)
    assert hand_written_board().as_dict() in g and task069_winner_43001().as_dict() in g


def test_allele_frequencies_sum_to_one():
    fr = allele_frequencies(initial_population(51001, 12))
    for gene, d in fr.items():
        assert abs(sum(d.values()) - 1.0) < 1e-9


def test_registered_split_is_stratified_and_disjoint():
    p = pathlib.Path(__file__).resolve().parents[1] / "docs/task071_data/split_seed20260909.json"
    if not p.exists():
        pytest.skip("split file not built yet")
    s = json.loads(p.read_text())
    pool, held = set(s["evolution_pool"]), set(s["held_out"])
    # pool is frozen at 18; held-out is 15 registered + any A2-item-3 window
    # expansion additions, each recorded in the amendments list
    added = sum(len(a["added"]) for a in s.get("amendments", []))
    assert pool.isdisjoint(held) and len(pool) == 18 and len(held) == 15 + added
    for a in s.get("amendments", []):
        assert set(a["added"]) <= held and set(a["added"]).isdisjoint(pool)
    # every success band present in both halves where the band has >=2 tasks
    for band, ids in s["bands"].items():
        if len(ids) >= 2:
            assert any(i in pool for i in ids) and any(i in held for i in ids), band



def test_retry_once_keeps_reconciliation_and_flags_the_failed_record():
    from scripts.board_rules_evolution import run_unit

    class Flaky:
        def __init__(self): self.n = 0
        def complete(self, task, prompt, seed, want_rationale):
            self.n += 1
            if self.n == 3:      # exactly one transport failure, on the third call
                raise RuntimeError("boom")
            return json.dumps({"output": task.test_output}), 10, 5

    calls: list[dict] = []
    u = run_unit(Flaky(), toy(), rules(), seed_base=1, base_effort="medium", calls_log=calls, live=False)
    non_retry = [c for c in calls if not c.get("is_retry_source")]
    assert u["expected_calls"] == len(non_retry) == 10
    assert sum(1 for c in calls if c.get("is_retry_source")) == 1 and u["retried_calls"] == 1
    assert u["failed_calls"] == 0      # the retry succeeded, so no wrong answer was scored


def test_hand_written_board_is_byte_identical_to_the_calibration_arm():
    """TASK-071's baseline must render the same prompts as the TASK-070
    calibration arm (charter baseline_alwayslook), else the collective window
    was measured under a different protocol than the one evaluated."""
    from evo_blackboard.benchmarks.arc_agi import render_arc_prompt
    from evo_blackboard.experiments.charter_evolution import (
        baseline_alwayslook_charter, render_charter_board_prompt, render_charter_round1_prompt)
    from evo_blackboard.experiments.board_rules import hand_written_board
    t = toy()
    assert render_round1_prompt(t, hand_written_board()) == render_arc_prompt(t, mode="test_only").rstrip()
    assert render_round1_prompt(t, hand_written_board()) == render_charter_round1_prompt(t, baseline_alwayslook_charter())
    peers = [[[4]], None, [[1, 2]]]
    a = render_board_prompt(t, [{"slot": i, "grid": g, "rationale": None, "confidence": None} for i, g in enumerate(peers, 1)], hand_written_board())
    b = render_charter_board_prompt(t, [{"grid": g, "rationale": None} for g in peers], baseline_alwayslook_charter())
    assert a == b
    # and the round-1 sentence is never duplicated or glued for any rule-set
    p = render_round1_prompt(t, rules(post_content="proposal_rationale_confidence"))
    assert p.count("No prose") == 1 and "no code fences where" not in p
