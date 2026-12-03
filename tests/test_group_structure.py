"""Offline tests for the exploratory A3 group-structure genome and runner."""
from __future__ import annotations

import json, pathlib, random

import pytest

from evo_blackboard.benchmarks.arc_agi import ArcPair, ArcTask
from evo_blackboard.experiments.group_structure import (
    BUDGET, GENE_ORDER, NEUTRAL_MARKER, STRUCTURE_GENES, ConstructorInput, Structure,
    allele_frequencies, canonical_phenotype, construct_next_generation, final_answer,
    genotype_key, hand_written_structure, initial_population, pure_sampling_structure,
    render_deliberator_prompt, render_proposer_prompt, select_visible, visible_count)
from scripts.group_structure_evolution import FakeModel, draw_pools, evaluate, ranks_from_memory


def toy(name="toy") -> ArcTask:
    return ArcTask(task_id=name, test_index=0, train_pairs=[ArcPair(input=[[1]], output=[[2]])],
                   test_input=[[3]], test_output=[[4]])


def s(**o) -> Structure:
    d = hand_written_structure().as_dict(); d.update(o); return Structure.from_dict(d)


def test_every_structure_spends_exactly_the_budget():
    for p in STRUCTURE_GENES["proposers"]:
        x = s(proposers=p)
        assert x.n_proposers + x.n_deliberators == BUDGET
    assert hand_written_structure().n_deliberators == 5 and pure_sampling_structure().n_deliberators == 0


def test_illegal_alleles_are_rejected():
    with pytest.raises(ValueError):
        s(proposers="7")


def test_pure_sampling_makes_every_other_gene_inert():
    a = s(proposers="10", read_scope="two", final_vote="deliberators", adopt_policy="verify_first")
    assert canonical_phenotype(a) == canonical_phenotype(pure_sampling_structure())
    assert genotype_key(a.as_dict()) == genotype_key(pure_sampling_structure().as_dict())


def test_visible_counts_and_subset_come_from_the_posted_proposals_only():
    props = [{"slot": i, "grid": [[i]]} for i in range(BUDGET)]
    for p, scope, n in (("8", "all", 8), ("8", "half", 4), ("5", "half", 3), ("2", "two", 2), ("6", "two", 2)):
        x = s(proposers=p, read_scope=scope)
        v = select_visible(props, x, random.Random(1))
        assert len(v) == n == visible_count(x) and all(q["slot"] < int(p) for q in v)


def test_final_vote_rules_and_tie_break_toward_deliberators():
    x = s(proposers="8", final_vote="deliberators")
    assert final_answer(x, [[[1]]] * 8, [[[2]], [[2]]])[0] == [[2]]
    y = s(proposers="8", final_vote="everyone")
    assert final_answer(y, [[[1]]] * 8, [[[2]], [[2]]])[0] == [[1]]          # 8 proposers outvote 2
    z = s(proposers="2", final_vote="everyone")
    assert final_answer(z, [[[1]], [[1]]], [[[2]], [[2]]] + [[[3]]] * 6)[0] == [[3]]
    tie = s(proposers="8", final_vote="everyone")
    assert final_answer(tie, [[[1]]] * 2 + [None] * 6, [[[2]], [[2]]])[0] == [[2]]  # tie goes to the earlier (deliberator) vote
    assert final_answer(pure_sampling_structure(), [[[1]]] * 6 + [[[2]]] * 4, [])[0] == [[1]]


def test_prompts_show_only_what_the_genes_allow():
    props = [{"slot": 0, "grid": [[4]], "rationale": "add one", "confidence": "high"}]
    bare = render_deliberator_prompt(toy(), props, s(post_content="proposal"))
    full = render_deliberator_prompt(toy(), props, s(post_content="proposal_rationale_confidence"))
    assert "add one" not in bare and "add one" in full and "Stated confidence: high" in full
    assert '"rationale"' in render_proposer_prompt(toy()) and '"confidence"' in render_proposer_prompt(toy())
    for bad in ("vote", "score", "majority", "seed"):
        assert bad not in full.lower()


def test_constructor_is_blind_deterministic_and_control_ignores_ranks():
    assert set(ConstructorInput.__dataclass_fields__) == {"genomes", "ranks"}
    g = initial_population(71001, 12)
    assert hand_written_structure().as_dict() in g and pure_sampling_structure().as_dict() in g
    a = construct_next_generation(ConstructorInput(g, list(range(12))), seed=5)
    assert a == construct_next_generation(ConstructorInput(g, list(range(12))), seed=5) and a[:4] == g[:4]
    for x in a:
        Structure.from_dict(x)
    r1 = construct_next_generation(ConstructorInput(g, list(range(12))), seed=5, control="random_parents")
    r2 = construct_next_generation(ConstructorInput(g, list(range(11, -1, -1))), seed=5, control="random_parents")
    assert r1 == r2


def test_ranks_pool_across_generations_and_put_distinct_genotypes_first():
    a, b = hand_written_structure().as_dict(), s(read_scope="two").as_dict()
    memory = {genotype_key(a): [True] * 30 + [False] * 10, genotype_key(b): [True] * 10 + [False] * 30}
    ranks, stats = ranks_from_memory([a, a, b], memory)
    assert ranks == [0, 2, 1]                    # the duplicate of the leader ranks after the distinct runner-up
    assert stats[0]["pooled_n"] == 40 and abs(stats[0]["pooled_accuracy"] - 0.75) < 1e-9


def test_common_random_numbers_and_reconciliation_in_fake_mode():
    tasks = [toy("a"), toy("b")]
    calls: list[dict] = []
    pools = draw_pools(FakeModel(), tasks, 2, seed=1, stage="g0", effort="medium", calls_log=calls, concurrency=4)
    assert len(pools) == 4 and all(len(p) == BUDGET for p in pools.values())
    entries = [("selection", 0, hand_written_structure().as_dict()), ("selection", 1, pure_sampling_structure().as_dict()),
               ("random_parents", 0, s(proposers="8", read_scope="half").as_dict())]
    rows = evaluate(FakeModel(), {t.problem_id: t for t in tasks}, pools, entries, seed=1, stage="g0",
                    effort="medium", calls_log=calls, concurrency=4)
    assert len(rows) == 3 * 4
    assert {r["deliberator_calls"] for r in rows if r["genome"]["proposers"] == "10"} == {0}
    expected = len(pools) * BUDGET + sum(r["deliberator_calls"] for r in rows)
    assert expected == len([c for c in calls if not c.get("is_retry_source")]) == 40 + 4 * 5 + 4 * 2
    seen = {(c["arm"], c["problem_id"], c["rep"]): c["visible_slots"] for c in calls if c["phase"] == "deliberate"}
    assert all(max(v) < 8 for k, v in seen.items() if k[0] == "random_parents")


def test_allele_frequencies_use_the_canonical_phenotype():
    fr = allele_frequencies([pure_sampling_structure().as_dict(), hand_written_structure().as_dict()])
    assert fr["read_scope"]["n/a"] == 0.5 and fr["proposers"]["10"] == 0.5
    assert NEUTRAL_MARKER in GENE_ORDER


def test_default_start_is_unchanged_and_voters_start_is_all_pure_voting():
    from evo_blackboard.experiments.group_structure import INITIAL_STARTS
    assert INITIAL_STARTS == ("default", "voters")
    assert initial_population(71001, 12) == initial_population(71001, 12, start="default")
    assert initial_population(71001, 12)[:2] == [hand_written_structure().as_dict(), pure_sampling_structure().as_dict()]
    v = initial_population(93001, 12, start="voters")
    assert len(v) == 12 and all(g["proposers"] == "10" for g in v)
    assert len({genotype_key(g) for g in v}) == 1                      # one canonical genotype
    assert len({tuple(sorted(g.items())) for g in v}) > 1              # but varied inert genes
    assert v == initial_population(93001, 12, start="voters")
    with pytest.raises(ValueError):
        initial_population(1, 12, start="other")


def test_fitness_only_ranking_lets_one_genotype_fill_elites_and_default_ranking_is_unchanged():
    # A10/A7: opt-in ranking by pooled accuracy only. Four copies of the best genotype take the top four ranks;
    # the default (distinct genotypes first) still spreads the first ranks across distinct genotypes.
    from scripts.group_structure_evolution import ranks_fitness_only, ranks_from_memory
    from evo_blackboard.experiments.group_structure import genotype_key
    voter = {"proposers": "10", "read_scope": "all", "final_vote": "deliberators", "post_content": "proposal", "adopt_policy": "free"}
    board = {"proposers": "5", "read_scope": "all", "final_vote": "deliberators", "post_content": "proposal", "adopt_policy": "free"}
    other = {**board, "read_scope": "two"}
    genomes = [dict(voter) for _ in range(4)] + [dict(board), dict(other)]
    memory = {genotype_key(voter): [True] * 9 + [False], genotype_key(board): [True] * 6 + [False] * 4,
              genotype_key(other): [True] * 5 + [False] * 5}
    fit, _ = ranks_fitness_only(genomes, memory)
    assert sorted(fit[:4]) == [0, 1, 2, 3]
    default, _ = ranks_from_memory(genomes, memory)
    assert sorted(default[i] for i in (0, 4, 5)) == [0, 1, 2]


def test_current_generation_ranking_uses_only_this_generation_and_breaks_ties_toward_incumbents():
    # A11: a new genotype with a lucky history cannot outrank the incumbent unless it scores higher on this
    # generation's shared pools; an exact tie goes to the genotype with more evaluations.
    from scripts.group_structure_evolution import ranks_current_generation
    from evo_blackboard.experiments.group_structure import genotype_key
    voter = {"proposers": "10", "read_scope": "all", "final_vote": "deliberators", "post_content": "proposal", "adopt_policy": "free"}
    board = {"proposers": "5", "read_scope": "all", "final_vote": "deliberators", "post_content": "proposal", "adopt_policy": "free"}
    kv, kb = genotype_key(voter), genotype_key(board)
    genomes = [dict(voter), dict(board)]
    memory = {kv: [True] * 40 + [False] * 60, kb: [True] * 9 + [False] * 3}   # the board's pooled history looks better
    tie = [{"genotype": kv, "correct": c} for c in (True, False)] + [{"genotype": kb, "correct": c} for c in (True, False)]
    ranks, stats = ranks_current_generation(genomes, memory, tie)
    assert ranks == [0, 1] and stats[1]["pooled_accuracy"] == 0.75
    better = [{"genotype": kv, "correct": False}, {"genotype": kb, "correct": True}]
    assert ranks_current_generation(genomes, memory, better)[0] == [1, 0]


def test_scaled_structure_reads_the_proposer_allele_as_tenths_and_default_size_is_untouched():
    # A13: --agents 25 keeps the genome and maps proposer alleles 10, 8, 6, 5, 4, 2 to 25, 20, 15, 13, 10, 5.
    from scripts.group_structure_evolution import ScaledStructure, sized
    from evo_blackboard.experiments.group_structure import Structure, final_answer, visible_count
    expect = {"10": 25, "8": 20, "6": 15, "5": 13, "4": 10, "2": 5}
    for allele, n in expect.items():
        s = ScaledStructure(Structure(allele, "all", "deliberators", "proposal", "free"), 25)
        assert (s.n_proposers, s.n_deliberators) == (n, 25 - n)
    base = Structure("5", "half", "everyone", "proposal", "free")
    assert sized(base, 10) is base
    s = sized(base, 25)
    assert visible_count(s) == 7 and s.as_dict() == base.as_dict()
    grids = [[[1]]] * 13 + [[[2]]] * 12
    assert final_answer(s, grids, [[[2]]] * 12)[0] == [[1]]   # everyone votes: 13 proposers outvote 12 deliberators


def test_live_model_sampling_defaults_unchanged_and_opt_in_passed(monkeypatch):
    """A16: LiveModel sends temperature 0.0 / top_p 1.0 by default (every earlier run); the opt-in values reach the client."""
    from scripts.group_structure_evolution import LiveModel
    sent = []

    class Stub:
        def complete_response(self, prompt, **kw):
            sent.append(kw)
            return type("C", (), {"text": "{}", "prompt_tokens": 1, "completion_tokens": 1})()

    for args, want in (((), (0.0, 1.0)), ((1.0, 0.95), (1.0, 0.95))):
        m = LiveModel("x/y", 100, None, *args)
        m.client = Stub()
        m.complete(None, "p", 7, {}, "medium")
        assert (sent[-1]["temperature"], sent[-1]["top_p"]) == want
        assert "provider_routing" not in sent[-1]


def test_live_model_local_server_options_default_to_openrouter(monkeypatch):
    """A16: endpoint/api_key_env/extra_body default to the OpenRouter values every earlier run used."""
    from scripts.group_structure_evolution import LiveModel
    m = LiveModel("x/y", 100)
    assert m.client.endpoint == "https://openrouter.ai/api/v1/chat/completions" and m.client.api_key_env == "OPENROUTER_API_KEY"
    m = LiveModel("x/y", 100, None, 1.0, 1.0, endpoint="http://localhost:8000/v1/chat/completions", api_key_env="LOCAL_KEY",
                  extra_body={"reasoning": None})
    assert m.client.endpoint.startswith("http://localhost") and m.client.api_key_env == "LOCAL_KEY"
    sent = []

    class Stub:
        def complete_response(self, prompt, **kw):
            sent.append(kw)
            return type("C", (), {"text": "{}", "prompt_tokens": 1, "completion_tokens": 1})()

    m.client = Stub(); m.complete(None, "p", 7, {}, "medium")
    assert sent[-1]["extra_body"] == {"reasoning": None}
    m2 = LiveModel("x/y", 100); m2.client = Stub(); m2.complete(None, "p", 7, {}, "medium")
    assert "extra_body" not in sent[-1]


def test_local_server_runs_refuse_temperature_zero():
    """A16 guard: --endpoint at temperature 0 stops before any call; temperature 1.0, the override, or no endpoint pass."""
    from scripts.group_structure_evolution import check_local_sampling
    with pytest.raises(SystemExit):
        check_local_sampling("http://localhost:8000/v1/chat/completions", 0.0, False)
    check_local_sampling("http://localhost:8000/v1/chat/completions", 1.0, False)
    check_local_sampling("http://localhost:8000/v1/chat/completions", 0.0, True)
    check_local_sampling(None, 0.0, False)


@pytest.mark.parametrize("script,extra", [
    ("scripts/a10/solo_calibrate.py", ["--pool", "scripts/a16/screen_pool.json", "--skip-arc2"]),
    ("scripts/a12/curve_n.py", ["--seed", "1", "--split", "scripts/a10/split_hill12.json"]),
    ("scripts/group_structure_evolution.py", ["--replicate-seed", "1", "--split", "scripts/a10/split_hill12.json"]),
])
def test_scripts_apply_the_temperature_guard(script, extra, tmp_path):
    import subprocess, sys
    cmd = [sys.executable, script, "--mode", "fake", "--endpoint", "http://localhost:9/v1/chat/completions",
           "--out", str(tmp_path / "x"), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=pathlib.Path(__file__).resolve().parents[1], timeout=120)
    assert r.returncode != 0 and "temperature 0" in (r.stderr + r.stdout)
