"""Offline checks of the deeper condition; no provider or reserved task reads."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest

from evo_blackboard.experiments import cooperation_study as study
from evo_blackboard.experiments.cooperation_data import assert_disjoint, digest, load_partition
from evo_blackboard.genomes.cooperation import CooperationConfig, PublicProblem, SealedProblem
from evo_blackboard.tests.test_cooperation_study import stub_episode


def deep_config() -> CooperationConfig:
    return study.load_config(Path(__file__).resolve().parents[1] /
        "configs/cooperation/graph_gemma4b_v1_2_deep_v1.toml")


def test_deep_condition_cli_only_plans_without_loading_benchmarks(monkeypatch, capsys, tmp_path):
    path = Path(__file__).resolve().parents[1] / "configs/cooperation/graph_gemma4b_v1_2_deep_v1.toml"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["cooperation_study", "--config", str(path)])
    def forbidden(*args, **kwargs):
        pytest.fail("static plan entered execution or loaded benchmark contents")
    monkeypatch.setattr(study, "execute_phase", forbidden)
    monkeypatch.setattr(study, "load_partition", forbidden)
    monkeypatch.setattr(study, "_make_live_client", forbidden)
    study.main()
    assert json.loads(capsys.readouterr().out) == study.study_plan(deep_config())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("nodes", [7, 8, 10, 12, 16, 20])
def test_deep_development_partitions_are_unique_at_every_calibration_size(tmp_path, nodes):
    cfg = deep_config()
    # Validate the larger selection set without materializing final/transfer.
    partitions = [load_partition(cfg, part, root=tmp_path, graph_nodes=nodes)
                  for part in ("calibration", "evolution", "validation")]
    assert_disjoint(partitions)
    assert [len(p) for p in partitions] == [cfg.dataset.calibration_count,
        cfg.dataset.evolution_count, cfg.dataset.validation_count]


def test_deep_search_evaluates_balanced_batches_and_all_validation_candidates(tmp_path, monkeypatch):
    cfg = deep_config()
    loaded = []
    def synthetic_partition(config, partition, **kwargs):
        assert partition in {"calibration", "evolution", "validation"}, "reserved set opened"
        loaded.append(partition)
        return [SealedProblem(public=PublicProblem(problem_id=f"{partition}_{i}",
            family="graph_coloring", payload={"nodes": ["a", "b", "c"],
                "edges": [["a", "b"]], "color_count": 3}),
            partition=partition, source_fingerprint=digest([partition, i]))
            for i in range(getattr(config.dataset, f"{partition}_count"))]
    observed = defaultdict(list)
    def observe(config, problem, institution, *, label, replicate, seed, **kwargs):
        observed[replicate, label].append((problem.public.problem_id, seed))
        assert institution.workers == cfg.workers
        assert config.token_budget == cfg.token_budget
        return stub_episode(config, problem, institution, label=label, replicate=replicate, seed=seed)
    publications = []
    monkeypatch.setattr(study, "load_partition", synthetic_partition)
    monkeypatch.setattr(study, "_episode_row", observe)
    # Test the full search dimensions in memory, not thousands of episode I/O operations.
    monkeypatch.setattr(study, "_write_json", lambda path, *a, **k: publications.append(path.name))
    result = study._evolve(cfg, client=object(), root=tmp_path, directory=tmp_path,
                           manifest={}, calibration={"selected_level": 8})
    assert set(loaded) == {"calibration", "evolution", "validation"}
    assert result["final_set_opened"] is False
    scopes = ("full", "topology", "topology_schedule", "random_parents")
    for replicate in range(cfg.search.replicates):
        for generation in range(cfg.search.generations):
            batch = None
            for individual in range(cfg.search.population):
                reference = observed[replicate, f"full_g{generation}_i{individual}"]
                tasks = {task for task, _ in reference}
                assert len(reference) == len(tasks) == cfg.search.tasks_per_generation
                if batch is None:
                    batch = tasks
                assert tasks == batch
                for arm in scopes:
                    # Matched tasks and episode seeds across all four search arms.
                    assert sorted(observed[replicate, f"{arm}_g{generation}_i{individual}"]) == sorted(reference)
        validation = {label: rows for (r, label), rows in observed.items()
                      if r == replicate and label.startswith("validation_")}
        assert len(validation) == 5 * cfg.search.population + 6
        shared = None
        for rows in validation.values():
            assert len(rows) == len(set(rows)) == cfg.dataset.validation_count
            if shared is None:
                shared = set(rows)
            assert set(rows) == shared
    bounds = study.study_plan(cfg)["episode_upper_bounds"]
    assert sum(len(rows) for (_, label), rows in observed.items()
               if not label.startswith("validation_")) == bounds["evolution"]
    assert sum(len(rows) for (_, label), rows in observed.items()
               if label.startswith("validation_")) == bounds["validation"]
    expected_generations = cfg.search.replicates * len(scopes) * cfg.search.generations
    assert len(result["history"]) == len(set(publications)) == expected_generations
    assert len(result["replicates"]) == cfg.search.replicates
    for generation in result["history"]:
        assert set(generation["constructor_input"]) == {"genomes", "ranks"}
        assert len(generation["next_genomes"]) == cfg.search.population
