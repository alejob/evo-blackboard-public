"""Study control-flow tests use stub episode rows, never model experiments."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evo_blackboard.analysis.cooperation import paired_comparison
from evo_blackboard.experiments import cooperation_study as study
from evo_blackboard.experiments.cooperation_data import digest
from evo_blackboard.genomes.cooperation import PublicProblem, SealedProblem
from evo_blackboard.tests.test_cooperation_protocol import configuration


def fixture_partition(partition):
    return [SealedProblem(public=PublicProblem(problem_id=f"{partition}_{i}", family="arc_agi_1",
        payload={"train": [{"input": [[i]], "output": [[i]]}], "test_inputs": [[[i]]]}),
        answers=[[[i]]], partition=partition, source_fingerprint=digest([partition, i])) for i in range(2)]


def stub_episode(config, problem, institution, *, label, replicate, seed, **kwargs):
    exact = len(institution.edges) > 0
    return {"problem_id": problem.public.problem_id, "arm": label, "replicate": replicate,
        "tokens": 500, "calls": 1, "invalid_calls": 0, "token_budget": config.token_budget,
        "exact": exact, "certified": exact, "institution": institution.model_dump(),
        "metrics": {"best_public_score": 1.0, "cross_worker_improvements": int(exact),
                    "selected_lineage_workers": 2, "public_pass_calls": 1}}


def test_phase_evolution_never_loads_final_and_freezes_selected_genomes(tmp_path, monkeypatch):
    loaded = []
    def loader(config, partition, **kwargs):
        loaded.append(partition)
        assert partition != "final"
        return fixture_partition(partition)
    monkeypatch.setattr(study, "load_partition", loader)
    monkeypatch.setattr(study, "_episode_row", stub_episode)
    result = study._evolve(configuration(), client=object(), root=tmp_path,
        directory=tmp_path, manifest={}, calibration={"selected_level": 0})
    assert not result["final_set_opened"]
    assert set(loaded) == {"evolution", "validation", "calibration"}
    assert len(result["replicates"]) == 2
    for frozen in result["replicates"].values():
        assert set(frozen["genomes"]) == {"full", "topology", "topology_schedule", "random_parents", "best_static"}
        assert set(frozen["static_genomes"]) == {"ring", "star", "chain", "hierarchy", "fully_connected", "random_sparse"}
        assert frozen["champion_nominee_ids"]["generation_zero"].startswith("generation_zero_")
    for generation in result["history"]:
        assert set(generation["constructor_input"]) == {"genomes", "ranks"}


def test_final_matrix_pairs_all_controls_and_uses_frozen_no_peer_genome(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "load_partition", lambda config, partition, **k: fixture_partition(partition))
    calls = []
    def episode(config, problem, institution, **kwargs):
        calls.append((kwargs["label"], kwargs["replicate"], kwargs["seed"], institution))
        return stub_episode(config, problem, institution, **kwargs)
    monkeypatch.setattr(study, "_episode_row", episode)
    evolution = tmp_path / "evolve"
    evolution.mkdir()
    freeze = study._evolve(configuration(), client=object(), root=tmp_path,
        directory=evolution, manifest={}, calibration={"selected_level": 0})
    (tmp_path / "calibrate").mkdir()
    (tmp_path / "calibrate/summary.json").write_text(json.dumps({"problems": []}))
    evaluate = tmp_path / "evaluate"
    evaluate.mkdir()
    calls.clear()
    result = study._evaluate(configuration(), client=object(), root=tmp_path,
                             directory=evaluate, manifest={}, freeze=freeze)
    assert len(calls) == 15 * 2 * 2
    assert len(result["arms"]["final"]) == 16  # includes zero-cost best-static alias
    assert len(result["comparisons"]["final"]) == 9
    for label, replicate, seed, genome in calls:
        if label == "final_no_peer":
            matching = [g for name, r, s, g in calls if name == "final_full" and r == replicate and s == seed]
            assert matching == [genome]


def test_final_refuses_overlap_with_development(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "load_partition", lambda *a, **k: fixture_partition("final"))
    monkeypatch.setattr(study, "_episode_row", lambda *a, **k: pytest.fail("episode started on leaked task"))
    (tmp_path / "calibrate").mkdir()
    (tmp_path / "calibrate/summary.json").write_text('{"problems": []}')
    freeze = {"calibration_level": 0, "development_fingerprints": [fixture_partition("final")[0].source_fingerprint],
              "validation_fingerprints": []}
    with pytest.raises(ValueError, match="overlaps"):
        study._evaluate(configuration(), client=object(), root=tmp_path,
                        directory=tmp_path / "evaluate", manifest={}, freeze=freeze)


def test_cli_plan_does_not_construct_a_client_or_load_benchmark(tmp_path, monkeypatch, capsys):
    config = Path(__file__).resolve().parents[1] / "configs/cooperation/arc_luna_v1.toml"
    monkeypatch.setattr("sys.argv", ["cooperation_study", "--config", str(config)])
    monkeypatch.setattr(study, "execute_phase", lambda *a, **k: pytest.fail("execution from plan"))
    study.main()
    assert json.loads(capsys.readouterr().out)["execution"].startswith("not started")


def test_cli_execution_requires_explicit_phase(monkeypatch):
    config = Path(__file__).resolve().parents[1] / "configs/cooperation/arc_luna_v1.toml"
    monkeypatch.setattr("sys.argv", ["cooperation_study", "--config", str(config), "--execute"])
    monkeypatch.setattr(study, "execute_phase", lambda *a, **k: pytest.fail("execution without phase"))
    with pytest.raises(SystemExit):
        study.main()


def test_phase_cannot_advance_after_failed_calibration_or_changed_fingerprint(tmp_path, monkeypatch):
    cfg = configuration()
    output = tmp_path / cfg.output_dir
    (output / "calibrate").mkdir(parents=True)
    (output / "manifest.json").write_text(json.dumps({"fingerprint": "locked"}))
    (output / "calibrate/summary.json").write_text('{"passed": false}')
    monkeypatch.setattr(study, "_fingerprint", lambda *a: "locked")
    monkeypatch.setattr(study, "_make_live_client", lambda *a: pytest.fail("provider constructed"))
    with pytest.raises(ValueError, match="calibration failed"):
        study.execute_phase(cfg, "evolve", root=tmp_path)
    monkeypatch.setattr(study, "_fingerprint", lambda *a: "different")
    with pytest.raises(ValueError, match="fingerprint changed"):
        study.execute_phase(cfg, "evolve", root=tmp_path)


def test_sealed_arc_file_change_blocks_later_phase(tmp_path, monkeypatch):
    cfg = configuration()
    output = tmp_path / cfg.output_dir
    output.mkdir()
    source = tmp_path / cfg.dataset.arc_data_root / "training"
    source.mkdir(parents=True)
    (source / "abc.json").write_text("changed")
    (output / "manifest.json").write_text(json.dumps({"fingerprint": "locked", "arc_source_hashes": {"abc": "old"}}))
    monkeypatch.setattr(study, "_fingerprint", lambda *a: "locked")
    monkeypatch.setattr(study, "_make_live_client", lambda *a: pytest.fail("provider constructed"))
    with pytest.raises(ValueError, match="dataset bytes changed"):
        study.execute_phase(cfg, "evolve", root=tmp_path)


def test_exclusive_json_publication_never_overwrites(tmp_path):
    path = tmp_path / "summary.json"
    study._write_json(path, {"original": 1})
    with pytest.raises(FileExistsError):
        study._write_json(path, {"replacement": 2})
    assert json.loads(path.read_text()) == {"original": 1}


def test_bootstrap_pairs_tasks_and_replica_clusters_and_rejects_missingness():
    rows = [{"problem_id": str(t), "replicate": r, "arm": arm, "exact": arm == "full",
             "tokens": 500, "token_budget": 1000} for t in range(3) for r in range(2) for arm in ("full", "solo")]
    kwargs = dict(seed=7, bootstrap_samples=100, consumption_tolerance=0.1)
    report = paired_comparison(rows, "full", "solo", **kwargs)
    assert report["delta_exact"] == 1 and report["ci95"] == [1, 1]
    assert report["tasks"] == 3 and report["evolution_replicates"] == 2
    assert paired_comparison(list(reversed(rows)), "full", "solo", **kwargs) == report
    with pytest.raises(ValueError, match="every registered"):
        paired_comparison(rows[:-1], "full", "solo", **kwargs)
    with pytest.raises(ValueError, match="unequal"):
        paired_comparison([{**rows[0], "token_budget": 1001}, *rows[1:]], "full", "solo", **kwargs)
    with pytest.raises(ValueError, match="duplicate"):
        paired_comparison([*rows, rows[0]], "full", "solo", **kwargs)
