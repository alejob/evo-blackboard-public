import io
import json

import pytest

from evo_blackboard.agents.local_model import CompletionResponse, OpenAICompatibleAPIClient
from evo_blackboard.benchmarks.arc_agi import ArcTask
from evo_blackboard.experiments.checkpoint import (
    AllocationControl, CheckpointError, CheckpointSession, PauseRequested, UnknownCallOutcome,
)
from evo_blackboard.experiments.group_structure import proposer_schema, render_proposer_prompt
from evo_blackboard.genomes.checkpoint import CheckpointConfig
from scripts.a16_cerberos import screen
from scripts.a16_cerberos import runtime
from scripts.a16_cerberos.throughput import ThroughputRecorder, rates, token_counts


def jobs():
    task = ArcTask(task_id="synthetic", train_pairs=[{"input": [[1]], "output": [[2]]}],
                   test_input=[[3]], test_output=[[4]])
    return screen.make_jobs([task], ["http://127.0.0.1:18010/v1/chat/completions"], "gemma")


def response(job):
    body = {"choices": [{"message": {"content": '{"output":[[4]],"rationale":"demo","confidence":"high"}'},
                         "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
    return CompletionResponse(json.dumps(body), 100, 50, "provider", body["usage"])


def session(path, **kwargs):
    return CheckpointSession(path, fingerprint="fixed", phase="screen", seed=116001,
                             config=CheckpointConfig(), handle_signals=False, **kwargs)


def test_request_preserves_original_a16_prompt_schema_seed_sampling_and_budget(monkeypatch):
    job = jobs()[0]
    observed = []
    monkeypatch.setenv("LOCAL_TEST_KEY", "unused")
    def fake_urlopen(req, **kwargs):
        observed.append(json.loads(req.data))
        return io.BytesIO(response(job).text.encode())
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleAPIClient(endpoint=job.endpoint, api_key_env="LOCAL_TEST_KEY")
    client.complete_response(render_proposer_prompt(job.task), model_tag="gemma", temperature=1.0,
                             top_p=1.0, seed=job.payload["seed"], num_predict=32768,
                             response_format=proposer_schema(job.task), reasoning_effort="medium",
                             extra_body={"reasoning": None, "chat_template_kwargs": {"enable_thinking": True},
                                         "stream": False})
    assert observed == [job.payload]


def test_interruption_after_response_replays_without_duplicate_calls_or_tokens(tmp_path, monkeypatch):
    js = jobs()
    seen = []
    original_score = screen.score_job
    def invoke(job):
        seen.append(job.payload["seed"])
        return response(job)
    def interrupted_score(job, saved):
        if job.slot == 1:
            raise RuntimeError("synthetic interruption after durable response, before score")
        return original_score(job, saved)
    monkeypatch.setattr(screen, "score_job", interrupted_score)
    with pytest.raises(RuntimeError), session(tmp_path) as cp:
        screen.run_jobs(cp, js, invoke, concurrency=1)
    assert len(seen) == 2
    monkeypatch.setattr(screen, "score_job", original_score)
    with session(tmp_path, resume=True) as cp:
        rows = screen.run_jobs(cp, js, invoke, concurrency=1)
    assert len(seen) == 4 and len(set(seen)) == 4
    assert sum(r["completion_tokens"] for r in rows) == 200
    assert all(r["exact"] for r in rows)
    with session(tmp_path, resume=True) as cp:
        replay = screen.run_jobs(cp, js, lambda _: pytest.fail("duplicate call"), concurrency=1)
    assert replay == rows


def test_unknown_outcome_blocks_all_new_requests_on_restart(tmp_path):
    js = jobs()
    def lost(_):
        raise TimeoutError("synthetic dropped connection")
    with pytest.raises(UnknownCallOutcome), session(tmp_path) as cp:
        screen.run_jobs(cp, js, lost, concurrency=1)
    with pytest.raises(UnknownCallOutcome), session(tmp_path, resume=True) as cp:
        screen.run_jobs(cp, js, lambda _: pytest.fail("uncertain request was retried"), concurrency=1)


def test_corruption_blocks_all_new_requests(tmp_path):
    js = jobs()
    with session(tmp_path) as cp:
        cp.call(js[0].namespace, "completion", request=js[0].identity,
                invoke=lambda: response(js[0]), required_seconds=1)
    path = next((tmp_path / "responses").glob("*/*.json"))
    path.write_text("corrupted")
    with pytest.raises(CheckpointError), session(tmp_path, resume=True) as cp:
        screen.run_jobs(cp, js, lambda _: pytest.fail("call admitted after corruption"), concurrency=1)


def test_length_out_preserves_provider_usage_and_counts_once(tmp_path):
    job = jobs()[0]
    body = json.loads(response(job).text)
    body["choices"][0]["finish_reason"] = "length"
    body["choices"][0]["message"]["content"] = None
    body["usage"]["completion_tokens"] = 32768
    with session(tmp_path) as cp:
        saved = cp.call(job.namespace, "completion", request=job.identity,
                        invoke=lambda: CompletionResponse(json.dumps(body), 100, 32768, "provider", body["usage"]),
                        required_seconds=1)
        row = screen.score_job(job, saved)
    summary, per = screen.publications([row], [job.task], "gemma")
    assert row["length_out"] and not row["exact"]
    assert summary["length_outs"] == 1 and summary["failed_after_retry"] == 0
    assert summary["completion_tokens_all_calls"] == 32768 and per[0]["solo_rate"] == 0


def test_duplicate_writer_and_changed_condition_rejected(tmp_path):
    with session(tmp_path):
        with pytest.raises(CheckpointError, match="another process"):
            with session(tmp_path):
                pass
    with pytest.raises(CheckpointError, match="fingerprint"):
        with CheckpointSession(tmp_path, fingerprint="changed", phase="screen", seed=116001,
                               config=CheckpointConfig(), resume=True, handle_signals=False):
            pass


def test_direct_launch_refuses_occupied_gpu_and_never_substitutes_another(monkeypatch):
    manifest = {"gpu_uuids": ["free", "busy"]}
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw:
                        "0, busy, 561, 0\n1, free, 3, 0\n2, other, 0, 0\n")
    with pytest.raises(RuntimeError, match="occupied"):
        runtime.available_gpus(manifest)


def test_direct_launch_verifies_frozen_source_before_any_server(tmp_path):
    (tmp_path / "source").mkdir()
    file = tmp_path / "source/script.py"
    file.write_text("original")
    manifest = {"source_sha256": {"script.py": runtime.sha256(file)}}
    file.write_text("changed")
    with pytest.raises(RuntimeError, match="Frozen source"):
        runtime.verify_files(tmp_path, manifest, full_weights=False)


def test_direct_launch_refuses_new_slurm_allocation(monkeypatch):
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw:
                        "NodeName=cerberos CPUAlloc=1 State=IDLE+DRAIN AllocTRES=cpu=1 ")
    with pytest.raises(RuntimeError, match="resources allocated"):
        runtime.check_scheduler_idle()
    monkeypatch.setattr(runtime.subprocess, "check_output", lambda *a, **kw:
                        "NodeName=cerberos CPUAlloc=0 State=IDLE+DRAIN AllocTRES= CurrentWatts=0")
    assert "State=IDLE+DRAIN" in runtime.check_scheduler_idle()


def test_default_launcher_only_prints_plan(tmp_path, monkeypatch, capsys):
    manifest = {"ports": [18010], "gpu_uuids": ["free"], "output_path": str(tmp_path / "runs"),
                "model_path": "/model", "served_model": "gemma", "server_args": ["--dtype", "bfloat16"]}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(runtime, "verify_files", lambda *a, **kw: None)
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **kw: pytest.fail("server started"))
    monkeypatch.setattr(runtime, "available_gpus", lambda *a: pytest.fail("GPU admission in offline plan"))
    monkeypatch.setattr("sys.argv", ["runtime.py", "--root", str(tmp_path)])
    assert runtime.main() == 0
    assert json.loads(capsys.readouterr().out)["attempts"] == 160
    assert not (tmp_path / "runs").exists()


def test_explicit_unlimited_http_wait_does_not_inherit_socket_default(monkeypatch):
    observed = []
    def delayed(req, *, timeout):
        observed.append(timeout)
        return io.BytesIO(response(jobs()[0]).text.encode())
    monkeypatch.setattr("urllib.request.urlopen", delayed)
    result = screen.invoke_http(jobs()[0], timeout=None)
    assert observed == [None] and result.completion_tokens == 50


def test_unlimited_allocation_completes_all_160_calls_beyond_48_hours(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    now = [0.0]
    config = CheckpointConfig(wall_time_seconds=None, safety_margin_seconds=0)
    control = AllocationControl(config, clock=lambda: now[0])
    tasks = [jobs()[0].task.model_copy(update={"task_id": f"synthetic_{i}"}) for i in range(40)]
    js = screen.make_jobs(tasks, ["http://127.0.0.1:18010/v1/chat/completions"], "gemma")
    seen = []
    def slow(job):
        now[0] += 2000
        seen.append(job.namespace)
        return response(job)
    with CheckpointSession(tmp_path, fingerprint="unlimited", phase="screen", seed=116001,
                           config=config, control=control, handle_signals=False) as cp:
        rows = screen.run_jobs(cp, js, slow, concurrency=1, required_seconds=0)
    assert len(rows) == len(set(seen)) == 160 and now[0] > 48 * 3600
    assert sum(r["completion_tokens"] for r in rows) == 8000


def test_no_startup_deadline_when_explicitly_disabled():
    assert runtime.startup_deadline(None, 123) == float("inf")
    assert runtime.startup_deadline(1800, 123) == 1923


def test_throughput_counters_include_all_replica_labels_and_compute_rate():
    metrics = ('vllm:prompt_tokens_total{model_name="gemma",engine="0"} 200\n'
               'vllm:generation_tokens_total{model_name="gemma",engine="0"} 500\n'
               'vllm:prompt_tokens_total{model_name="gemma",engine="1"} 100\n'
               'vllm:generation_tokens_total{model_name="gemma",engine="1"} 250\n'
               'vllm:prompt_tokens_created{model_name="gemma"} 999999\n')
    counts = token_counts(metrics)
    assert counts == {"prompt_tokens": 300, "generation_tokens": 750}
    assert rates({"prompt_tokens": 100, "generation_tokens": 150}, counts, 10) == {
        "prompt_tokens": 20, "generation_tokens": 60}
    with pytest.raises(ValueError, match="reset"):
        rates(counts, {"prompt_tokens": 0, "generation_tokens": 0}, 10)


def test_throughput_csv_records_each_replica_and_total(tmp_path, monkeypatch):
    import csv
    count = [0]
    def metrics(*args, **kwargs):
        count[0] += 1
        return io.BytesIO((f"vllm:prompt_tokens_total 100\nvllm:generation_tokens_total {count[0]*100}\n").encode())
    monkeypatch.setattr("urllib.request.urlopen", metrics)
    recorder = ThroughputRecorder(tmp_path / "rates.csv", [18010, 18011], interval=100000)
    recorder.start()
    recorder.stop()
    rows = list(csv.DictReader((tmp_path / "rates.csv").open()))
    assert [r["replica"] for r in rows] == ["18010", "18011", "total"] * 2
    assert float(rows[-1]["generation_tokens_total"]) == 700
    assert float(rows[-1]["generation_tokens_per_second"]) > 0
