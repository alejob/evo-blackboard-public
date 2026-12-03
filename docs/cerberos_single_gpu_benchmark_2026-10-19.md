# Cerberos single-GPU Gemma concurrency benchmark

## Final results

Completed; final artifacts checked on 2026-10-20. All 107 calls have durable
responses and telemetry, all in-flight requests drained, and no outcomes are
unknown. Total recorded usage was 443,877 prompt tokens and 1,015,286 completion
tokens across warmup, measurement and final draining.

| Client in-flight limit | Server generation tokens/s | Mean running requests | Mean waiting requests | Peak KV cache usage |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 144.77 | 8.00 | 0.00 | 69.41% |
| **16** | **215.47** | **13.78** | **2.19** | **98.89%** |
| 32 | 201.29 | 13.34 | 18.66 | 97.03% |
| 64 | 211.17 | 13.97 | 50.03 | 94.39% |

**Recommended client limit: 16 in-flight requests per GPU for this condition.**
It is the lowest tested limit reaching at least 95% of the best observed server
throughput, and improves measured throughput by 48.83% over limit 8. Limits 32
and 64 produced no additional throughput and substantially increased waiting.
This recommendation has not been applied to historical curves or running studies.

These are descriptive measurements from one continuous sweep, with one
480-second measurement window per level and no repeated trials or uncertainty
estimate. In-flight calls can cross level boundaries. The result measures
hardware throughput, not answer quality, collective accuracy or a demonstrated
end-to-end study speedup. It should not be extrapolated directly to multiple GPUs
or different serving configurations. Completed-answer latency inside the windows
is censored; the advice's 900-second diagnostic is not a full-population guarantee.

The exact compact [final summary](../runs/remote_benchmarks/cerberos/gemma31b_single_gpu_20261019_v1/bench.json)
and [completion audit](../runs/remote_benchmarks/cerberos/gemma31b_single_gpu_20261019_v1/completion_audit_20261020.json)
are retained locally with [source provenance](../runs/remote_benchmarks/cerberos/gemma31b_single_gpu_20261019_v1/PROVENANCE.md).
The summary records zero failed calls in all four measurement windows. Full raw
responses, request checkpoints and logs remain in the source artifact root.

## Registered execution

Authorized on 2026-10-19. This implements the single-GPU measurement proposed
in Kevin's throughput note (internal, not included in the public release). It is a separate hardware
benchmark, not a continuation or modification of the completed reward curves.

- Host: Cerberos. One healthy GPU allocated by Slurm; no other user's workload
  is stopped or modified.
- Condition: `gemma31b_single_gpu_concurrency_durable_v1_20261019`.
- Artifact root: `/home/tperezacle/gemma31b_single_gpu_bench_20261019_v1/`.
- Official BF16 revision `842da3794eaa0b77d5f08bae87a17459d91ff475`;
  `google/gemma-4-31b-it`, thinking enabled, temperature/top-p 1, 32768 output cap.
- Context 86016; serving flags inherited from the completed 25-agent condition,
  except **max-num-seqs is 64 instead of 8** so all client levels can be tested.
  This serving change is explicitly registered and applies only to the benchmark.
- Frozen 40-task ARC1 screen pool, unchanged proposer prompts/schema, seed 136001,
  deterministic cycling and the `cerberos-bench` per-call seed derivation.
- Client levels 8, 16, 32, 64, increasing continuously. Each level has 120 seconds
  of warmup and 480 seconds of measurement. Existing calls can span transitions,
  following Kevin's original continuous-load design.
- Primary outcome: lowest client level reaching 95% of the best measured server
  generation tokens/s. Also record actual running/waiting requests, KV cache,
  completed-answer latency and known prompt/completion usage.

Measurement windows total 40 minutes. Startup and draining the last in-flight
requests add wall time. Latency within a window includes only answers that
finish in that window and can be censored at high load; it is not an unbiased
full-population latency estimate. The 900-second comparison in the advice is
diagnostic only: actual HTTP calls have **no timeout and no automatic retries**.

## Durable execution and recovery

Kevin's original `bench.py` ends by abandoning in-flight calls. The separate
`durable_bench.py` engine and `run_durable_bench.py` entry point instead use the
shared `CheckpointSession` and `CheckpointConfig`: exact requests and responses
are checksummed and persisted before consumption; the writer is exclusively
locked; call counters, token usage and completed timing windows survive restart.
No historical saved response is counted as fresh throughput.

SIGUSR1, SIGTERM and SIGINT close admission and allow admitted requests to
persist before stopping the owned model process. Slurm allocation: 48 hours,
with a configured two-hour safety reserve and matching warning. Resume explicitly
inside a new owned allocation with the original root and `--execute --resume`.
An incomplete timing window is remeasured using fresh calls, while all previous
call usage remains accounted. A request with no durable response blocks recovery
for audit before loading a GPU model; it is never silently retried.

Example resume entry point (inside the owned Slurm allocation):

```bash
/home/tperezacle/gemma31b_single_gpu_bench_20261019_v1/.venv/bin/python \
  /home/tperezacle/gemma31b_single_gpu_bench_20261019_v1/source/scripts/cerberos/run_durable_bench.py \
  --root /home/tperezacle/gemma31b_single_gpu_bench_20261019_v1 --execute --resume
```

## Validation and artifacts

Thirty local synthetic checkpoint/benchmark tests passed; five benchmark-specific
tests also passed in Cerberos. They cover completed and partial-window recovery,
signals/draining, known usage, no repeated inference, unknown outcomes, changed
payloads, duplicate writers and corrupted response checkpoints. These tests made
no model calls and used no GPU.

Full raw completions, checkpoints and metrics remain in the artifact root.
Only small logs, preparation/launch receipts, the registration and final
`bench.json` enter `runs/remote_benchmarks/cerberos/`. A completed level's result
is available in `checkpoints/windows/`; live status is in `status.json`.

The completed measurements above apply only to this registered hardware condition.
