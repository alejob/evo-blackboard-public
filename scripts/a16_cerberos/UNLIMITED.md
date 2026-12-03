# A16 without time cutoffs

The user explicitly authorized a fresh 160-call condition without a fixed
time cutoff on 2026-10-01, after the first screen timed out. This deployment
is `/home/tperezacle/a16_vllm_gemma4_bf16_unlimited` on Cerberos (`ssh zopi`).
The interrupted v1 source, checkpoints, uncertain requests and audit remain
unchanged in `/home/tperezacle/a16_vllm_gemma4_bf16`.

The replacement finished successfully: 160/160 calls in 45m19s, 55 exact
answers (34.375%), no call failures or length-outs. It passed the registered
A16 usability rule with 17 variable-success tasks. Whole-screen output rate
was 548 tokens/s across six GPUs; peak sampled rate was 928 tokens/s. All
checkpoints and token counts were audited; final CSV counters match provider
usage. The six owned servers stopped after the final publications.

The new manifest records condition `a16_cerberos_vllm_bf16_unlimited_v2`:

```json
{
  "request_timeout_seconds": null,
  "startup_timeout_seconds": null,
  "checkpoint": {"wall_time_seconds": null, "safety_margin_seconds": 0},
  "record_throughput": true,
  "previous_responses_reused": 0
}
```

Python receives `timeout=None` for actual inference requests, overriding even
a process-wide socket default. The allocation has no deadline; readiness has
no time cutoff. Shared checkpoint defaults remain 48 hours for other studies.
The run still honors explicit stop signals, persists every response before
scoring, refuses duplicate writers and stops recovery on uncertain outcomes.
An actual scheduler deadline remains enforced for scheduled allocations; this
deployment executes directly over SSH with no scheduler allocation.

Model, official pinned BF16 weights, six GPU UUIDs, prompts, task IDs, seed,
thinking, temperature/top-p, concurrency and the 32,768-token output cap match
the prepared A16 protocol. This is a new complete 160-call screen; it imports
none of the interrupted run's samples. Weights and the pinned virtualenv are
reused read-only through the new deployment. Source and artifacts are separate.

The completed screen stops its own six servers after publishing summaries
and analysis. Until then it waits for each of the 160 responses, regardless
of elapsed time. Infrastructure/transport faults are still recorded honestly;
unknown requests are never silently retried or treated as zero usage.

## Throughput

Alongside vLLM's per-GPU log messages, `throughput_<allocation>.csv` records
Unix timestamps, per-replica and total prompt/generation counters and tokens/s
every 10 seconds. Rates come from deltas of vLLM's Prometheus counters.
Missing/reset counters are visible as errors, not invented zero throughput.
Each sample is flushed and fsynced on persistent remote storage.

Each call also records its tokens and client-observed duration, including
queueing. `completion_tokens_per_client_second` is a latency-derived measure;
the CSV measures aggregate serving throughput. The final uninterrupted screen
summary includes total output tokens divided by whole-screen wall time.

Full artifacts live under
`/home/tperezacle/a16_vllm_gemma4_bf16_unlimited/runs/a16_screen_bf16_unlimited_v2`.
Only lightweight logs, CSVs, provenance and summaries should be copied locally.

## Commands

Plan only:

```bash
ssh zopi '/home/tperezacle/a16_vllm_gemma4_bf16_unlimited/run.sh'
```

Launch once (already authorized):

```bash
ssh zopi 'nohup /home/tperezacle/a16_vllm_gemma4_bf16_unlimited/run.sh --execute > /home/tperezacle/a16_vllm_gemma4_bf16_unlimited/logs/launch.log 2>&1 < /dev/null & echo $!'
```

After an explicit graceful interruption, resume the same manifest and path
with `--execute --resume` and a distinct launcher log. Saved responses are
replayed without more model calls. Uncertain outcomes still require audit.
