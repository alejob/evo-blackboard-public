# A16 Gemma 4 31B BF16 on Cerberos

Prepared on 2026-10-01 at `/home/tperezacle/a16_vllm_gemma4_bf16` (SSH alias
`zopi`). Preparation does not load the model on a GPU or send model requests.
The user requested notification before direct execution outside Slurm.

Direct execution was subsequently authorized and launched on 2026-10-01
(TASK_093). Initial warmup exposed a missing PATH entry for the already
installed Ninja binary. The wrapper now prepends `.venv/bin`; the failed
startup logs and original manifest are preserved, and the corrected environment
was recorded in the manifest before any screen request. The relaunched screen
produced durable real responses but stopped after 15 minutes on eight HTTP
timeouts. This run is incomplete: 64 requests dispatched, 56 responses saved,
eight unknown outcomes and 96 requests not sent. A normal resume must not retry
the uncertain requests. `partial_summary.json` and `unknown_requests_audit.json`
retain the audited outcome; a future replacement condition needs a longer
timeout and a distinct recorded output path.

The official `google/gemma-4-31B-it` checkpoint is pinned to
`842da3794eaa0b77d5f08bae87a17459d91ff475`. Its two shards contain
62,546,338,248 bytes and all 1,188 tensors are BF16. File sizes and SHA256
digests match the pinned Hugging Face metadata. Full weights, environment,
raw outputs and durable checkpoints stay on Cerberos.

The isolated Python 3.12 environment contains vLLM 0.30.0, PyTorch 2.13.0
and Transformers 5.18.0. `requirements.lock.txt`, `weights_receipt.json`,
`manifest.json` and `preflight.json` record the installed condition. The
manifest freezes source/data digests, package versions, GPU UUIDs and serving
arguments. `source/` is a separate snapshot; historical deployments and
runners are not modified.

Serving uses six independent single-GPU replicas on the GPUs observed at
indices 1, 2, 3, 5, 6 and 7, selected by UUID. Each binds to loopback at
ports 18010–18015, uses BF16, a 49,152-token context, at most eight active
sequences and 90% GPU memory. Prefix caching is enabled, with the `gemma4`
reasoning parser and xgrammar constrained final JSON; reasoning itself is
unconstrained. The Hugging Face generation defaults are disabled so they
cannot silently add different sampling settings.

The screen preserves the registered 40 ARC-AGI-1 task IDs, four attempts each,
160 logical requests, client concurrency 64, temperature 1, top-p 1,
thinking enabled, base seed 116001 and a 32,768-token output cap. The longest
actual Gemma prompt is 12,489 tokens, requiring at least 45,257 context
tokens. ARC inputs are pinned to official `fchollet/ARC-AGI` revision
`399030444e0ab0cc8b4e199870fb20b863846f34`.

This is the separately identified `a16_cerberos_vllm_bf16_durable_v1`
condition. It uses shared durable per-call checkpoints rather than the
historical runner's minute-based partial logs. It makes one transport attempt
per logical request, without automatic retries. Known HTTP failures and
length-outs count as misses, with their bodies and usage retained. An uncertain
transport outcome blocks recovery for audit, preventing duplicate inference.
Local thinking-on is recorded separately from the API provider's `medium`
effort setting. Results must not be pooled across serving conditions.

Offline checks passed: server CLI flags and Gemma architecture registration,
thinking template, real token counts, compilation of all 40 output schemas,
Blackwell support in the PyTorch wheel, and interruption/restart tests.
GPU loading, available KV-cache capacity and real inference performance will
be checked at launch; they have not been tested during preparation.

## Plan only

```bash
ssh zopi '/home/tperezacle/a16_vllm_gemma4_bf16/run.sh'
```

The default command verifies the frozen files and prints the plan. It starts
no server and sends no inference request.

## Execute after notifying the user

```bash
ssh zopi 'nohup /home/tperezacle/a16_vllm_gemma4_bf16/run.sh --execute > /home/tperezacle/a16_vllm_gemma4_bf16/logs/launch.log 2>&1 < /dev/null & echo $!'
```

This is direct SSH execution; it submits no Slurm job and does not change the
node state. Before loading weights, it verifies all model/source checksums
and the installed dependency lock, refuses selected GPUs with over 100 MiB
used or nonzero utilization, refuses occupied ports, and checks that Slurm
still shows a drained node without allocations. If those conditions change,
the launcher exits rather than choosing different GPUs or altering the study.
Checks cannot reserve GPUs against other direct users; availability must be
rechecked immediately before the authorized launch.

Outputs go to `/home/tperezacle/a16_vllm_gemma4_bf16/runs/a16_screen_bf16_v1`.
Each invocation preserves separate server and client logs. After all servers
are healthy, the runner starts the screen and generates `summary.json`,
`per_task.json`, `calls.jsonl`, timing and `analysis.json`. The launcher stops
only its own server process groups when the screen ends. On SIGINT, SIGTERM
or SIGUSR1, it allows outstanding requests to drain and checkpoint first.
The shared allocation bound is 48 hours with a 30-minute reserve.

To resume an interrupted screen with the same manifest and artifact path:

```bash
ssh zopi 'nohup /home/tperezacle/a16_vllm_gemma4_bf16/run.sh --execute --resume > /home/tperezacle/a16_vllm_gemma4_bf16/logs/resume_$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null & echo $!'
```

Saved responses are replayed without further model requests. Corrupt or
uncertain checkpoints require audit. A startup failure before checkpoint
creation preserves its logs; resolve its cause and preserve the failed launch
directory before preparing a distinct output path. Do not delete scientific
checkpoints or silently overwrite an earlier condition.
