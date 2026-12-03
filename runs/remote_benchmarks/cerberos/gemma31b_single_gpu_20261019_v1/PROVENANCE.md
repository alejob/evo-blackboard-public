# Cerberos single-GPU concurrency benchmark — 2026-10-19

Source host: cerberos.
Full artifacts: `/home/tperezacle/gemma31b_single_gpu_bench_20261019_v1/`.
Condition: `gemma31b_single_gpu_concurrency_durable_v1_20261019`.
Slurm job: 2845; one model GPU, physical index 4, UUID recorded in live audit.

This local directory contains only lightweight registration, preparation,
launch/test receipts, initial live metrics, the final `bench.json` summary and
a compact completion audit. Full exact requests, raw
responses, checkpoints and server logs remain on Cerberos. No credentials,
model weights, caches, environments or benchmark input datasets were copied.

Initial live audit confirms real generation at client level 8. vLLM reports
23.98 GiB of KV memory and 103879 cached tokens. The benchmark permits 64
server sequences (the completed curves used 8), with all worker settings and
context otherwise preserved. Four levels have 120-second warmup and 480-second
measurement windows; final in-flight calls drain and persist before shutdown.
The launch snapshot predates the final results below.

The registration hash was verified after transfer. Five remote synthetic tests
passed; 30 checkpoint/benchmark tests passed locally, without model execution.
Resume uses the same root and registered source with `--execute --resume`
inside a fresh owned Slurm allocation. Unknown outcomes block recovery.

See `docs/cerberos_single_gpu_benchmark_2026-10-19.md` for the protocol and
recovery policy. The local `bench.json` is an exact byte-for-byte copy of the
final remote summary, retrieved on 2026-10-20. Its SHA-256 is
`9a59b1fabd3b6bcd11c273f187e47a1b0c127c2a4254d95c2c913682db523333`.
The completion audit records the source host, observation time, retained remote
checkpoint/log/source directories, summary size/hash and completion state.

Final state: completed; all 107 calls have persisted responses and telemetry,
all in-flight calls drained, zero unknown outcomes. Total prompt/completion
usage: 443,877 / 1,015,286 tokens. Measured server generation throughput at
client limits 8/16/32/64: 144.77 / 215.47 / 201.29 / 211.17 tokens/s.
Recommended limit: 16, the lowest tested level reaching 95% of maximum observed
throughput (48.83% above level 8 in this single sweep). This is a hardware
measurement, not evidence of answer quality or an end-to-end study speedup.
