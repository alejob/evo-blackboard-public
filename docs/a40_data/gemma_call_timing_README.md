# A40 Gemma per-call timing metadata

This export contains 5,328 completed calls from the 592-board natural-bank A40 Gemma experiment on Cerberos. It contains no prompts, puzzle content, responses or answer grids.

File: `gemma_call_timing.csv` (545,275 bytes; SHA-256 `d16fb64c3136c5bf610149d53df0e36747912d443b54407c885e41c4749b2f1f`).

One row per completed call: `problem_id, board, role, slot, attempt, seed, prompt_tokens, completion_tokens, started_unix, received_unix, duration_seconds`. Timestamps are Unix seconds; duration is the checkpoint's recorded elapsed time, not a subtraction recomputed from rounded output. A task/board has five independent `judge` calls (slots 0–4) and four subsequent `reviewer` calls (slots 1–4). Judge slot 0 is also the first verdict in the sequential chain; do not count a separate tenth call. Match by problem_id and board. The full chain duration estimate sums judge slot 0 and reviewer slots 1–4; the parallel-judge estimate takes the maximum of the five judge durations. This is a post hoc timing reconstruction, not a randomized dedicated latency benchmark. Concurrent workloads, batching, shared GPUs and the original schedule affect the measured call durations; these derived estimates are not actual isolated wall-clock race measurements.

Source host: Cerberos, `/home/tperezacle/gemma_a40_20261028_v1/checkpoints`. The full checkpoints remain on the source host. Source manifest SHA-256 is `66f0e3a09dc89dd641a2192a0a74fef9e6a0982c00418f5b9b0486ed0242c196`; summary SHA-256 `6dbd58d56e864ddf8bbf2286b77860c693c591d170d2caf1d121b16eec111e82`; source runner SHA-256 `9b5bb41dcdf716736a57c0033ba3ada23a44a050cb5756c9439b528d7ee6c156`.

Reproduce on the source host using `python3 scripts/a40/export_gemma_call_timing.py > gemma_call_timing.csv`; script SHA-256 `489a1f96679c1a44ea8e705f2823e6fd85821fb6bda20374632283339fc72a99`. It checks 5,328 request/response pairs, matching request hashes and token counts, unique seeds and call identities, positive timing consistency, and the expected 5+4 calls per board. No new model calls were made.
