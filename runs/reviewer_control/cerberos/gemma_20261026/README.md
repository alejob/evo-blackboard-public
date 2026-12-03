# Gemma reviewer-control run, Cerberos, 2026-10-26

Source host: `cerberos` (verified SSH alias `zopi`). Full persistent artifacts:
`/home/tperezacle/gemma_reviewer_control_20261026_v1`.
Private raw requests/responses and durable checkpoints remain there.
This directory retains only lightweight provenance and status summaries.

Protocol: `docs/reviewer_control_gemma_2026-10-26.md`.
370 paired natural A39 boards, 37 tasks, 3,700 new reviewer calls;
five independent reviews versus five sequential passes. No new proposals,
GPQA or evolution calls. Equal corresponding-pass input+output token ceilings;
not a claim of equal realized expenditure or a planted-board replication.

Prospective local registration and exact fixed-request preflight preceded
submission. Max base prompt 22,018 tokens, 65,536 context, max output 32,768.
Dynamic sequential contexts receive exact admission after their durable
predecessor is available. The frozen plan is in preflight.json.

Slurm jobs 4504–4509, coordinator 4509; six separate 1-GPU allocations,
16 requests/GPU, no per-call timeout/retry, no auto-requeue, bounded under
the source manifest deadline. The helpers release on terminal master state.

Verification before launch: 40 focused offline tests passed. Expanded offline
suite: 897 passed, 61 skipped, one deselected, nine socket-permission failures
inside the sandbox. The two affected bank/proxy files were rerun with local
sockets permitted: 15 passed, one skipped; all nine failed cases then passed.
No live model test or external API was used in these checks.

## Final verification

Completed 2026-10-27 06:13:56 -03: 3,700/3,700 durable responses, 370 unique
candidate sets, no unknown outcomes, all six servers released. One empty
independent response counts as failed; zero length-outs. Final request/response
checksums and writer-lock availability audited in `final/completion_audit.json`.

See `docs/gemma_cerberos_results_2026-10-27.md` for primary/secondary results
and the important final-verdict versus plurality aggregation qualification.
The source-host `summary.json` and `rows.jsonl` are retained byte-for-byte.
`secondary_aggregation_analysis.json` is a labeled post-hoc CI analysis of a
registered descriptive secondary, not an amended primary or altered raw run.
