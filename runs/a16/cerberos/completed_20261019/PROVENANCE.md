# Gemma 4 31B completed reward curves — 2026-10-19

Source host: **cerberos**. Verified at 2026-10-19 13:12 UTC.
Complete remote artifact root:
`/home/tperezacle/a16_curve25_bf16_signal_20261012_v1/`.

The [updated English report](../../../../docs/gemma4_31b_interim_results_2026-10-15.md)
now includes all six completed curves at 10 and 25 agents. Its original URL is
retained for collaborators.

## Published artifacts

- [curve25_arc2_summary.json](curve25_arc2_summary.json): unchanged copy of the
  remote ARC2 publication, 59 tasks × 3 repetitions, 18,054 completed calls.
- [completion.json](completion.json): remote summary checksums and sizes for
  all six curves, exact source paths, completed checkpoint status and counts,
  zero unpaired outcomes, clean allocation-requeue receipts and completion events.
- The [October 15 index](../interim_20261015/PROVENANCE.md) retains the five
  earlier summary publications and original dated progress snapshot unchanged.
  Their checksums were rechecked against Cerberos for this update.

ARC2 completed at **2026-10-19 08:46:46 America/Santiago**. The 25-agent study
saved all **48,348/48,348 responses**, published all three summaries, and emitted
`registered_curves_completed`. All request/response key sets match in the final
checkpoint stores. No jobs for the study account were active at observation.

## Interpretation and storage

ARC2 voting accuracy is 36/177 (20.34%); PRC board accuracy is 40/177 (22.60%).
The +2.26 percentage-point difference is descriptive. Task-clustered uncertainty
and token-matched comparisons remain to be analyzed. Both ARC2 length-outs are
counted as incorrect attempts. All ARC2 samples have the same serving origin.

Earlier curves retain their recovery origins. The unknown usage of 48 original
requests lost during the October 8 and 11 interruptions remains separate from
known-call totals. Clean requeues on October 14, 16 and 18 add no lost-call set.

Complete traces, raw responses and checkpoints remain on the source machine.
Only this lightweight index, the final summary and completion evidence enter
Git. No credentials, weights, environments or raw benchmark datasets are copied.
