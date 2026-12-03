# Gemma 4 31B interim result index — 2026-10-15

Observed at 2026-10-15 20:20 UTC (17:20 America/Santiago).
Source host: **cerberos**.

**Historical snapshot:** the 25-agent ARC2 curve has since completed. See the
[October 19 completion index](../completed_20261019/PROVENANCE.md) and the updated
report below. The five summaries and `snapshot.json` in this directory remain
unchanged records of the October 15 publication.

Read the [English interim report](../../../../docs/gemma4_31b_interim_results_2026-10-15.md)
for arm definitions, accuracy tables, token totals and interpretation limits.

## Complete remote artifact roots

- 10-agent curves: `/home/tperezacle/a16_curve10_bf16_recovery_v2/`.
- 25-agent curves: `/home/tperezacle/a16_curve25_bf16_signal_20261012_v1/`.
- Earlier 25-agent recovery: `/home/tperezacle/a16_curve25_bf16_reboot_20261009_v1/`.
- Original 25-agent condition: `/home/tperezacle/a16_curve25_bf16_v1/`.

Full study artifacts, raw responses, detailed traces and checkpoints remain on
Cerberos. Only the five completed summary publications and compact provenance
metadata are included here. No credentials, machine-access instructions,
weights, environments or benchmark input datasets are included.

## Files

- [curve10_arc1_summary.json](curve10_arc1_summary.json): 48 tasks × 3 repetitions.
- [curve10_arc1_mid_summary.json](curve10_arc1_mid_summary.json): 51 × 3.
- [curve10_arc2_summary.json](curve10_arc2_summary.json): 59 × 3.
- [curve25_arc1_summary.json](curve25_arc1_summary.json): 48 × 3.
- [curve25_arc1_mid_summary.json](curve25_arc1_mid_summary.json): 51 × 3.
- [snapshot.json](snapshot.json): exact source publication paths, remote SHA-256
  checksums and byte sizes, serving settings, deployed source hashes, and dated
  progress metadata. Its two manifest hashes identify the complete remote
  registrations; those manifests remain in their remote artifact roots.

The summary JSON files are unchanged copies of remote publications. Local hashes
were checked against the values computed directly on Cerberos. Existing local
run indexes were not overwritten.

## Scientific scope

All summaries report exploratory reward-curve measurements. ARC2 at 25 agents
is incomplete and has no final accuracy summary in this snapshot. Completed
summaries retain sample-origin counts; mixed recovery composites must not be
pooled as a homogeneous condition. Known-call token totals exclude unknown
usage from 48 original requests lost across two 25-agent interruptions. Their
explicit replacement attempts are new samples, not reconstructed responses.

No token-matched superiority, final held-out result, or completed evolutionary
replication is claimed. See the report for the remaining analysis requirements.
