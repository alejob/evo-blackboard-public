# Gemma 4 31B: completed 10- and 25-agent reward curves

First published: **2026-10-15**. Updated: **2026-10-19 13:12 UTC / 10:12
America/Santiago**. All three 10-agent curves and all three 25-agent curves are
complete. ARC2 at 25 agents finished on **2026-10-19 at 08:46:46 Chile time**.
The full 25-agent study saved **48,348/48,348 responses** and closed successfully;
no study jobs remain active. This report publishes exploratory reward-curve
measurements, not a completed evolution or final held-out evaluation.

The original report URL is retained for collaborators. The dated October 15
snapshot remains unchanged; the October 19 completion evidence is linked below.

## Completed accuracy results

Accuracy is exact output-grid correctness, averaged over task/repetition pools.
Each task has three repetitions; repetitions of the same task are not independent
benchmark tasks. The labels ARC1 and ARC1-mid are separate registered subsets
of ARC-AGI-1; ARC2 is the registered ARC-AGI-2 subset.

| Agents | Subset | Tasks × reps | Individual proposal rate | Voting | PRC board | PRC − voting (pp) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | [ARC1](../runs/a16/cerberos/interim_20261015/curve10_arc1_summary.json) | 48 × 3 | 14.51% | 24.31% | 27.08% | +2.78 |
| 10 | [ARC1-mid](../runs/a16/cerberos/interim_20261015/curve10_arc1_mid_summary.json) | 51 × 3 | 70.52% | 83.01% | 86.27% | +3.27 |
| 10 | [ARC2](../runs/a16/cerberos/interim_20261015/curve10_arc2_summary.json) | 59 × 3 | 8.76% | 16.95% | 20.90% | +3.95 |
| 25 | [ARC1](../runs/a16/cerberos/interim_20261015/curve25_arc1_summary.json) | 48 × 3 | 13.03% | 26.39% | 27.08% | +0.69 |
| 25 | [ARC1-mid](../runs/a16/cerberos/interim_20261015/curve25_arc1_mid_summary.json) | 51 × 3 | 70.38% | 86.93% | 89.54% | +2.61 |
| 25 | [ARC2](../runs/a16/cerberos/completed_20261019/curve25_arc2_summary.json) | 59 × 3 | 8.47% | 20.34% | 22.60% | +2.26 |

**Reading these numbers.** PRC has higher descriptive accuracy than voting in
all six completed curves. At 25 agents, the net gains are one correct pool
out of 144 on ARC1, four out of 153 on ARC1-mid, and four out of 177 on ARC2.
On ARC2, voting solved 36/177 pools and PRC solved 40/177.
These differences do not establish a robust communication advantage.
No paired, task-clustered confidence intervals or significance tests are supplied
in this snapshot. All arm results are included below to avoid selecting a best
arm after inspecting the data.

## What each comparison measures

- **Individual proposal rate (`solo_rate`)** is mean correctness across the
  independent proposals. It is not a token-matched solo self-correction baseline.
- **Voting (`voting`)** uses plurality over all N independent proposals.
  “Voting” is the stored field name; it does not require an absolute majority.
- **PRC board (`half_all_prc`)** uses 5 proposers + 5 deliberators at N=10,
  or 13 proposers + 12 deliberators at N=25. Deliberators see every posted
  proposal with its rationale and confidence. Only deliberators vote in this arm.
  Rationale and confidence are model claims, not external correctness evidence.
- **Grid board (`half_all`)** uses the same partition but posts grids only.
  `half_two` shows two proposals per deliberator; `half_all_verify` uses the
  existing verify-first adoption rule. These labels describe protocol variants,
  not independently certified model verification.
- **`eighty_all`** uses 8+2 or 20+5 proposers/deliberators.
  **`no_peer`** supplies the board prompt without peer proposals;
  **`blind_grid`** uses 5 or 12 independent grid-only solvers.
- **`|everyone`** also includes the initial proposers in the final plurality.

Each task/repetition shares its initial blind proposal pool across arms.
The full curve uses 42 calls per pool at N=10 and 102 at N=25, including all
board variants and controls. This total is not the cost of one comparison arm.

## All published arm accuracies

All entries are percentages. Full-precision values and denominators remain in the linked JSON files.

| Stored arm | 10 / ARC1 | 10 / ARC1-mid | 10 / ARC2 | 25 / ARC1 | 25 / ARC1-mid | 25 / ARC2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `blind_grid` | 20.14 | 79.08 | 14.69 | 27.08 | 88.24 | 19.77 |
| `eighty_all` | 16.67 | 80.39 | 14.69 | 18.06 | 83.66 | 15.82 |
| `eighty_all\|everyone` | 24.31 | 84.31 | 19.77 | 25.69 | 90.20 | 20.90 |
| `half_all` | 26.39 | 84.97 | 16.95 | 24.31 | 86.93 | 18.64 |
| `half_all_prc` | 27.08 | 86.27 | 20.90 | 27.08 | 89.54 | 22.60 |
| `half_all_prc\|everyone` | 25.69 | 86.27 | 20.90 | 25.69 | 91.50 | 22.60 |
| `half_all_verify` | 22.22 | 82.35 | 15.82 | 22.92 | 84.31 | 19.21 |
| `half_all\|everyone` | 26.39 | 84.97 | 16.95 | 24.31 | 88.89 | 19.77 |
| `half_two` | 20.14 | 83.01 | 15.25 | 26.39 | 90.20 | 18.64 |
| `no_peer` | 21.53 | 84.31 | 16.38 | 25.00 | 84.97 | 18.64 |
| `solo_rate` | 14.51 | 70.52 | 8.76 | 13.03 | 70.38 | 8.47 |
| `voting` | 24.31 | 83.01 | 16.95 | 26.39 | 86.93 | 20.34 |

## Frozen worker and study settings

- Model: official `google/gemma-4-31B-it` BF16 weights, revision
  `842da3794eaa0b77d5f08bae87a17459d91ff475`.
- Provider condition: local vLLM 0.30.0 on Cerberos. The served identifier is
  `google/gemma-4-31b-it`. These results are separate from the earlier
  OpenRouter screening condition.
- Temperature 1.0, top-p 1.0, thinking enabled, output cap 32,768 tokens.
  Three repetitions per task. Seeds: ARC1 116101, ARC1-mid 116102, ARC2 116103.
  Agent count enters the per-call seed derivation; 10- and 25-agent samples
  are not the same draws.
- Corrected 10-agent context: 65,536 tokens; 25-agent context: 86,016 tokens.
  The 10-agent ARC1 composite also contains historical 49,152-context samples.
  Context differences and recovery origins prevent treating these as a single
  homogeneous scaling experiment.
- Up to eight requests per replica and 64 orchestration threads. Resource
  scheduling uses three daytime replicas and opportunistic nighttime additions.
  Model/decoding/prompts remain fixed within each registered condition.
- The old 10-agent deployment manifest retains screen metadata
  `attempts_per_task=4`; the authoritative curve specifications and all completed
  summaries use **three repetitions**, as verified by tasks × repetitions = pools.

Exact serving arguments, source hashes, manifest hashes and remote paths are
recorded in [snapshot.json](../runs/a16/cerberos/interim_20261015/snapshot.json).

## Recovery provenance and token accounting

| Curve | Completed calls | Prompt tokens | Completion tokens | Failed calls* | Length-outs* |
| --- | ---: | ---: | ---: | ---: | ---: |
| curve10_arc1 | 6,048 | 39,265,151 | 63,059,482 | 10 | 8 |
| curve10_arc1_mid | 6,426 | 23,194,452 | 48,752,952 | 0 | 0 |
| curve10_arc2 | 7,434 | 49,142,535 | 78,290,597 | 1 | 1 |
| curve25_arc1 | 14,688 | 132,444,613 | 148,982,143 | 13 | 12 |
| curve25_arc1_mid | 15,606 | 75,977,764 | 116,022,552 | 2 | 0 |
| curve25_arc2 | 18,054 | 165,584,910 | 184,449,748 | 2 | 2 |

\* Failure and length-out counts overlap; do not add them. The legacy summary
field is named `failed_after_retry`, but every published curve reports
`transport_retries=0`. Length-outs and invalid/empty outputs remain scored
failures; they were not discarded.

These are **whole-curve token totals**, including every arm and shared controls,
not arm-attributed or compute-matched costs. They count known, persisted calls.
No API price or monetary cost is inferred for this local serving condition.

| Curve | Original sample conditions and counts |
| --- | --- |
| curve10_arc1 | `a16_cerberos_bf16_elastic_curve_recovery_v2`: 3,105; `a16_cerberos_bf16_elastic_curve_v1`: 2,943 |
| curve10_arc1_mid | `a16_cerberos_bf16_elastic_curve_recovery_v2`: 6,426 |
| curve10_arc2 | `a16_cerberos_bf16_elastic_curve_recovery_v2`: 7,434 |
| curve25_arc1 | `a16_cerberos_bf16_curve25_v1`: 5,749; `a16_gemma_bf16_curve25_reboot_recovery_20261009_v1`: 8,939 |
| curve25_arc1_mid | `a16_gemma_bf16_curve25_reboot_recovery_20261009_v1`: 579; `a16_gemma_bf16_curve25_signal_recovery_20261012_v1`: 15,027 |
| curve25_arc2 | `a16_gemma_bf16_curve25_signal_recovery_20261012_v1`: 18,054 |

The 10-agent ARC1 summary is a mixed-serving recovery composite: 2,943
inherited responses plus 3,105 responses under the corrected context.
The 171 explicit zero-token context rejections were excluded from import and
corrected requests were measured separately; legitimate length-outs stayed in.
The other two 10-agent summaries have a single corrected serving origin.

The 25-agent ARC1 composite retains 5,749 original responses and 8,939 from the
October 9 recovery. ARC1-mid retains 579 from that recovery and 15,027 from the
October 12 recovery. Serving/decoding remained unchanged across the 25-agent
recoveries, but original conditions and replacement sampling remain labelled;
both summaries are flagged `homogeneous_serving_condition=false`. ARC2 at
25 agents contains all 18,054 responses from the October 12 condition and is
flagged `homogeneous_serving_condition=true`; it has no inherited samples.
Its two failed calls are length-outs and remain counted as incorrect attempts.

Two hard interruptions each lost 24 dispatched responses: the October 8 node
reboot and the October 11 signal-handler failure. Each recovery was registered
separately and replaced those attempts explicitly. Their original outputs and
usage cannot be reconstructed. The total original completion-token overhead
is **unknown**, with a combined upper bound of 48 × 32,768 = **1,572,864**
completion tokens. Original unknown prompt/total usage must also not be treated
as zero. Those lost attempts are additional to the known-call totals above.

Saved responses were imported without calling the model again. The subsequent
three Slurm allocation changes drained and saved outstanding calls, then
requeued successfully on October 14, 16 and 18. They add no new lost-response
sets. The completion audit found zero unpaired request/response outcomes in
all three 25-agent checkpoint stores.

## Completion status and remaining analysis

ARC2 at N=25 published all **18,054/18,054 calls** on October 19 at 08:46:46
America/Santiago. All three 25-agent checkpoint stores report `completed` and
`published`, with exactly matching request/response key sets. Their counts are
14,688 (ARC1), 15,606 (ARC1-mid) and 18,054 (ARC2), totaling **48,348/48,348**.
The controller emitted `registered_curves_completed` and released its replicas.
No jobs for the study account were active at the final observation.

The three completed 10-agent curves contain 19,908 calls. Across both group
sizes, the six completed curves contain **68,256 known, persisted calls**.
The unknown usage of the 48 interrupted original 25-agent attempts remains
separate, as described above.

Token-matched arm comparisons, uncertainty clustered by task, and any later
evolution/confirmation remain separate work. The descriptive tables do not
establish superiority of evolved social genomes, a causal benefit from larger
groups, or success on a final sealed held-out set.

## Artifacts and audit trail

[The result index](../runs/a16/cerberos/interim_20261015/PROVENANCE.md) lists the
source host and complete remote artifact roots for the original October 15
snapshot. The [completion index](../runs/a16/cerberos/completed_20261019/PROVENANCE.md)
adds the final ARC2 summary and
[completion.json](../runs/a16/cerberos/completed_20261019/completion.json), including
remote checksums and sizes for all six completed publications, paired-outcome
counts, completion events and clean-requeue receipts.

All six summary JSON files are byte-for-byte copies of their remote publications.
The five earlier files and their dated snapshot were not overwritten; their
hashes were checked again against Cerberos. Full raw completions, traces and
durable checkpoints remain on Cerberos. Local lightweight files were checked
after transfer.

This results-only publication does not include the uncommitted runner and
recovery implementation; the snapshot records its deployed source hashes.
The supplied scientific summaries contain all reported arm accuracies, token
counts, task fingerprints and sample-origin counts.
