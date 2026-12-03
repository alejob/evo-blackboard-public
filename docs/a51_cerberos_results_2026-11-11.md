# A51: owned-hardware race on Cerberos — results

## Scope and provenance

Registered exploratory study: [A51](exploratory_a51_owned_hardware_2026-11-05.md), originally commit `11ff1938ad753075d02cd944e5153cf3132bfd41`, merged in #56. This is the dedicated A51 race, not the post-hoc A40 judging-step comparison in #58.

Gemma 4 31B, BF16, local revision 842da379, temperature/top-p 1, native thinking enabled, 32,768 output-token ceiling and 86,016 context. The board and conversation had separate one-GPU servers. Load is simultaneous problems per pair, not GPU count. Up to six GPUs were allocated concurrently.

Source host: `cerberos` (authorized SSH alias `zopi`). Full source artifacts remain at `/home/tperezacle/gemma31b_a51_20261105_v1/operator_runs/`. Source analysis: `/home/tperezacle/gemma31b_a51_20261105_v1/analysis/a51_joint_03_zkcev/`.

Execution used an independently frozen operational overlay, commit `558aa49811f91d497c6955d7a05193523b6ca10e`, deployed at `/home/tperezacle/a51_operator_20261110_v1`. It added raw-response durable checkpoints, exact context admission and scheduler-owned continuation without changing scientific prompts, decoding, scoring or sampling. No interrupted timed pools were replayed. The smoke completed two problems and is excluded from analysis.

The sizing addendum and prediction were recorded on Cerberos before step-2 inference. Their publication here is retrospective; their original source is `analysis/sizing_addendum_20261109.json` and `analysis/prediction.json` under the study root. The 1,000 GPU-hour sizing ceiling was an operator planning choice, not a user-imposed limit. The fixed rule selected 105 problems.

## Registered primary outcomes

Each race load contains 105 problem instances from 103 ARC tasks. These are repeated conditions on the same sample, not 315 independent tasks. D is board accuracy minus the conversation's latest completed answer at the board's finish time. Intervals resample whole ARC tasks, 4,000 draws, as registered.

| Load | Board accuracy | Conversation at T_B | D (percentage points; 95% CI) | Mean T_B | Pools / board-GPU hour |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.38% | 43.81% | +8.57 [+0.95, +16.19] | 1,054.14 s | 2.8131 |
| 3 | 53.33% | 42.86% | +10.48 [+0.95, +19.42] | 1,303.89 s | 7.1072 |
| 6 | 53.33% | 38.10% | +15.24 [+6.67, +24.04] | 1,980.32 s | 9.4918 |

The primary accuracy contrast is load 1; the other loads are registered secondaries, with no multiplicity-adjusted claim here. No pool lacked a completed conversation round by T_B, so the registered sensitivity analysis gives the same D.

The other primary outcome, hardware price, is **3.9108**: conversation-alone pools/GPU-hour divided by board-at-load-6 pools/board-GPU-hour. The conversation alone, 16 in flight, achieved 37.1206 pools/GPU-hour with 41.90% accuracy, versus 9.4918 and 53.33% for the board at load 6. Derived correct answers/GPU-hour were 15.5535 versus 5.0620. These throughput estimates use the registered steady-window rule, not the whole-run wall time; the board denominator counts its GPU only, not the conversation GPU used to measure its comparator. No confidence interval for the hardware-price ratio is supplied by the registered analyzer.

Thus the board was more accurate at matched elapsed time in this sample, while the conversation alone delivered more correct answers per GPU-hour. Neither statement implies universal superiority or exactly matched realized token use.

## Secondary findings and prediction checks

- Mean board latency increased by factors 1.2369 and 1.8786 at loads 3 and 6 relative to load 1 (prospective predictor: 1.2649 and 2.1907).
- The hardware price was 3.9108, against the measured-input prospective prediction 3.5543.
- The conversation had completed an average 2.1810, 2.6571 and 4.1238 rounds at T_B. This is far below the original illustrative expectation near 13–15; the illustration is not the measured-input prediction.
- Stopping when three deliberators agree would save 4.26%, 3.74% and 6.35% of board time at loads 1, 3 and 6, retaining the board's answer under the registered rule.
- The point estimate of D rose by more than the initially anticipated five points at load 6. This is descriptive, not a tested causal effect of load.

## Reproducibility caveat

The registered output-length repeat check found no identical lengths in the matched calls across loads (1,370 comparisons for load 3 and 1,377 for load 6). Conversation-alone correctness agreed with race-at-load-1 matched-time correctness on 73.33% of problems. That is agreement in correctness, not equality of answer text. Identical seeded requests did not yield deterministic replay, so differences between loads must not be attributed solely to hardware load. The matched-time comparisons remain paired within each race.

## Integrity and reproduction

All main-stage durable requests and responses paired and passed checksum/request-hash validation: conversation 229/229; load-1 parts 462/462, 465/465 and 458/458; load 3 1,434/1,434; load 6 1,588/1,588. Load 1 had one length-out followed by its permitted scientific retry; no final failures remained. No other main stage had failed attempts or length-outs. Every stage completed 105 unique problem instances, with no blocked receipt. No study jobs remained in the queue at the completion check.

The registered analyzer reproduced every board vote/finish time and every conversation answer at T_B. Export run names preserve distinct allocation/part identities, necessary for correct per-run steady windows. The JSON analysis was reproduced locally with exact equality to the Cerberos result.

`docs/a51_data/` contains the registered text-free export (grids hashed, attempts without response bodies; `messages` is a count), analysis, slowdown measurement and prospective sizing/prediction. Raw completions, prompts, model weights and checkpoints are not published.

Reproduce from repository root:

    python scripts/a51/analyze.py

This CPU-only command recounts the export and rewrites `docs/a51_data/analysis.json`; it makes no model calls. No new inference was performed for this report.
