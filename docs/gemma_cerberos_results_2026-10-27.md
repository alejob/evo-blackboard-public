# Completed Gemma Cerberos studies — 27 October 2026

## Sequential versus independent reviewer control

Protocol: [prospective local registration](reviewer_control_gemma_2026-10-26.md).
Execution completed 2026-10-27 06:13:56 America/Santiago. All 3,700 requests
have checksum-verified durable responses and scored records. The six owned
GPU jobs released their servers and ended. One independent-review call returned
an empty final message; it counts as a failure, with usage retained and no retry.
There were no length-outs or unresolved outcomes in this control.

We reused exactly 370 natural A39 candidate sets (37 tasks, ten sets/task),
not planted boards. Both arms see the same five original candidates and use
five new model calls. Independent reviews share no verdicts and are combined
by plurality. The sequential chain passes only its immediately preceding
parsed grid, rationale (300-character display cap) and confidence; its primary
answer is the final pass. No gold correctness or hidden thinking is forwarded.
Tasks were selected before this control from prior data; this is not a fresh
held-out benchmark or an evolutionary search result.

### Registered primary and descriptive secondary results

| Sample | Tasks / sets | Independent plurality | Sequential final | Sequential minus independent, pp (95% task-bootstrap CI) |
| --- | --- | --- | --- | --- |
| ARC1 — primary | 25 / 250 | 47.6% (119/250) | 44.0% (110/250) | −3.6 [−10.4, +3.6] |
| ARC2 — secondary | 12 / 120 | 77.5% (93/120) | 58.3% (70/120) | −19.2 [−33.3, −5.8] |
| All — secondary | 37 / 370 | 57.3% (212/370) | 48.6% (180/370) | −8.65 [−15.68, −1.62] |

The ARC1 primary does not establish a directional difference or equivalence.
The secondary comparisons favor the independent-plurality institution over
the sequential-final institution on this fixed sample, but they do not isolate
an anchoring mechanism or prove an intrinsic benefit of independent agents.

### Aggregation matters

Plurality among the five sequential verdicts was a preregistered descriptive
secondary outcome. It gives **45.2% on ARC1, 77.5% on ARC2 and 55.7% overall**.
Thus the large ARC2 loss disappears when the sequential arm also votes instead
of relying on its last verdict. The institution comparison changes both
information flow and final aggregation; a broad claim that serial review itself
causes the observed loss would be unwarranted.

An explicitly post-hoc CI analysis of that descriptive secondary aggregation
gives sequential-plurality minus independent-plurality differences of −2.4 pp
[−9.2, +4.4] on ARC1, 0.0 [−7.5, +6.7] on ARC2 and −1.62 [−6.76, +3.51]
overall. These are not additional confirmatory primary tests.

### Budgets and retention

Matched five calls and paired input-plus-output token **ceilings**; sequential
context overhead was charged against output allowance, without rollover.
Actual totals were 29,293,001 tokens for independent reviews and 29,592,987
for sequential reviews (about 1.0% more). No saved call exceeded its allowance.
This is not a claim of identical realized expenditure or runtime.

Lightweight [rows, summary, secondary analysis and completion audit](../runs/reviewer_control/cerberos/gemma_20261026/final/)
are retained in Git. Full raw traces remain on Cerberos at
`/home/tperezacle/gemma_reviewer_control_20261026_v1`.

## GPQA Diamond solo screen

Completed 2026-10-26 17:57:57 America/Santiago: 198 official questions,
eight answers each, 1,584/1,584 requests/responses, no failed/unreadable answers
or length-outs. Single-answer accuracy was **85.0%** and eight-answer plurality
**85.9%**. There were 156 reliable questions, 23 intermediate and 19 traps.
The 42 intermediate-or-trap questions do not reach the registered minimum of
50; no collaborative GPQA follow-up was launched.

[Summaries and per-question counts](../runs/gpqa/cerberos/solo_gemma_20261026/final/)
contain no questions, options or raw completions. Private inputs and raw traces
remain at `/home/tperezacle/gpqa_gemma31b_solo_20261026_v1` on Cerberos.

## A39 confirmation and evolution gate

The completed bank confirmation used 37 tasks, ten pools/task and 1,850
deliberator calls. Overall, voting scored 54.32% and the board 54.59%:
board minus voting +0.27 pp, task-bootstrap 95% CI [−8.11, +8.92]. The primary
confirmation criterion was not met. ARC1 alone was 46.8% versus 44.8%; ARC2
was 70.0% versus 75.0%. The fixed A10 cell rule still yielded HILL-12 and
NO-REWARD-12; cell existence is not authorization or evidence of evolutionary
success.

The audited recovery retained 895 confirmed responses and made 955 new calls,
including three explicitly authorized replacements of uncertain original
attempts. Original unknown attempts/cost provenance remains separate and is
not described as recovered output. Full artifacts remain at
`/home/tperezacle/a39_gemma_confirmation_recovery_20261026_v1`.

A reporting audit found the historical runner hardcoded zero failures in its
summary although ARC2's 600 durable calls contain one failed completion.
The [failure-count correction](../runs/a39/cerberos/recovery_20261026/final/confirm10_arc2/failure_count_correction.json)
preserves the original summary/hash. Accuracy, intervals, cell selection and
raw artifacts are unchanged: the failed call was already counted in pool
outcomes. The local runner is corrected separately for future runs.

The CPU-only A11-style surrogate power simulation completed 4,000 seeds per
scenario. Adoption-test power was 47.0% at the modeled full premium and 20.2%
at half premium. Those conditional modeled powers are not observed evolution
effects. Design review and a separate prospective registration remain gates;
**no live evolution was run**. [Power inputs/results](../runs/a39/cerberos/power_20261026/).

## Audit and publication scope

Frozen source-host registrations, manifests, checkpoints and historical
deployments were not modified by publication. Current working-tree reliability
fixes apply to future executions and are distinguished from the archived runs.
No GPQA question text, raw model responses, model weights, caches, virtualenvs
or credentials are included. GitHub publication and an unsent Kevin draft were
authorized by Alejandro on 2026-10-27; this report does not imply the draft
was sent or a branch was merged into main.

Publication checks: independent static review passed; 60 focused regression
tests passed, followed by the full offline suite (924 passed, 61 skipped,
one deselected). Live API and local-model integration markers were excluded.
