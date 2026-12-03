# A17 proposal: a planted-board test of the board's mechanism (not registered)

A design for discussion with Alejandro, who asked (2026-09-30) to find out exactly where the board's advantage comes from, starting at 10 agents. Nothing here has been run. If adopted, it gets its own registration, price and go before any call.

## What we already know, and what is missing

The reward curves already contain several ablations of the designated board (5 propose, 5 deliberate, everyone reads every proposal, reasons and confidence posted, deliberators decide):
- a second look without any proposals adds little or nothing, so the gain comes from reading other agents' answers, not from a second attempt;
- reading only two proposals pays less than reading all five;
- posting reasons and confidence pays more than posting answers alone;
- when one or two of the five posted proposals are right, the board is right far more often than voting is when a correct answer is in the minority (Figure 5).

All of that is observational. Tasks with a correct minority on the board differ from other tasks in difficulty and in how their wrong answers cluster, so the comparison is confounded. The missing piece is a controlled manipulation: fix the task, vary how many correct answers are on the board, and measure what the deliberators do.

## Design

- **Boards.** For each task, build boards of five posted proposals with exactly k correct answers, k = 0 to 5, drawn from that model's own earlier proposals on that task (same proposer format: grid, reasons, confidence). Positions are shuffled. Three boards per task and k, each with fresh draws.
- **Wrong answers, two versions.**
  - (A) *As they come:* the 5 − k wrong proposals are drawn in proportion to how often each wrong answer occurred, so clustered errors stay clustered.
  - (C) *False consensus:* the 5 − k wrong slots all carry the task's most common wrong answer.
- **Deliberators.** Five per board, the designated board's prompt (`render_deliberator_prompt` with read scope all and reasons and confidence shown); the board's answer is their plurality.
- **Optional (B):** the same boards as (A) with answers only, no reasons or confidence, to measure what the reasons carry.
- **Tasks:** the 64 hill-region tasks of Figure 4 (37 ARC-AGI-1, 27 ARC-AGI-2), keeping only tasks with enough correct and wrong proposals on file for k = 5 and k = 0.
- **Size:** 64 tasks x 6 values of k x 3 boards x 5 deliberators = 5,760 calls per version. For GPT-6 Luna at the curves' average of about $0.003 per call, roughly $20 per version: about $40 for (A) and (C), $60 with (B). A few hours of wall time.

## Measures

- **Board recognition curve:** the share of boards the deliberators get right, by k.
- **Vote on the same board:** the plurality of the five posted proposals, by k, computed with the same voting rule.
- **The mechanism contrast:** board minus vote at k = 1 and k = 2, where a correct answer is in the minority. Recognition predicts a large positive gap. Herding to the majority predicts a gap near zero or negative.
- **Discovery:** the share right at k = 0, when no posted proposal is right.
- **Stability:** at k = 4 and k = 5, how often the deliberators abandon a correct majority.
- **Per deliberator:** the share of individual deliberators who answer correctly, by k (recognition at the level of a single agent, separate from the vote).
- **Intervals:** task-clustered bootstrap, ARC-AGI-1 and ARC-AGI-2 reported separately.

## Why it matters

It turns claim 4 of the paper outline (deliberators recognize a correct minority answer) from an observation into a controlled result, and it tells us whether the reasons and confidence are what the deliberators use. Version (C) also asks whether a board can resist a false consensus, the case where voting cannot help at all.

## Who runs what

- **GPT-6 Luna:** on the API, from the proposals already on file (the A10, A12 and A14 call logs), at the price above.
- **Gemma 4 31B:** on Cerberos, from Gemma's own curve proposals, once its 10-agent curve exists. Gemma's answers vary across attempts (2.4 distinct answers of 4 on the API screen), so its boards will have correct minorities to recognize, and the comparison across the two models is itself informative.
