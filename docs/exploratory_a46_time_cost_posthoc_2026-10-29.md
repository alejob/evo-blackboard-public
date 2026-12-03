# A46 post hoc: how long each arm keeps you waiting, and what it costs (computed 2026-10-29, after the results; not registered)

**POST HOC, NOT REGISTERED.** Computed on 2026-10-29, after A46's results were known, from A46's rows and the call logs of A43 and A46, with A46's registered bootstrap. Free (no model calls). It changes nothing in A46's registered results (`docs/exploratory_a46_one_context_at_group_budget_2026-10-29.md`) or in the distribution post hoc (`docs/exploratory_a46_distribution_posthoc_2026-10-29.md`).

## Why

A46's registered test compared accuracy only, and found the group (A43's five deep judges, answer by vote) not distinguished from one judge continuing its own reasoning in one conversation. Thomas's point is that this is not the whole comparison: matching a serial chain's accuracy with parallel separate contexts in less time is itself significant. In the language of parallel computing, the group does more total work but has a shorter span (its longest chain of steps that must run one after another). Radner (1993) describes organizations as information processors in the same terms, trading total work for delay. The five judges can run side by side; the conversation's turns cannot, since each turn starts only after the previous one returns. This note puts a number on that trade with the data we have: output tokens, not seconds.

## Formal definition

- **Judging latency.** For a board b and an arm a, T_a(b) is the wall-clock time from the start of the judging stage (the proposals already posted) to the moment arm a's final answer exists. The proposer stage is the same for both arms and is excluded. End-to-end latency would be (P + T_C) / (P + T_G), with P the proposer stage's time, which pulls the ratio toward 1.
- **The group.** Five judge calls J_b, started together in separate contexts; the answer is their plurality vote, computed locally and instantly. T_G(b) = max over j in J_b of τ(j).
- **The conversation.** Turns c_1, ..., c_K (K at most 8), each starting only after the previous one returns. T_C(b) = sum over k of τ(c_k).
- **Time of one call.** τ(c) = o(c) + p(c) + β(c) · y(c), where o is a fixed overhead (network, queueing, time to first token), p is input processing (prefill), y is the call's output tokens **including hidden reasoning**, as the provider counts them, and β is seconds per output token. Hidden reasoning is almost all of the output: on A46's probe (`docs/a46_data/probe_reasoning.json`), 739 of Luna's 746 completion tokens and 700 of Haiku's 705 were reasoning tokens.
- **The proxy.** Set o = 0 and p = 0, and take β constant and common to both arms. Then T̂_G(b) = β · max_j y(j) and T̂_C(b) = β · Σ_k y(c_k). β cancels in the two statistics reported:
  - **R** = Σ_b T̂_C(b) / Σ_b T̂_G(b), the ratio of means, conversation over group;
  - **S** = the share of boards with T̂_C(b) > T̂_G(b).
  No seconds were measured or estimated. In parallel-computing terms, the sum of all calls' output is the work and the critical path is the span.
- **What each omission does to R.**
  - **Raises R** (the conversation is slower than the proxy shows): the per-call overhead o is paid once per turn in sequence, about 7 to 8 times a board (mean turns 7.4 on Luna natural, 7.1 on Luna planted, 8.0 on Haiku), against once for the group; the conversation's prefill grows with its history (it reads about 4.4 times the group's total input, all of it on its critical path, while the group's input is split over five calls running side by side); decoding is slower at long context.
  - **Lowers R:** the straggler effect (with random speeds, the slowest of five calls takes longer than the largest of their token counts at one common speed); contention when five calls share capacity (rate limits, one GPU); time spent on failed attempts, which are far more frequent on the group's side for Luna (see "Failed calls").
  - **Net sign unknown without measurement.**
- **Validation plan.** Log start, first-token and end times for every call; launch the five judges at the same instant; compute R in seconds with the same bootstrap; and regress call duration on output and input tokens to test the proxy.

## What was computed (`scripts/a46/time_cost_posthoc.py`, output `docs/a46_data/time_cost_posthoc.json`)

- **Inputs:** A46's rows and turn calls (`runs/a46/{luna,haiku}`), and A43's calls of its four new deep judges (`runs/a43/{luna,haiku}/calls.jsonl`, role `deep_judge`, keyed by part, task, board and `slot`). The fifth judge is A41's long judge, whose completion tokens the A46 row carries (`a41_long_completion`). Only successful attempts count. The script checks, board by board, that the calls add up to the row's own token counts (the conversation's completion tokens; the deep board's completion tokens), and stops if they do not.
- **Per board:** the group's critical path G(b) = the largest completion-token count among the judges that answered (the four A43 judges and A41's long judge); the conversation's critical path C(b) = the sum of completion tokens over its answered turns.
- **Reported, per set:** the registered accuracy difference, group minus conversation (`deep_board_correct` − `final_correct`), as a check; mean G and mean C; R and S; the output-token ratio (conversation `completion_tokens` over the group's `deep_tokens.completion`) and input-token ratio (`prompt_tokens` over `deep_tokens.prompt`), both ratios of means; and the price difference per board, conversation minus group, in cents at list prices ($0.10 per million input tokens, $0.50 per million output).
- **Bootstrap:** the registered one, A40's `clustered` (resample whole tasks with replacement from the sorted task list, `random.Random(20261026)`, 10,000 draws, interval from the sorted draws at int(0.025 × draws) and int(0.975 × draws) − 1). The ratios use `clustered_ratio`, which draws exactly the same tasks as `clustered`, draw for draw. Unit tests on synthetic data: `tests/test_a46_time_cost.py`.
- **Sensitivity, complete boards:** the same on the boards where all four of A43's new deep judges answered (A41's long judge always did) and the conversation answered at least one turn.

## Results

**Check:** the script reproduces A46's registered primary exactly: +1.4 [−3.0, +5.8] (Luna natural), −5.7 [−13.5, +1.6] (Luna planted), +6.2 [−1.9, +14.7] (Haiku natural), group minus conversation, in points.

### Waiting time, as output tokens on the critical path

| | Boards (tasks) | Accuracy, group − conversation (points) | Group path, mean | Conversation path, mean | **R**, conversation / group [95%] | **S**, conversation longer [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, natural | 640 (64) | +1.4 [−3.0, +5.8] | 12,845 | 23,926 | **1.86 [1.74, 2.01]** | 94% [90, 96] |
| Luna, planted | 192 (64) | −5.7 [−13.5, +1.6] | 12,589 | 23,543 | **1.87 [1.69, 2.06]** | 94% [90, 97] |
| Haiku, natural | 468 (39) | +6.2 [−1.9, +14.7] | 17,584 | 22,435 | **1.28 [1.19, 1.37]** | 79% [72, 85] |

### Tokens and price

| | Output tokens, conversation / group [95%] | Input tokens, conversation / group [95%] | Price per board, group / conversation (cents) | **Conversation − group** (cents) [95%] |
| --- | --- | --- | --- | --- |
| Luna, natural | 0.55 [0.52, 0.58] | 4.43 [4.02, 4.94] | 2.58 / 2.94 | **+0.36 [+0.24, +0.48]** |
| Luna, planted | 0.59 [0.54, 0.63] | 4.42 [4.01, 4.97] | 2.38 / 2.84 | **+0.46 [+0.32, +0.60]** |
| Haiku, natural | 0.34 [0.32, 0.37] | 4.46 [4.13, 4.91] | 3.76 / 3.17 | **−0.59 [−0.85, −0.36]** |

The conversation writes less but reads much more, since every turn rereads the whole conversation. At these list prices (output five times dearer than input), that makes it dearer than the group on Luna and cheaper on Haiku, where the group writes about three times as much.

### Sensitivity: complete boards only

| | Boards (tasks) | Accuracy, group − conversation (points) | Group path, mean | Conversation path, mean | R [95%] | S [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, natural | 589 (60) | +2.0 [−2.4, +6.6] | 13,091 | 24,998 | 1.91 [1.79, 2.05] | 94% [90, 97] |
| Luna, planted | 167 (57) | −3.0 [−10.3, +4.3] | 12,829 | 24,490 | 1.91 [1.71, 2.12] | 93% [89, 97] |
| Haiku, natural | 468 (39) | unchanged (no failures) | | | | |

**The time ratio is not sensitive to the failed calls.**

### Failed calls

- A failed attempt carries 0 tokens and is excluded on both sides.
- **Haiku:** no failures, in A43 or in A46.
- **Luna, A46:** 38 first attempts failed; 35 succeeded on their retry and 3 did not. One natural board (task b6f77b65_01, board 1) has no answered turn: its conversation path is 0 and, as registered, it counts as wrong.
- **Luna, A43:** 343 first attempts of the four new deep judges failed; 71 succeeded on their retry and 272 did not (8.2% of 3,328 calls, mostly one burst of connection errors, as A43 reported). On 43 natural boards and 22 planted boards all four failed, so the group's maximum there is A41's long judge alone, as in A43's own vote. On 7 more natural boards one or two failed, and on 3 more planted boards one failed, so the maximum there runs over three or four judges.

## What this means

- **On Luna, the group answers in about half the time, at accuracy not distinguished from the conversation's.** The conversation's critical path is about 1.9 times the group's, and longer on 94% of boards. The group pays for that speed with more total work: it writes about 1.7 to 1.8 times the conversation's output (0.55 and 0.59 the other way), though at list prices it is the cheaper of the two, by 0.36 to 0.46 cents a board, because the conversation rereads its history.
- **On Haiku, the group is faster by less:** the conversation's path is about 1.3 times the group's and longer on 79% of boards. Here the group writes about three times the conversation's output and costs about 0.6 cents a board more.
- **This supports Thomas's point, as a token proxy:** breadth matched the serial chain's accuracy (A46's registered result) on a shorter critical path. It does not say how many seconds that is.

## Caveats

- **The time measure is a token proxy, not seconds.** No per-call latency was logged, so nothing here is a measured time.
- **It assumes steady decoding speed, and that the five judges actually run side by side.** In these runs they did not: judge 1 is A41's call from an earlier run, judges 2 to 5 were scheduled by a pool of concurrent calls, and Haiku's A43 judges went through the Batch API. The proxy describes a deployment in which the five are launched together.
- **It ignores the conversation's round trips** (one per turn, up to eight) **and its rereading of a growing history.** Both add time to the conversation, so on these counts the proxy understates its delay. The straggler effect, contention and the group's failed attempts work the other way (see "What each omission does to R").
- **The intervals cover task-to-task variation only,** not the validity of the proxy.
- **Latency against throughput.** The speed advantage holds when calls can run in parallel and the question is how soon one answer arrives (latency-bound). Under fixed compute with many problems queued (throughput-bound), the group's extra output works against it: there its total work, not its span, sets the pace.
- **List price, not billed.** As billed, the conversation is cheaper than shown, because cached input is discounted (A46's Luna run: $12.13 at the registered prices, $6.92 as billed). The price columns use list prices for both models and both arms, not the discounted prices some runs paid (Luna's flex tier; the Batch API for A43's Haiku judges).
- **Post hoc.** The measures were chosen after A46's results were known. A timed replay (the validation plan above) would put intervals on actual seconds.
