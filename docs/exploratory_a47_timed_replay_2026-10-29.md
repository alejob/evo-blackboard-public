# A47: a timed replay of the group and the one continuing judge, in seconds (registered 2026-10-29, before any paid call)

Exploratory. Kevin's go, 2026-10-29: "Go ahead with the timed replay, up to $15." The $15.00 covers everything, smoke tests included. It changes no earlier result. It builds on A43 (the deep board) and A46 (the one-context judge, and its post hoc look at time).

## Why

A46 (registered) found that one judge reconsidering in one conversation, for up to 8 rounds with its full reasoning carried forward, was not distinguished in accuracy from five deep judges voting (A43's deep board), on Luna and on Haiku. A post hoc analysis then compared their time with a token proxy (`docs/exploratory_a46_time_cost_posthoc_2026-10-29.md`). The group's five judges run side by side, so its waiting time is that of its slowest judge. The conversation's rounds run one after another, so its waiting time is the sum of its rounds. Measured as output tokens on that critical path, the conversation's wait was 1.86 times the group's on Luna's natural boards [1.74, 2.01] and 1.28 times on Haiku's [1.19, 1.37]. No seconds were ever measured.

A47 measures seconds. The point at stake is Thomas's: if parallel separate contexts match a serial chain's accuracy in less time, that is itself significant. In the language of parallel computing the group does more total work but has a shorter span; Radner (1993) describes organizations as information processors that trade total processing for delay in the same way. The token proxy leaves out fixed overheads per call, input processing (which grows with the conversation's history), stragglers among the five judges, contention, and time lost to failed attempts. Some of these favour the group and some the conversation, so the sign of the error is unknown without measuring.

## The metric (fixed before any paid call)

- **Judging latency.** For board b, T_a(b) is the wall-clock time in seconds from the start of judging (the proposals already posted) until arm a's final answer exists.
- **The group.** T_G(b) = (the latest end time among its five judge calls, including any retries) minus (the common launch time).
- **The conversation.** T_C(b) = (the end of its last answered round) minus (the launch of its first round). It includes the local work between rounds.
- **Primary statistic.** R = Σ_b T_C(b) / Σ_b T_G(b), the ratio of means, conversation over group.
- **Companion.** S = the share of boards with T_C(b) > T_G(b).

## Design (`scripts/a47/timed_replay.py`)

- **Boards.** Natural boards only, from A43's set (the same posted answers; A40's boards, redrawn by A40's code and checked against A40's `boards.json` before any call). For each task (sorted), 2 boards are drawn with a fixed seed (`stable_seed("a47pick", model, task)`); the first of the two is the 1-per-task sample, so the smaller sample is nested in the larger. The whole list is then put in a fixed shuffled order (`stable_seed("a47order", model)`), which is the order of processing.
  - Haiku: 2 per task, 39 tasks, 78 boards.
  - Luna: 2 per task, 64 tasks, 128 boards, unless the sizing rule below cuts it to the 64 first draws.
  - The board list, both models, in processing order: `docs/a47_data/boards.json` (in this commit). On these boards A43's deep board was right on 81.2% (Luna, 128 boards) and 69.2% (Haiku, 78).
- **Both arms are run fresh on every sampled board.**
  - **G, five deep judges:** A43's `deep_judge` for positions 0 to 4, with A43's prompts (plain_board's prompt and view for each position; position 0's prompt is A41's long-judge prompt, which A43 read from A41's call log rather than calling again), schema, model and setting (Luna effort "xhigh", Haiku "high"), 65,536 output tokens. The answer is the plurality of the five, ties to the earliest judge (A43's rule).
  - **C, the one-context judge:** A46's `converse`, unchanged: turn 1 is A41's long-judge prompt; each later turn carries every earlier turn back, reasoning included, followed by A46's "reconsider from scratch" message; the conversation stops at that board's A43 deep-board completion tokens, at 8 rounds, or at a turn that fails after its one retry, and its answer is its last answered turn.
  - **Seeds.** Each request's seed is the one the reused code computes, salted (`stable_seed("a47", seed)`), so neither arm repeats an earlier run's request. Luna's requests carry a seed; Haiku's carry none (A40's request fields).
  - No prompt is changed. The unit tests check G's prompts against A40's views and C's first prompt against A41's long-judge prompt.
- **Paired simultaneous launch.** For each board, G's five calls and C's first round are six threads that wait at one barrier and then on one event; the event is released at one instant, t0 (the common launch time). Every attempt records `time.monotonic()` and `time.time()` at dispatch (just before the request is built and sent) and at its end, its attempt number, whether it failed and how, prompt and completion tokens (reasoning included, as the provider counts them), cached input tokens, OpenRouter's reported cost, the provider OpenRouter reports, the service tier if the response carries one, the HTTP attempt count, and the finish reason. The dispatch skew among G's five calls (the spread of their first dispatch stamps) and C's offset from t0 are recorded per board; both should be milliseconds.
- **Board concurrency: 16 boards in flight**, so about 96 calls in flight at the start. A board holds its slot until both arms are done. Boards are taken in the registered order.
- **Transport.** Synchronous through OpenRouter, never batch (batch timing would be meaningless).
  - **Haiku:** as A46, pinned to Anthropic with no fallbacks, A40's request fields (temperature 1.0, no top_p or seed), at list price ($0.10 / $0.50 per million input / output tokens). This differs from A43's deep board, which used the Batch API; model, provider, setting and request fields are the same.
  - **Luna:** A43 and A46 used OpenAI's flex tier with up to 6 resends 30, 60, ... seconds apart on flex's "temporarily unavailable". Flex has variable queueing latency, and those waits would contaminate the timing, hurting the 8-round conversation more than the parallel group. **A47 uses OpenAI's standard tier** (provider routing `{"order": ["openai"], "allow_fallbacks": false}`; $0.10 / $0.50 per million, twice flex's $0.05 / $0.25, from OpenRouter's endpoint listing on 2026-10-29) **if, at the smoke-measured price, the run fits the cap with at least 1 board per task**; otherwise flex, reported as a limitation. In neither case are there flex resend waits. The smoke test checks the tier from the price: each call's reported cost against its tokens at the tier's prices (cached input at the cache price). The decision is recorded in an addendum commit before the full run.
- **Retries.** One retry per failed call (A43's and A46's `one_call`); the failed attempt's time counts in T, since it is real latency. No other waits are added. The HTTP client's own transport retry (up to 4 attempts on 429, 5xx and dropped connections, 1 to 4 seconds apart) is unchanged from A43 and A46; its time counts too, and each attempt records how many HTTP attempts it took.
- **Spend** is OpenRouter's reported cost per attempt (`usage.cost`), summed in the run's own ledger (`attempts.jsonl`). The key is shared, so spend is never inferred from the account balance. An attempt that comes back without a cost is priced at the tier's list prices and flagged.

## Sizing rule (registered)

After the smoke test, the full-run cost per model is projected as the smoke boards' mean reported cost per board times the number of boards. The total projected (Luna + Haiku + smoke spend already incurred) must be at most $14.00.
1. If 2 boards per task on both models fit, use that (Luna on the standard tier).
2. Else cut Luna to 1 board per task.
3. Else (still over) also cut Haiku to 1 board per task.
4. If even that does not fit with Luna on the standard tier, the same steps are tried with Luna on flex (reported as a limitation); if nothing fits, the full run is not launched and this is reported.

**Expectation before the smoke test** (from A43's tokens on these boards at list prices and A46's billed conversation costs on the same boards; standard tier for Luna at twice A46's flex bill): Luna about $0.044 a board (group $0.026, conversation $0.018), $5.6 for 128 boards; Haiku about $0.069 a board (group $0.038, conversation $0.032), $5.4 for 78. About $11 in all, so the first branch should hold.

## Stop rules (registered)

- **Ceilings.** Per-model ceilings are set from the projection, adding up to at most $14.00 minus the smoke spend (in proportion to the projections). The runner launches no new board once a model's measured spend, plus an allowance for each board still in flight, reaches its ceiling; boards in flight finish. The allowance (twice the smoke-projected cost of a board) is a strict tightening of "stop at the ceiling", added so that 16 boards in flight cannot carry the total past $15.00.
- **Hard caps.** The watcher (`scripts/a47/run_and_watch.py`) ends a run at once if its own spend passes its hard cap; the hard caps plus the smoke spend add up to at most $15.00.
- **Failures.** The run stops launching boards if more than 10% of finished calls have failed after their retry (checked once at least 50 calls have finished). Such a run is reported as not interpretable.
- **Balance.** Checked through OpenRouter's credits endpoint by the existing tooling (A30's watcher functions, which never print the key) before launch and every 2 minutes: no launch unless the balance exceeds $60 plus the run's hard cap; a STOP file (no new boards) under $62; the run ends at once under $60.
- **Watchers:** `python scripts/a47/run_and_watch.py --run haiku --detach`, then `--run luna --detach`, one model at a time, each under `caffeinate -i`, logging to `runs/a47/watch_<run>.log` and writing `runs/a47/watch_<run>.done` at the end. The settings each run uses (tier, boards per task, ceiling, allowance, hard cap) are written into the watcher by the addendum commit.

## Registered analysis (`scripts/a47/analyze_a47.py`; output `docs/a47_data/analysis.json`)

Task-clustered bootstrap, 10,000 draws, seed 20261026, resampling tasks with replacement exactly as A40's `clustered` (`scripts/a40/analyze_a40.py`); ratio statistics use `clustered_stat`, a task-level variant that draws the same tasks, draw for draw, and computes the statistic on the pooled boards of each draw. Per model:
- **Primary:** R in seconds with its 95% interval; S with its interval; mean and median T_G and T_C in seconds.
- **The token proxy on the same calls:** R_tok = Σ_b (C's output tokens over its answered turns) / Σ_b (the largest output among G's answered judges), A46's post hoc definition; and R / R_tok with its interval, both from the same resample (does the proxy track seconds?).
- **Proxy validation:**
  - per arm, a least-squares fit of call duration on input and output tokens, duration = o + a × input + b × output, over answered attempts: o, a, b and R²;
  - decode speed per call (output tokens / duration) by arm and by the conversation's round number, to detect contention or a slowdown at long context;
  - a straggler measure: the mean over boards of (the latest end among G's five judges) minus (the end of the G judge with the most output tokens), both from t0.
- **Accuracy** of G (vote) and C (final answer) on this sample, descriptive only (the sample is small), with G minus C and its interval.
- **Transport:** provider and service tier by arm, and the share of calls whose reported cost matches the tier's prices. If the mix differs materially between the arms (more than 5 percentage points in the dominant provider's share, or in the share of calls at the tier's price), R is also reported on the boards whose every attempt went to the dominant provider at the tier's price.
- **A check by separate code** (`scripts/a47/recompute_r.py`): R recomputed from the raw launch and attempt records only (not from the rows), before the primary is trusted.

## Readings, fixed in advance

- **R's interval above 1 on both models:** the group answers faster in seconds than one continuing agent, at A46's matched accuracy; Thomas's claim holds in seconds.
- **R's interval below 1 on both models:** the conversation is faster; the token proxy misled.
- **Otherwise:** mixed or not distinguished, reported model by model.
- **The proxy:** if the interval of R / R_tok includes 1, the token proxy is adequate for these runs; otherwise we report which way it errs (above 1: the proxy understates the conversation's relative wait; below 1: it overstates it).

**Prediction:** R > 1 on both models. No directional prediction for R against R_tok: overheads and input processing favour the group; stragglers and contention favour the conversation.

## Fake test (2026-10-29, offline, the full design)

`--mode fake` on every registered board of both models (128 Luna, 78 Haiku), through the same code with a timed fake transport (each call sleeps 0.01 s plus a small time per token): the paired launch held (G's dispatch skew at most 14 ms, C's offset from t0 at most 33 ms, with 96 threads starting together), every conversation ran its rounds in sequence, and the analysis and the separate recompute ran end to end and agreed on R to four decimals. Unit tests: `tests/test_a47_timed_replay.py` (paired launch and the timing fields; the reused prompts and the salted seeds; a failed attempt counted in T_G, and a failed last turn left out of T_C; the critical-path arithmetic; the ratio statistics and their bootstrap, which draws exactly A40's tasks; the least-squares fit; the straggler measure; the sample and its order; the analysis against the separate recompute; the registered board list redrawn exactly and the ceiling stopping new boards, the last two only where the local run files exist).

## Smoke test and sizing (2026-10-29, appended before the full run; nothing above is changed except as stated here)

- **Smoke test:** the first 2 boards of each model's registered order, real API, the full protocol, both models at once (`runs/a47/smoke_luna`, `runs/a47/smoke_haiku`; not part of the analysis).
  - **Luna, standard tier:** 26 calls (10 judges, 16 rounds). One attempt failed and was retried (an immediate 502, "provider_unavailable", after 1.1 s; its time counts in T_G); none failed after retry. Both conversations ran 8 rounds, with reasoning returned and carried on every round. T_G 92.4 s and 50.4 s; T_C 209.8 s and 101.4 s. Dispatch skew among the five judges 3.9 and 1.6 ms; C's offset from t0 2.0 and 0.5 ms. $0.0919 as reported, 3.5 minutes.
  - **Haiku:** 26 calls, none failed. T_G 93.1 s and 62.1 s; T_C 74.5 s and 153.5 s; skew 5.5 and 2.4 ms; C's offset 1.6 and 5.7 ms. $0.1417 as reported, 2.6 minutes.
  - **Provider and tier:** every answered call reports OpenAI (Luna) or Anthropic (Haiku) as provider and "default" as service tier. Each answered Luna call's reported cost equals its tokens at the standard tier's prices exactly (ratio 1.000 on all 26, with cache writes at $0.125 and cache reads at $0.01 per million; it would be 2.000 at flex's prices), so the routing served the standard tier, not flex or the faster tier. Haiku's costs match its list price exactly.
  - **Not anticipated by the design:** on Luna, C's first round is byte-identical to the judge at position 0 (both are A41's long-judge prompt), and OpenAI's prompt cache served almost all of C's first-round input from that judge's cache write (4,261 of 4,264 tokens on one board). Prompts are about 4,000 to 11,000 tokens, a small part of a call's work, so this is recorded as a caveat and nothing is changed.
- **Sizing rule:** Luna $0.0460 a board × 128 = $5.88; Haiku $0.0709 × 78 = $5.53; with the smoke's $0.23 already spent, $11.64, under $14.00. **The first branch holds: 2 boards per task on both models, Luna on the standard tier.**
- **Ceilings** ($14.00 − $0.23 = $13.77, in proportion to the projections): Luna $7.09, Haiku $6.66.
- **One change to the stop rules, made here before the full run:** the allowance for each board in flight is one projected board cost (Luna $0.046, Haiku $0.071), not two. With two, the rule would stop launching boards at about four fifths of Haiku's list even at the projected price (16 boards in flight × $0.142 = $2.27 held back against a $6.66 ceiling, with about $5.5 expected). One projected board per board in flight still covers what those boards have left to spend, since the measured spend already includes what they have used.
- **Hard caps** (the watcher ends a run at once): each ceiling plus $0.49, Luna $7.58 and Haiku $7.15; with the smoke spend, at most $14.96.
- **Order:** Haiku first, then Luna, one model at a time (`scripts/a47/run_and_watch.py`, settings in its `RUNS`).

## Results (appended 2026-10-29, 17:40 Chile time, after both runs; analysis as registered; nothing above was changed)

### The runs

- **Haiku:** 78 boards (39 tasks), 16:39 to 16:49 Chile time (UTC−3), 9.1 minutes. 1,014 calls (390 judges, 624 rounds), none failed, none retried; the HTTP client never needed a second attempt. Every conversation ran 8 rounds; reasoning was returned on 99.7% of calls and carried on every round of 76 of the 78 conversations. Every call reports Anthropic and service tier "default", and its reported cost equals its tokens at list price. $5.516 as reported (group $2.974, conversation $2.542).
- **Luna, standard tier:** 128 boards (64 tasks), 16:49 to 17:35 Chile time, 45.5 minutes. 1,598 calls (640 judges, 958 rounds); 17 attempts failed and were retried (13 on the group's side, 4 on the conversation's), none failed after retry. Of the 13 on the group's side, 4 were **length-outs**: the judge wrote the full 65,536 output tokens without an answer, after 655 to 786 seconds each, on 3 boards; the other 9 were provider errors (5 an immediate 502, 4 an empty reply after 57 to 119 seconds). 113 conversations stopped at 8 rounds and 15 at their target; reasoning was returned on every answered call and carried on every round of every conversation that had more than one. Every answered call reports OpenAI and "default", and its reported cost equals its tokens at the standard tier's prices (ratio 1.000 on all 1,598), so no call went to flex or the faster tier. $5.900 as reported (group $3.628, conversation $2.272).
- **Spend:** smoke $0.234, Haiku $5.516, Luna $5.900: **$11.649 in all**, under Kevin's $15.00 and the projected $11.64. No stop rule fired; no board was skipped. Launch: the five judges' dispatch stamps were 3.7 ms apart on average on Luna (at most 21.9 ms) and 6.1 ms on Haiku (at most 58.7 ms); the conversation's first round went out 7.1 and 8.2 ms after t0 on average. The separate recompute from the raw launch and attempt records gives the same R to four decimals on both models (`docs/a47_data/recompute_r.json`).
- **Data:** `docs/a47_data/analysis.json`; rows, launches, summaries and the timed attempt records (one per attempt, without response bodies) in `docs/a47_data/{luna,haiku}_*`; the full logs in `runs/a47/luna` and `runs/a47/haiku`.

### Primary: judging latency in seconds

| | Boards (tasks) | T_G mean / median (s) | T_C mean / median (s) | **R**, conversation / group [95%] | **S**, conversation longer [95%] |
| --- | --- | --- | --- | --- | --- |
| Luna, natural | 128 (64) | 161.3 / 120.2 | 271.0 / 234.2 | **1.68 [1.34, 2.05]** | 89.8% [83.6, 95.3] |
| Haiku, natural | 78 (39) | 72.2 / 63.7 | 96.2 / 81.8 | **1.33 [1.22, 1.46]** | 82.1% [73.1, 91.0] |

**By the registered reading ("R's interval above 1 on both models"): the group answers faster in seconds than one continuing agent, at A46's matched accuracy; Thomas's claim holds in seconds.** The one continuing judge kept the user waiting 1.68 times as long as the five judges on Luna and 1.33 times as long on Haiku, and longer on about nine boards in ten (Luna) and eight in ten (Haiku). **The prediction (R > 1 on both models) is supported.**

### The token proxy against seconds

| | R_tok (output tokens on the critical path) [95%] | R / R_tok [95%] | Reading |
| --- | --- | --- | --- |
| Luna, natural | 1.90 [1.70, 2.12] | 0.88 [0.77, 0.99] | the proxy overstates the conversation's relative wait |
| Haiku, natural | 1.29 [1.17, 1.41] | 1.035 [1.015, 1.062] | the proxy slightly understates it |

The token proxy got the direction right on both models and the size roughly (1.90 against 1.68 seconds on Luna, 1.29 against 1.33 on Haiku), but by the registered rule it is not adequate on either: both intervals of R / R_tok exclude 1, in opposite directions. On these calls R_tok is close to A46's post hoc values on the full board sets (1.86 and 1.28).

**Why, from the proxy checks:**
- **Duration is almost exactly linear in output tokens, at the same speed in both arms** (least squares over answered calls):

  | | n | o (s) | a (s per 1,000 input) | b (s per 1,000 output) | R² |
  | --- | --- | --- | --- | --- | --- |
  | Luna, group | 640 | 2.80 | −0.54 | 10.86 | 0.976 |
  | Luna, conversation | 958 | 0.39 | −0.04 | 10.82 | 0.982 |
  | Haiku, group | 390 | 3.47 | −0.51 | 4.05 | 0.981 |
  | Haiku, conversation | 624 | 1.70 | −0.03 | 3.85 | 0.989 |

  Output speed is the same for a judge and a conversation round (about 92 tokens a second on Luna, 250 on Haiku); the fixed overhead per call is a few seconds; input tokens get small negative coefficients, so longer inputs did not make calls slower once their output is accounted for.
- **No slowdown at long context or under load.** Luna's output speed per call is flat across the conversation's rounds (mean 92.0 to 95.4 tokens a second in every round, against 94.8 for the judges), although rounds 5 to 8 read a median of 26,000 to 31,000 input tokens (about 47,000 to 55,000 at the 90th percentile), against a median of about 7,000 for the first. On Haiku the first round runs at 249.7 tokens a second, like the judges (250.0), and later rounds at 206 to 221: rounds 3 to 8 are short (a median of 730 to 960 output tokens in 3.5 to 4.6 seconds), so the fixed overhead weighs more, which is what the fit's o predicts, not a slower decode.
- **Stragglers and failures are what pull Luna's seconds below its tokens.** The judge that wrote the most was also the last to finish on 88% of Luna's boards and 86% of Haiku's; the mean gap between the last judge's end and that judge's end was 12.4 s on Luna (median 0) and 0.9 s on Haiku. Luna's mean is driven by its failed attempts, which count in seconds (the registered metric) but not in tokens (the proxy counts answered calls only): the 4 length-outs alone took 2,867 seconds on 3 boards, all on the group's side.
- **Post hoc, not registered** (`scripts/a47/posthoc_failures.py`, `docs/a47_data/posthoc_failures.json`): on the 113 Luna boards where no attempt of either arm failed, R = 1.90 [1.67, 2.13], R_tok = 1.92 [1.68, 2.16], and R / R_tok = 0.99 [0.97, 1.01]. So on clean boards the token proxy tracks seconds on Luna almost exactly; the gap in the registered statistic comes from the 15 boards with a failed attempt, mostly the group's length-outs. Haiku had no failed attempts; its small gap (1.035) is consistent with the fixed overhead paid once per round, 8 times in sequence, against once for the group.

### Accuracy on this sample (descriptive; the sample is small)

| | Group, vote | Conversation, final | Conversation, round 1 | Group − conversation [95%] | A43's deep board on these boards |
| --- | --- | --- | --- | --- | --- |
| Luna, natural (128) | 73.4% | 71.1% | 56.3% | +2.3 [−7.0, +11.7] | 81.3% |
| Haiku, natural (78) | 66.7% | 60.3% | 60.3% | +6.4 [−5.1, +18.0] | 69.2% |

As in A46, the two arms are not distinguished in accuracy. The fresh group's vote is below A43's deep board on the same Luna boards (73.4% against 81.3%), but its single judges are not: they were right 63.9% of the time against 63.3% for A43's deep judges on these boards (Haiku 59.5% and 58.5%), so the gap is the vote's draw-to-draw variation at this sample size, not a changed judge.

### Transport

Each model's arms ran on one provider and one tier: OpenAI's standard tier (Luna) and Anthropic (Haiku), "default" service tier on every answered call, reported cost at the tier's price on every answered call. The only attempts with no tier recorded are 13 failed Luna attempts, whose error replies carry none (9 of them carry no provider either). The mix does not differ between the arms, so the registered same-provider sensitivity was not triggered.

### What this means

- **Thomas's point holds in seconds.** On these boards the group matches the one continuing judge's accuracy (A46, and again here) and answers sooner: by a ratio of 1.68 on Luna and 1.33 on Haiku, about 110 seconds a board on Luna (161 against 271) and 24 on Haiku (72 against 96). Parallel separate contexts buy the same accuracy with a shorter span, and here at a higher price as billed: 2.8 against 1.8 cents a board on Luna and 3.8 against 3.3 on Haiku (the conversation's reread history is billed at the cache price, which A46's post hoc list-price comparison did not count).
- **The token proxy was a good guide.** With output speed constant within a model and the same in both arms, waiting time is nearly proportional to the output tokens on the critical path, as A46's post hoc assumed. What it leaves out mattered in one direction on each model: failed attempts on Luna (which cost the group, whose five calls give five chances to hit a slow failure) and the per-round overhead on Haiku (which costs the conversation).
- **Where the group's time goes.** The group's wait is its slowest judge, and on Luna a single length-out (an 11 to 13 minute call that returns nothing) can set it. A group that answered as soon as a majority of its judges agreed, or that cut off a judge at the others' pace, would cut that tail; A47 does not test that.

### Caveats

- **One time-of-day sample on one afternoon** (Thursday, 16:39 to 17:35 Chile time), with whatever load the providers carried then; the key is shared with other work, which may have run at the same time. Seconds measured at another hour, or another day, may differ in level; the ratio is a within-board comparison, launched at one instant, so load that hits both arms alike cancels.
- **Board concurrency 16** (about 96 calls in flight at the start) throughout; a single board run alone could show different overheads.
- **Luna on the standard tier**, not the flex tier of A43 and A46 (flex's queueing would have contaminated the timing); flex's latency is not measured here.
- **The prompt cache.** On Luna, the conversation's first round is byte-identical to the group's judge at position 0 and was mostly served from that judge's cache write; since longer inputs did not make calls slower here, this should not matter for the times.
- **Small sample for accuracy** (78 and 128 boards); accuracy is descriptive only. One task family (ARC-AGI), two models.
- **The proposer stage is excluded** (it is the same for both arms); end-to-end ratios would be closer to 1.
