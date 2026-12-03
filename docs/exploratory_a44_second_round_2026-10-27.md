# A44: does a group of deep judges do more than vote? (registered 2026-10-27, before any live call)

Exploratory. Kevin, 2026-10-27: "let's do collective intelligence thesis check", after being told that the gap A43 found is where a group could show it does something a vote cannot. It changes no earlier result. It builds on A40, A41 and A43 (pull requests 40, 42 and 44).

## Why

A43's deep board (five judges at Luna "xhigh" or Haiku "high", answer by plurality) beat one deep judge by 9 to 12 points. That gain is the jury-theorem gain of independent votes; voting over independent samples is a known technique ("self-consistency"). On A43's boards where all five judges answered, at least one of them is right on 89.6% (Luna, natural and planted together) and 89.7% (Haiku) of boards, but the vote is right on only 75.9% and 73.2%.

A free check on A43's records (2026-10-27, before this registration):
- On Luna's 99 boards in that gap, the right answer was held by one judge on 58 and by two on 41. On Haiku's 74, by one on 48 and by two on 26.
- Weighting votes by stated confidence (high 3, medium 2, low 1) does not close the gap: 75.6% (Luna, whose judges say "high" 93% of the time) and 74.5% (Haiku).

So counting, even weighted counting, leaves the minority's right answers on the table. A44 asks whether a round of review can recover them. If it can, and if it does better than simply asking more judges at the same number of calls, the group is doing something a vote cannot.

## Design (`scripts/a44/second_round.py`)

- **Boards:** A43's boards on which all five deep judges gave a readable answer: Luna 565 natural and 157 planted, Haiku 447 natural. A40's boards are redrawn by A40's code and checked against A40's `boards.json`. The five judges' vote is checked against A43's result on every board, failing closed.
- **Split boards:** the boards where the five judges do not all agree (Luna 366 natural and 118 planted, Haiku 290). Only these get new calls. On a unanimous board every institution keeps the common answer.
- **Two institutions, five new calls each per split board:**
  - **Second round:** five new deep judges, each shown the first round's five answers, rationales and confidences as the board's posted answers. They use plain_board's prompt and views, with view orders and seeds of their own (`a44second`). The answer is the plurality of the five second-round judges, as the plain board's answer is its judges' vote.
  - **Ten judges:** five more first-round deep judges, with A43's prompts and views for positions 1 to 5 and seeds of their own (`a44extra`). The answer is the plurality of all ten (A43's five first; ties to the earliest).
- **Chair:** the second round's first judge alone, read from the same calls, with no extra call.
- **Settings:** as A43: Luna "xhigh", Haiku "high", 65,536 output tokens.
- **Transport:** as A43. Luna goes on OpenAI's flex tier, synchronous. Its resend now also covers dropped connections ("endpoint unavailable"), which cost A43 264 calls in one burst; the request and its price are unchanged (`TransientRetry`, unit-tested). Haiku goes through the Batch API, one wave.
- **What the design leaves out:**
  - Unanimous boards are not reviewed, so a board where all five judges agree on a wrong answer cannot be rescued.
  - Boards with a failed first-round call are excluded.
  - Second-round judges see the first round's answers, not the original posted answers.

## Registered analysis (`scripts/a44/analyze_a44.py`; task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code)

Per model and part, over all the boards above (unanimous boards count, unchanged):
- **Primary 1:** the second round minus the five judges' vote. Does a round of review add to counting?
- **Primary 2:** the second round minus the ten judges' vote. At equal calls, does review beat asking five more judges?
- **Reading:** an institution wins if the 95% interval lies above 0; the other wins if it lies below 0; otherwise not distinguished.
- **Secondary:**
  - ten minus five; the chair minus five; all of these on split boards only;
  - rescues (the vote wrong, the institution right) and losses (the reverse) on split boards;
  - the share of the gap to "some judge is right" that each institution recovers;
  - how many second-round answers are new (not among the first round's), and how often the second round's vote is a new answer;
  - different answers per board in each round;
  - tokens; failures.

**What would count, written in advance:**
- **The second round beats both:** the group does something a vote cannot, at equal calls. A round of review recovers answers held by a minority.
- **It beats the five but not the ten:** review adds, but no more than more judges do.
- **It beats neither:** on these boards, counting deep judgments is as good as reviewing them.
- **It loses to the five:** review makes the group worse (it herds).

## Predictions (written before any live call)

1. **Primary 1:** the second round beats the five judges' vote on Luna by about 2 to 5 points, and may not be distinguished; on Haiku, not distinguished.
   - For: deep judges can check a candidate answer against the training pairs, which is easier than finding it.
   - Against: in A40, medium reviewers dropped right answers as often as they fixed wrong ones. In A33, Haiku's deciders rarely took up a correct dissent.
2. **Primary 2:** the second round and the ten judges are not distinguished on either model. Five more judges keep adding (A43: 72.1% with four judges, 75.0% with five), and review's rescues and losses are likely to offset.
3. **Ten minus five:** a gain of 1 to 4 points.
4. **Agreement:** the second round gives fewer different answers per split board than the first.
5. **The chair:** the chair alone does worse than the second round's vote.

## Price (from A43's tokens and cost per call at the discounted tiers)

| | Split boards | New calls | Expected | Ceiling |
| --- | --- | --- | --- | --- |
| Luna, "xhigh" | 484 | 4,840 | $13.2 | $20 |
| Haiku, "high" | 290 | 2,900 | $10.9 | $16 |
| **Total** | 774 | 7,740 | **about $24** | $36 |

Smoke tests before the full runs, through the same code:
- Luna: the first 2 split boards of each part, 40 calls, about $0.11.
- Haiku: the first 2 split boards, 20 calls in one batch, about $0.08.

## Stop rules

- Each run stops if its own spending passes its ceiling (Luna's read from its call log at the flex price, Haiku's from its batch ledger), or if the account balance falls below $60.
- A run with more than 10% of calls failed after retry is reported as not interpretable.
- **Watchers:** `scripts/a44/run_and_watch.py --run luna|haiku --detach`, logging to `runs/a44/watch_<run>.log`.

## Smoke tests (2026-10-27, through the same code; answers not part of the analysis, correctness not looked at)

- **Luna** (05:00 to 05:12 EDT): the first 2 split boards of each part, 40 new calls. None failed after retry. 4 calls were sent a second time by the usual retry after an empty reply ("finish_reason='error'"). Mean output: second round 6,047 tokens a call, extra judges 7,315. Mean prompt 6,506 tokens. $0.080, 11.4 minutes.
- **Haiku** (05:00 to 05:06 EDT): the first 2 split boards, 20 new calls in one batch. No failures or length-outs. Mean output: second round 5,268 tokens a call, extra judges 4,526. $0.033, 5.6 minutes.
- Nothing in the design changes. Both full runs are launched after this note is committed and pushed.

## Amendment (2026-10-27, 08:41 Chile time, UTC−3; before any A44 result was looked at)

Kevin, 2026-10-27: "you can resend the calls from the sleep".

- **What happened:** the Mac running the Luna run went to sleep for about an hour (about 07:24 to 08:18 Chile time). All 96 calls in flight timed out when it woke ("API completion endpoint timed out").
  - 92 were first attempts. The usual retry sent each of them again with a new seed, as for any failed call.
  - The other 4 were already retries, so they were lost. Under the registered rule they would abstain.
- **The change:** those 4 calls are sent again (`scripts/a44/resend_sleep.py`), with the same prompts and a seed of their own, and the rows and summary are rebuilt with them. No other failed call is resent, and Haiku is untouched.
- **Checks:**
  - The rebuild refuses to run unless the rows rebuilt from the run's own calls reproduce its rows file exactly, and unless each of the 4 is a timed-out failure in the run.
  - The run's own files are kept (`*_before_resend`).
  - The results are reported on the rebuilt rows, with the registered run's rows alongside as a check.
- **What was looked at before writing this:** only the error messages and positions of the failed calls in the call log, not any answer or its correctness.
- **Code:** `setup`, `board_rows` and `summarize` are split out of `second_round.py`'s main so the resend can reuse them, and the two judge functions take an optional seed offset (0 in the run). Rerun offline, the refactored code reproduces both fake runs' rows, calls and summaries exactly. The live runs were started from the code at 61bc396.
- **Cost:** 4 calls, under 2 cents.

## Second amendment (2026-10-27, 11:09 Chile time; before any A44 result was looked at)

- **What happened:** the Mac slept again during the Luna run, from about 09:18 to 09:26 Chile time, with the same result. 94 calls in flight timed out, 90 of them were retried as usual, and 4 that were already retries were lost.
- **The change:** these 4 are resent by the same script under the same rule, following Kevin's instruction for the first sleep. `LOST` now lists all 8. Each send writes a file of its own (`resend_calls.jsonl`, `resend_calls_2.jsonl`), and the rebuild reads both.
- **Where the run stands:** the Luna run finished at 11:05 with 4,840 calls. 13 failed after retry: the 8 lost to the two sleeps and 5 empty replies. The 5 empty replies are not resent.
- **What was looked at:** the same as before, only error messages and positions in the call log. The summary's accuracy means were not read.

## Results (appended 2026-10-27, after both runs; analysis as registered, on the Luna rows rebuilt with the 8 resent calls)

**Runs:**
- **Luna:** 4,840 calls, 06:12 to 11:05 Chile time, including the two sleeps. 5 calls failed after retry (empty replies). The 8 lost to the sleeps were resent, and all were answered. $12.52 at the flex price, from the call log, resends included.
- **Haiku:** 2,900 calls in one batch wave, 06:12 to 06:35 Chile time. None failed. $11.28, from the batch ledger.
- **Stop rules:** neither run passed its ceiling, and failures were far under 10%. A44 cost about $23.80 in all.
- **The resend:** no registered difference moves by more than 0.18 points between the rebuilt rows and the registered run's rows (`analysis_before_resend.json`, `posthoc.json`). No reading changes.

### Primary: all readable boards, unanimous boards included

| Model and boards | Boards (split) | Tasks | Five judges' vote | Second round | Ten judges | Second round minus five [95%] | Second round minus ten [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Luna, natural | 565 (366) | 60 | 75.8% | 78.4% | 78.9% | +2.6 [−0.7, +6.2] | −0.5 [−3.9, +2.9] |
| Luna, planted | 157 (118) | 56 | 76.4% | 83.4% | 82.8% | +7.0 [+0.7, +13.1] | +0.6 [−5.2, +6.6] |
| Haiku, natural | 447 (290) | 39 | 73.2% | 77.0% | 74.9% | +3.8 [−0.9, +8.3] | +2.0 [−3.2, +7.1] |

- **Primary 2:** the second round is not distinguished from ten judges on either model or part. At equal calls, a round of review does not beat asking five more judges.
- **Primary 1:** the second round beats the five judges' vote only on Luna's planted boards. On the natural boards of both models it is ahead, but not distinguished.
- **By the readings written in advance:**
  - On Luna's planted boards, "it beats the five but not the ten": review adds, but no more than more judges do.
  - On the natural boards of both models, "it beats neither": counting deep judgments is as good as reviewing them.
- **On split boards only** (`split_only` in `analysis.json`), the readings are the same:
  - Luna natural: +4.1 [−1.2, +9.3] over the five, −0.8 [−6.0, +4.4] against the ten.
  - Luna planted: +9.3 [+1.6, +17.4] and +0.9 [−7.0, +8.8].
  - Haiku: +5.9 [−1.3, +12.7] and +3.1 [−4.8, +10.9].

### Secondary

| | Luna, natural | Luna, planted | Haiku, natural |
| --- | --- | --- | --- |
| Ten minus five | +3.2 [+0.7, +5.9] | +6.4 [+2.6, +10.6] | +1.8 [−1.3, +5.0] |
| Chair alone minus five | −3.7 [−7.8, +0.2] | −1.9 [−10.0, +5.7] | +1.1 [−4.7, +6.8] |
| Some judge right (the ceiling) | 88.3% | 94.3% | 89.7% |
| Share of the gap to the ceiling recovered: second round / ten | 21% / 25% | 39% / 36% | 23% / 11% |
| Split boards, rescues / losses against the five's vote: second round | 41 / 26 | 17 / 6 | 36 / 19 |
| The same for ten judges | 32 / 14 | 11 / 1 | 27 / 19 |
| The same for the chair alone | 40 / 61 | 14 / 17 | 39 / 34 |
| Different answers per split board, first round to second | 2.77 to 2.01 | 2.55 to 1.89 | 2.67 to 1.90 |
| New answers per split board in the second round | 0.72 | 0.62 | 0.50 |
| Second round's vote is a new answer | 6.6% | 3.4% | 3.4% |
| Output tokens per split board: second round / five extra judges | 36,650 / 49,985 | 34,258 / 47,996 | 64,578 / 70,436 |
| Failed calls after retry: second round / extra judges | 1 / 4 | 0 / 0 | 0 / 0 |

### Predictions

1. **Second round minus five: partly supported.**
   - Luna natural: +2.6, not distinguished, as predicted.
   - Haiku: not distinguished, as predicted (+3.8).
   - Luna planted: +7.0, above the predicted 2 to 5 points, and distinguished.
2. **Second round minus ten, not distinguished on either model: supported** on all three.
3. **Ten minus five, a gain of 1 to 4 points: supported** on Luna natural (+3.2, distinguished) and Haiku (+1.8, not distinguished). Luna planted gained more (+6.4).
4. **Fewer different answers in the second round: supported** on all three (about 2.7 to about 1.9 or 2.0 per split board).
5. **The chair alone does worse than the second round's vote: supported** on Luna, and in direction on Haiku. Chair minus second round, computed after the runs from the registered rows (`posthoc.json`):
   - Luna natural: −6.4 [−9.2, −3.6].
   - Luna planted: −8.9 [−14.5, −3.8].
   - Haiku: −2.7 [−5.9, +0.4].

### What this adds to A40 to A43

- **The gap, and who closes it.**
  - A43 found that at least one of the five deep judges is right on about 90% of boards, while their vote is right on about 75%.
  - A round of review recovers a fifth to two fifths of that gap. Five more independent judges recover about as much, at the same number of calls.
  - On this test, the group does not do something a vote cannot.
- **How review differs from more judges.** Review moves more boards in both directions. On Luna's natural boards it rescues 41 boards and loses 26, against 32 and 14 for ten judges. The reviewers converge, from about 2.7 answers per board to about 2.0, and their vote is rarely an answer no first-round judge gave (3% to 7% of split boards).
- **One reviewer at the end loses what a vote keeps.** The chair, one reviewer reading all five answers, does worse than the five judges' vote on Luna (40 rescues, 61 losses on natural boards). This is the same pattern as A40's chain and Gemma's sequential control (Alejandro, 27 October).
- **Tokens.** Second-round judges think less than fresh judges: about 27% fewer output tokens per split board on Luna and 8% fewer on Haiku. So at equal calls, review is the cheaper of the two, and on Luna it matched ten judges with about a quarter less output. This is descriptive; a comparison at equal tokens was not registered.
- **Across Luna, Haiku and Gemma.** The board's gain comes from combining several deep judgments. Neither passing verdicts along in sequence (A40, Gemma's control) nor a round of review (A44) beats that combination at equal calls.

### Post hoc: review against more judges at equal cost (2026-10-27, after the results; not registered)

Second-round judges wrote fewer output tokens than the extra judges, so at equal calls review was the cheaper of the two. This check asks whether it beats more judges at equal cost. It compares the second round's vote with the vote of the five judges plus k of the five extra judges, averaged over every k-subset, for k = 0 to 5 (`scripts/a44/posthoc_equal_cost.py`, `posthoc_equal_cost.json`).

- **What review cost:** on Luna, the second round cost as much as 3.6 extra judges in output tokens, or 3.8 in price. On Haiku, 4.6 in both.
- **Equal cost, Luna:** the second round minus five plus four judges:
  - natural boards: −0.1 [−3.6, +3.4];
  - planted boards: +1.8 [−4.1, +7.8].
  - With three extra judges: +0.5 [−2.9, +3.9] and +2.8 [−2.7, +8.6].
- **Equal cost, Haiku:** with four extra judges, +2.1 [−2.8, +6.9]; with five, +2.0 [−3.2, +7.1].
- **Accuracy by number of extra judges:**

| Extra judges | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, natural (second round: 78.4%) | 75.8% | 76.7% | 77.6% | 77.9% | 78.5% | 78.9% |
| Luna, planted (83.4%) | 76.4% | 78.5% | 78.8% | 80.6% | 81.7% | 82.8% |
| Haiku (77.0%) | 73.2% | 74.0% | 74.5% | 74.5% | 74.9% | 74.9% |

- **Reading:** at equal cost, review is not distinguished from more judges on either model. On Haiku it is about 2 points ahead at every size, but every interval reaches below 0. The check was run under a stop rule set before it: a win would justify a registered test on new boards, and no win closes the cost question. By that rule, the cost question is closed for these boards.
