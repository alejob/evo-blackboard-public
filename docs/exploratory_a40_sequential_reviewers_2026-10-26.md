# A40: reviewers in sequence against the board's independent judges (registered 2026-10-26, before any full-run call)

Exploratory. Kevin's go, 2026-10-26: "Go", after Alejandro's "Great, please proceed with the test. I'll also run on Cerberos, after your pull request, to have the same experimental setup." (26 Oct). It changes no earlier result.

## Why

Alejandro asked whether a group of calls to one model is anything more than a series of calls, and proposed a control: one reviewer working through the proposals again and again on the same budget. Part of that control is already in our data. Each judge on a board reads the five proposals on its own, so one judge alone is a single reviewer. On A17's planted boards with one right answer among five, one judge found it 47.3% of the time and five judges together 62.0% (+14.7 [+9.7, +19.4]; post hoc, 61 tasks). What the data cannot answer is the sequential version, in which each review sees the one before.

That is a real institutional difference:
- **The board** combines five independent judgments.
- **The chain** passes one judgment forward and revises it. Later reviewers can correct an earlier mistake, or anchor on it.

This test compares the two directly, on the same boards, at the same number of calls.

## The two institutions

Both read the same five posted answers, shown with their reasons and confidence, and each spends five calls after the proposals.

- **The board:** 5 judges, each reading the posted answers on its own; the board's answer is the plurality of the judges' answers.
  - This is the plain board of every earlier run: `scripts/a23/common.plain_board`, with the same prompts, views and seeds.
  - The unit test checks that the five judge calls are plain_board's, byte for byte.
- **The chain:** 5 reviewers in sequence.
  - **Reviewer 1** is the board's judge 1: the same prompt and seed, so one call serves both institutions.
  - **Reviewer k (k = 2 to 5)** gets the board's judge-k prompt, with one block inserted after the proposals: "A reviewer before you read the same proposals and gave the verdict below. The reviewer may be wrong: weigh the verdict on its merits." Then comes the verdict of the latest earlier reviewer whose reply was readable: its answer grid, reasons and confidence. Each reviewer sees only that one verdict, as described to Alejandro.
  - **The chain's answer** (registered) is its last readable verdict. The plurality of the chain's five verdicts is also recorded.
- **Per board:** 9 calls (5 judges and 4 more reviewers).

## Boards

No proposer calls: every posted answer comes from the model's bank of earlier blind answers.

- **Natural boards.** For each task on the model's own confirmation lists, random draws of 5 of the model's banked answers, without replacement, seeded per task and board (seed 140001). Each model's confirmation lists are its middle band, chosen by A10's rule.

  | Model | Tasks (ARC-AGI-1 + middle + ARC-AGI-2) | Boards per task | Boards | Bank |
  | --- | --- | --- | --- | --- |
  | GPT-6 Luna | 64 (25 + 12 + 27), A10's lists | 10 | 640 | A17's loader: A10, A12 and A14 call logs |
  | Claude Haiku 5.5 | 39 (17 + 7 + 15), A30's lists | 12 | 468 | A32's loader: A30's call logs |
  | Gemma 4 31B (run by Alejandro on Cerberos) | 37 (13 + 12 + 12), A39's lists | 16 | 592 | the handoff bank (PR 37) |

- **Planted boards (Luna only):** A17's version A boards with exactly one correct answer among the five (A17's code and seed 117001, checked against A17's committed rows): 64 tasks, 3 boards each, 192 boards.

## Models and transport

- **Luna:** `openai/gpt-6-luna` on OpenAI's flex tier through OpenRouter (`{"order":["openai/flex"],"allow_fallbacks":false}`). Flex is synchronous and billed at half the list price ($0.05 / $0.25 a million tokens; checked on a test call on 2026-10-26: $0.0000019 billed, against $0.0000038 on the standard tier).
  - Medium effort, 32,768 tokens. The requests are the ones every Luna run sends (temperature 0, which Luna ignores, and a seed).
  - Earlier Luna runs used the standard tier. Both of Luna's institutions here use the same tier, so the comparison is unaffected.
  - **Why the tier changed:** the synchronous smoke test priced the standard tier at about $22 for Luna, which with Haiku would have made about $35, against Kevin's go of about $20. A batch smoke test (2 boards) was then sent through OpenRouter's Batch API. Its first wave was still unanswered after 28 minutes, and five waves in a row could take a day, so it was stopped and the flex tier tested instead.
- **Haiku:** `anthropic/claude-haiku-5.5` through OpenRouter's Batch API pinned to Anthropic (A30's client): temperature 1.0, no top_p or seed, medium effort, 32,768 tokens, answer cache, stragglers of up to 200 sent synchronously at full price.
  - Wave 1 queues the five judges of every board; waves 2 to 5 each queue the next reviewer of every board.
  - Every board is then read from the cache. The unit test checks that this final read sends nothing.
- **Gemma:** Alejandro's endpoint on Cerberos, with the same script and the same rule for drawing boards (`--model-set gemma --endpoint ...`), synchronous, temperature 1.0 as in its curves.

## Registered analysis (`scripts/a40/analyze_a40.py`; task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026)

Per model, on the natural boards:
- **Primary:** board accuracy minus chain accuracy, on the same boards.
  - The board beats the chain if the 95% interval lies above 0.
  - The chain beats the board if it lies below 0.
  - Otherwise the two are not distinguished at this size.
- **Secondary:**
  - the chain minus judge 1 alone;
  - the board minus the chain's own plurality;
  - both institutions on boards where reviewer 1 is wrong, and where it is right;
  - how often reviewer 2 keeps a wrong verdict from reviewer 1, and how often any reviewer keeps the verdict it saw;
  - outcomes by the number of correct posted answers (0 to 5);
  - outcomes by benchmark;
  - tokens per board for each institution.
- **Luna's planted boards:** the same quantities. On these boards one correct answer is always among the five.

## Predictions (written before any full-run call)

1. **The board beats the chain** on every model's natural boards (primary interval above 0). Combining independent judgments is what gave the board its gain over one judge. A chain is closer to one judgment revised four times. For Luna we expect a gap of roughly 5 to 10 points.
2. **The chain at least matches its first reviewer:** chain minus judge 1 is 0 or positive. Some later reviewers correct a mistake.
3. **Anchoring:** when reviewer 1 is wrong, reviewer 2 keeps its answer more than half the time, and the board's advantage over the chain is larger on those boards than where reviewer 1 is right.
4. **On Luna's planted boards** (one right answer among five) the board beats the chain.

If the chain matches or beats the board anywhere, that is a result too: it becomes a candidate institution for the evolution's menu.

## Expected precision

At 468 to 640 boards on 39 to 64 tasks, the primary interval should be about ±4 to ±5 points wide. A gap under about 5 points may not be distinguished.

## Smoke tests (2026-10-26, before the full runs; answers not part of the analysis)

All on the first task in order (103eff5b, ARC-AGI-1), through the same code:
- **Luna, standard tier:** 4 boards (2 natural, 2 planted), 36 calls, no failures, retries or length-outs. $0.0997 at list price ($0.0028 a call), 4.4 minutes. Board right on 4 of 4, chain on 3 of 4.
- **Luna, Batch API:** 2 boards. The first wave (10 calls) was accepted by OpenAI but unanswered after 28 minutes; stopped (see above).
- **Luna, flex tier:** 2 boards, 18 calls, no failures. $0.0226 at the flex price, 3.8 minutes.
- **Haiku, Batch API:** 3 boards, 27 calls. Waves 1 to 3 came back complete, with no failures, in 8 to 14 minutes each. Wave 1 was billed $0.0013 a call. The run's end is appended below.

## Price (from the token history of these exact tasks' plain boards)

The confirmation pools ran this same board (five judges, same prompt) on every task here: A10 for Luna, A30 for Haiku. Their mean cost per call gives the projection.
- **Luna:** $0.0031 a call on ARC-AGI-1, $0.0018 on the middle list, $0.0035 on ARC-AGI-2. That is 7,488 calls, about $22.45 at list price and **about $11.23 at the flex price**.
- **Haiku** (batch price): $0.0024, $0.0017 and $0.0027 a call. That is 4,212 calls at 12 boards per task, **about $10.14**. Fifteen boards per task would have cost $12.67, so the count was set to 12 to keep the total near Kevin's go.
- **Total: about $21.4,** plus a few percent for stragglers sent synchronously and for retries.

## Stop rules

- Each run stops if its own spending passes $15. Luna's is read from its call log at the flex price; Haiku's from its batch ledger, which records what finished batches report, plus an allowance for each request still in a batch.
- Either run also stops if the account balance falls below $60.
- A run with more than 10% of calls failed after retry is reported as not interpretable.
- **Watchers:** `scripts/a40/run_and_watch.py --model-set luna|haiku --detach`, logging to `runs/a40/watch_<model>.log`.

## Results (appended 2026-10-26, after both runs; analysis as registered)

### The runs

- **Haiku smoke test, end:** waves 4 and 5 came back complete and the final read sent nothing. In all, 27 calls, no failures, $0.0364.
- **Luna:** 832 boards (640 natural, 192 planted), 7,488 calls.
  - **Cost:** $11.17 at the flex price.
  - **Time:** 383 minutes, including about 3.5 hours paused while the laptop slept.
  - **Failures:** 143 calls (1.9%) failed after retry, from flex outages ("temporarily unavailable") and timeouts after the sleep; 479 were retried. No length-outs.
- **Haiku:** 468 boards, 4,212 calls in 8 batches.
  - **Cost:** $10.10 by the batch ledger.
  - **Time:** 287 minutes.
  - **Failures:** 1 call failed after retry and 6 were retried. 7 calls hit the length limit (their cost is included).
- **Stop rules:** neither run hit one, and both are under the 10% failure line. Total spent: $21.27.
- **Data:** `docs/a40_data/` holds the Luna, Haiku, and Gemma rows and
  summaries; the registered analyses (`analysis.json` and `analysis_gemma.json`);
  Haiku's batch ledger; and the post hoc file below.

### Primary: board minus chain, on the same boards

| Model and boards | Boards (tasks) | Board | Chain (last verdict) | Board minus chain [95%] | Registered reading |
| --- | --- | --- | --- | --- | --- |
| Luna, natural | 640 (64) | 54.2% | 49.7% | +4.5 [0.0, +9.1] | not distinguished: the interval reaches 0 (2.4% of resamples fall below 0) |
| Haiku, natural | 468 (39) | 50.4% | 53.0% | −2.6 [−7.5, +2.6] | not distinguished |
| Luna, planted | 192 (64) | 56.8% | 55.7% | +1.0 [−7.3, +9.4] | not distinguished |

The rule for "the board beats the chain" is an interval lying above 0. Luna's lower end is exactly 0, so Luna is not distinguished, at the edge.

### Secondary (points; 95% intervals)

| | Luna, natural | Haiku, natural | Luna, planted |
| --- | --- | --- | --- |
| Judge 1 alone | 42.2% | 41.5% | 38.0% |
| Chain minus judge 1 | +7.5 [+2.8, +12.0] | +11.5 [+6.6, +16.2] | +17.7 [+8.9, +26.6] |
| Plurality of the chain's five verdicts | 56.7% | 53.2% | 55.7% |
| Board minus that plurality | −2.5 [−5.6, +0.6] | −2.8 [−7.1, +1.5] | +1.0 [−5.2, +7.8] |
| Reviewer 1 wrong: boards; board / chain | 370; 26.2% / 33.0% | 274; 20.1% / 36.5% | 119; 35.3% / 45.4% |
| Board minus chain there | −6.8 [−12.4, −1.1] | −16.4 [−22.3, −10.7] | −10.1 [−21.6, +1.7] |
| Reviewer 1 right: boards; board / chain | 270; 92.6% / 72.6% | 194; 93.3% / 76.3% | 73; 91.8% / 72.6% |
| Board minus chain there | +20.0 [+14.1, +26.8] | +17.0 [+10.4, +24.6] | +19.2 [+9.4, +29.0] |
| Reviewer 2, shown a wrong verdict: keeps it / corrects it | 33.5% / 24.6% | 39.9% / 21.3% | 33.9% / 26.6% |
| Reviewers 2 to 5 keep the verdict they see | 52% to 58% | 58% to 67% | 50% to 57% |
| Tokens per board: board / chain | 62,805 / 64,945 | 84,347 / 87,011 | 63,171 / 65,498 |

- Conditioning on reviewer 1 also conditions the board, because judge 1 is one of the board's five votes. The two conditional rows show where each institution makes its mistakes; they are not a clean measure of anchoring.
- **By the number of correct posted answers** (in `analysis.json`): with none correct, the chain did as well as the board or better (Luna 26.5% against 25.6%, Haiku 26.2% against 15.9%). With two or more correct, the board was ahead in six of eight cells. The exceptions were Haiku with three correct, where the chain led, and Luna with five, a tie on 4 boards.
- **By benchmark:** the board was ahead on both Luna lists. Haiku's chain was ahead on ARC-AGI-1 (49.3% against 42.7%) and behind on ARC-AGI-2 (58.9% against 62.8%).

### The predictions

1. **The board beats the chain on every model's natural boards: not supported.**
   - Luna's gap, +4.5, is in the predicted direction but below the predicted 5 to 10 points, and its interval reaches 0.
   - Haiku's point estimate favours the chain.
   - Neither is distinguished.
2. **The chain at least matches its first reviewer: supported** on all three sets, with every interval above 0.
3. **Anchoring: not supported, and the conditional half came out reversed.**
   - Reviewer 2 keeps a wrong verdict from reviewer 1 34% to 40% of the time, not more than half.
   - Where reviewer 1 is wrong, the chain does better than the board (significantly for both models on natural boards). Where reviewer 1 is right, the board is 17 to 20 points ahead.
4. **On Luna's planted boards the board beats the chain: not supported** (+1.0 [−7.3, +9.4]).

### Post hoc checks (not registered; labelled as such; `scripts/a40/posthoc_a40.py`)

- **Boards with no failed call.**
  - Luna natural: 572 boards, +4.0 [−0.7, +8.6].
  - Haiku: 467 boards, −2.6 [−7.5, +2.6].
  - Luna planted: 184 boards, +1.6 [−7.0, +10.4].
  - The readings are unchanged (`docs/a40_data/analysis_posthoc_no_failed_calls.json`).
- **What a reviewer does with the verdict it is shown** (reviewers 2 to 5 whose reply was readable, pooled):

  | | Shown a right verdict, drops it | Shown a wrong verdict, makes it right |
  | --- | --- | --- |
  | Luna, natural | 25.4% (293 of 1,153) | 25.8% (326 of 1,266) |
  | Haiku, natural | 18.6% (160 of 858) | 21.8% (214 of 983) |
  | Luna, planted | 24.6% (85 of 346) | 29.3% (116 of 396) |

  - **Correction (same day):** the first version of this table counted unreadable replies as dropped or still-wrong verdicts. It is now limited to readable replies, and the reading is unchanged.
  - Each review moves about as many right verdicts to wrong as wrong to right.
  - A single chain with fixed rates like these would settle near (rate of fixing) / (rate of fixing + rate of dropping): 50.3% for Luna and 53.9% for Haiku, close to the chains' final 49.7% and 53.0%.
  - In fact the start still matters a great deal (Luna's chain ends right 72.6% of the time after a right start and 33.0% after a wrong one), because boards differ in difficulty. This is a rough descriptive reading, not a fitted model.
- **The chain's answer after each reviewer:**

  | | After 1 | 2 | 3 | 4 | 5 | Board |
  | --- | --- | --- | --- | --- | --- | --- |
  | Luna, natural | 42.2% | 45.8% | 49.4% | 49.7% | 49.7% | 54.2% |
  | Haiku, natural | 41.5% | 45.9% | 47.2% | 48.9% | 53.0% | 50.4% |
  | Luna, planted | 38.0% | 47.9% | 46.9% | 53.1% | 55.7% | 56.8% |

  Luna's chain stops improving after the third reviewer and stays below the board. Haiku's is still rising at the fifth, and passes the board only there.

### What this means

- **Overall:** at this size, five reviewers in sequence neither beat nor lost to five independent judges, for either model. We expected independence to win, and it did not show.
- **Different mistakes:**
  - The board holds on to a right first judgment (93% against 73% to 76%).
  - The chain recovers from a wrong one more often (33% to 37% against 20% to 26%).
  - The chain is not so much anchored as unsettled: its reviewers change the verdict they are shown a third to a half of the time.
- **Taking all five verdicts:** the plurality of the chain's five verdicts was at least level with the board on both models (not distinguished). Most of what the chain loses comes from answering with its last verdict alone.
- **Alejandro's question** (is a group of calls more than a series of calls?): on these boards, five calls that pass one verdict forward did about as well as five independent calls combined by plurality. Both beat a single call by 7 to 19 points. The gain over one call does not depend on the judgments being independent here.
- **For the evolution's menu (Luna and Haiku):** by the registration's own
  rule, the chain's plurality matched the board, making it a candidate
  institution; its plurality variant remains the natural form to offer. The
  Gemma run below shows that using only the chain's last verdict can lose to
  the board.
- **Gemma (Alejandro, on Cerberos):** results appended below. The registered
  cross-model prediction that the board beats the chain on every model remains
  unsupported: Luna and Haiku were not distinguished, although Gemma's
  model-specific comparison supports the board.

### Gemma 4 31B results (appended 2026-10-29; registered analysis)

The natural-board run used 16 bank-drawn boards for each of the 37 A39
confirmation tasks (592 boards; 5,328 calls). It completed with zero failed
calls, zero transport retries, zero length-outs, and no unknown outcomes. The
condition was BF16 with native Gemma thinking enabled, temperature/top-p 1,
65,536-token context, and a 32,768-token completion limit. The complete
compact summary and board-level rows are retained in `docs/a40_data/`;
full runtime artifacts remain on Cerberos at
`/home/tperezacle/gemma_a40_20261028_v1`.

#### Registered comparison

| Gemma, natural boards | Accuracy | Registered contrast [95% task-clustered interval] | Reading |
| --- | ---: | ---: | --- |
| Independent board (five judges, plurality) | 63.34% | — | — |
| Sequential chain (last readable verdict) | 52.03% | Board − chain: **+11.32 pp [+6.25, +16.55]** | Board beats chain |
| Sequential chain (plurality of its five verdicts) | 63.01% | Board − chain plurality: +0.34 pp [−2.53, +3.55] | Not distinguished |
| Judge 1 alone | 47.97% | Chain − judge 1: +4.05 pp [−1.01, +9.12] | Not distinguished |
| Plurality of the five initially posted answers | 41.22% | — | Baseline, not a judge |

Intervals use the registered 10,000-resample task-clustered bootstrap (seed
20261026). The primary interval lies entirely above zero, so the registered
Gemma comparison supports the board over the chain when the chain returns only
its last verdict. The chain's own five-verdict plurality is statistically
indistinguishable from the board at this sample size. The 41.22% figure is the
vote over the five *posted proposals*; it is not single-judge accuracy.

#### Secondary results

- When reviewer 1 was wrong (308 boards), board accuracy was 33.12% and chain
  accuracy 36.36%; board − chain was −3.25 pp [−10.36, +3.37], not
  distinguished.
- When reviewer 1 was right (284 boards), board accuracy was 96.13% and chain
  accuracy 69.01%; board − chain was +27.11 pp [+19.59, +36.03]. These
  conditional results are descriptive of where the institutions make errors;
  conditioning on reviewer 1 also conditions one of the board's five votes.
- Among readable reviewer-2 replies shown a wrong reviewer-1 verdict, 20.1%
  kept it and 29.2% corrected it. Reviewers 2–5 kept the verdict they saw in
  44.3%, 46.7%, 48.4%, and 50.9% of readable cases, respectively.
- By benchmark: ARC-AGI-1 (400 boards), board 55.25%, chain 49.00%; ARC-AGI-2
  (192 boards), board 80.21%, chain 58.33%.
- By number of correct posted proposals:

  | Correct posted | Boards | Board | Chain last | Vote of 5 posted |
  | ---: | ---: | ---: | ---: | ---: |
  | 0 | 165 | 30.30% | 23.64% | 0.00% |
  | 1 | 188 | 65.96% | 49.47% | 13.30% |
  | 2 | 147 | 78.23% | 73.47% | 86.39% |
  | 3 | 59 | 91.53% | 71.19% | 100.00% |
  | 4 | 29 | 96.55% | 75.86% | 100.00% |
  | 5 | 4 | 100.00% | 100.00% | 100.00% |

- Mean tokens per board: 78,944 for the independent board and 80,405 for the
  chain.

#### Conclusion

For Gemma, five independent judgments combined by plurality outperformed a
five-reviewer sequence when only the final sequential verdict was used. The
sequence's plurality over all five verdicts recovered board-level accuracy;
the data therefore distinguish the *final-verdict rule*, not the mere fact
that calls were sequential. This is a model-specific result: it does not
change the cross-model prediction's failure, because Luna and Haiku were not
distinguished. The chain's gain over a single judge was also not distinguished
from zero. This corrects the earlier informal read of 41.22% as single-judge
accuracy; the single judge was 47.97%.
