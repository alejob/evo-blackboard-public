# A43: a board of deep judges against one deep judge (registered 2026-10-27, before any full-run call)

Exploratory. Kevin's go, 2026-10-26: "run the xhigh board test too", on the design and price given to him (about $20). It changes no earlier result. It builds on A40 and A41 (pull requests 40 and 42).

## Why

A41 found that one judge thinking longer beat A40's board of five medium judges on both models, while using a third to two-fifths of the board's thinking (Luna −11.4 [−17.0, −5.9] at effort "xhigh"; Haiku −7.7 [−13.5, −1.9] at "high"). That leaves open whether more judges add anything once each one thinks deeply. If a board of five deep judges beats one deep judge, combining judgments still pays on top of depth. If it does not, then on these boards depth is what counts and breadth adds nothing.

## Design (`scripts/a43/deep_board.py`)

- **Boards:** A40's own boards (Luna 640 natural and 192 planted; Haiku 468 natural), redrawn by A40's code and checked against A40's `boards.json` before any call.
- **The deep board:** five judges at A41's matched setting (Luna "xhigh", Haiku "high"), each with 65,536 output tokens.
  - **Judge 1** is A41's long judge on that board. Its answer is read from A41's call log, and no new call is made.
  - **Judges 2 to 5** are new calls with `plain_board`'s prompts and views for those positions (the views A40's judges 2 to 5 saw) and seeds of their own (`a43deep`).
  - The unit test checks the prompts against `plain_board`.
  - The board's answer is the plurality of the five (ties to the earliest judge, as everywhere).
- **Compared with:** A41's long judge alone (a member of the deep board, as A40 compared judge 1 with its board), and A40's medium board.
- **Transport as A41:** Luna on OpenAI's flex tier, synchronous; Haiku through the Batch API, one wave.

## Registered analysis (`scripts/a43/analyze_a43.py`; task-clustered bootstrap, 10,000 resamples of tasks, seed 20261026, A40's code)

Per model and part:
- **Primary:** the deep board minus the long judge alone, on the same boards.
  - The deep board wins if the 95% interval lies above 0; the long judge wins if it lies below 0; otherwise not distinguished.
- **Secondary:** the deep board minus A40's medium board; how many different answers the deep board's five judges give, against A40's medium judges; output tokens per board; outcomes by the number of correct posted answers; failures.

## Predictions (written before any full-run call)

1. **The deep board beats the long judge by less than the medium board beat a medium judge** (A40: 12 points on Luna, 9 on Haiku). We expect a gain of about 2 to 6 points, and it may not be distinguished.
   - Our reason: deeper judges agree more, so a vote has less to correct.
   - A41's long judge (65.6% on Luna) is already near what a single answer can reach on these boards when the right answer is among the posted ones.
2. **The deep board beats A40's medium board clearly,** by at least 10 points on Luna.
3. **The deep board's judges give fewer different answers per board than A40's medium judges.**

## Smoke tests (2026-10-27, through the same code; answers not part of the analysis)

- **Luna:** 4 boards (the first 2 natural and the first 2 planted), 16 new calls.
  - None failed after retry. One call was retried after flex answered "Flex processing is temporarily unavailable" (502), as through much of that night.
  - Mean output: 5,414 tokens a call. $0.028, 5.3 minutes.
- **Change made after the smoke test, before any full-run call:** Luna's transport now waits and resends the same request, up to 6 times with growing waits (30 s, 60 s, and so on), when flex answers "temporarily unavailable". The request and its price are unchanged (`FlexRetry`, unit-tested). Without it, an outage would turn into failed calls.
- **Haiku** (appended at 01:03 EDT, after Luna's full run had started and before Haiku's): 2 boards, 8 new calls in one batch, no failures or length-outs; mean output 5,290 tokens a call; $0.0139, 8.2 minutes. Nothing in the design changes.

## Price (from A41's token counts at the discounted tiers)

| | New calls | Expected | Ceiling |
| --- | --- | --- | --- |
| Luna, "xhigh" | 3,328 | $8.8 | $14 |
| Haiku, "high" | 1,872 | $7.1 | $10 |
| **Total** | 5,200 | **about $16** | $24 |

## Stop rules

- Each run stops if its own spending passes its ceiling (Luna's read from its call log at the flex price, Haiku's from its batch ledger), or if the account balance falls below $60.
- A run with more than 10% of calls failed after retry is reported as not interpretable.
- **Watchers:** `scripts/a43/run_and_watch.py --run luna|haiku --detach`, logging to `runs/a43/watch_<run>.log`.

## Results (2026-10-27; registered analysis in `docs/a43_data/analysis.json`)

Both runs completed within their stop rules.
- **Luna:** 3,328 new calls, 272 failed after retry (8.2%, under the 10% limit). 264 of the 272 came from one burst of connection errors ("SSL record layer failure", about 02:05 to 02:20 EDT), not from flex's "temporarily unavailable" answers, so the resend added after the smoke test did not cover them. Failed calls abstain from the vote, as everywhere. $8.34 at the flex price, 157 minutes.
- **Haiku:** 1,872 new calls in two batches, none failed, no length-outs. $7.04, 12 minutes.
- **Total:** $15.38 (registered estimate about $16).

### Primary: the deep board minus the long judge alone

| | Boards | Deep board | Long judge alone | Difference [95% interval] | Tasks + / − | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, natural | 640 | 75.0% | 65.6% | **+9.4 [+6.6, +12.2]** | 38 / 4 | the deep board wins |
| Luna, planted | 192 | 75.0% | 65.6% | **+9.4 [+2.6, +16.2]** | 22 / 8 | the deep board wins |
| Haiku, natural | 468 | 70.5% | 58.1% | **+12.4 [+7.9, +16.9]** | 26 / 3 | the deep board wins |

### Secondary

- **The deep board against A40's medium board:** Luna +20.8 [+14.5, +27.0], planted +18.2 [+10.9, +25.5], Haiku +20.1 [+13.5, +27.4]. The deep board wins on all three.
- **Different answers per board:** the deep board's five judges give 2.04 (Luna), 2.02 (planted) and 2.11 (Haiku), against 2.72, 2.69 and 2.57 for A40's medium judges on the same boards.
- **Output tokens per board:** deep board 43,720 (Luna) and 66,059 (Haiku), against 21,765 and 38,547 for the medium board, and about 8,930 and 13,254 for the long judge alone (A41).
- **By the number of correct posted answers:** the gain over the long judge is largest where no posted answer was right on Luna (+13.2 points, against +6.6 to +8.0 elsewhere), and where none or one was right on Haiku (+14.0 and +14.8, against +7.9 and +9.7). Where no posted answer was right, the deep board still solves about half the boards.

| Correct posted answers | Luna boards | Deep board | Long judge | Medium board | Haiku boards | Deep board | Long judge | Medium board |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 234 | 58.1% | 44.9% | 25.6% | 164 | 48.8% | 34.8% | 15.9% |
| 1 | 188 | 75.5% | 68.6% | 54.3% | 135 | 80.0% | 65.2% | 57.0% |
| 2 | 126 | 91.3% | 83.3% | 79.4% | 93 | 82.8% | 73.1% | 78.5% |
| 3 or more | 92 | 94.6% | 88.0% | 92.4% | 76 | 85.5% | 77.6% | 78.9% |

### Predictions

1. **Wrong.** We expected a gain of about 2 to 6 points, smaller than the medium board's gain over a medium judge (A40: 12 points on Luna, 9 on Haiku), and possibly not distinguished. The gain is 9.4 points on Luna and 12.4 on Haiku, both clearly distinguished; on Haiku it is larger than the medium board's own gain. Deeper judges do agree more (prediction 3), but their wrong answers still scatter, so the plurality still finds the right one more often than any single judge.
2. **Right.** The deep board beats the medium board by about 20 points on both models.
3. **Right.** The deep judges give about 2.0 to 2.1 different answers per board, against 2.6 to 2.7.

### Post hoc checks (not registered; `scripts/a43/posthoc_a43.py`, `docs/a43_data/posthoc.json`)

- **Failures do not drive the result.** On the boards where all five deep judges answered (Luna 565 of 640, planted 157 of 192, Haiku 447 of 468) the primary is +9.2 [+6.3, +12.1], +7.6 [0.0, +15.1] and +12.3 [+7.7, +17.0]; different answers are 2.14 against 2.71 (Luna) and 2.08 against 2.55 (Haiku).
- **The long judge is an ordinary member.** Over readable answers the long judge is right 66.5% of the time on Luna and the new judges 63.8%; on Haiku 59.3% and 63.1%.
- **More judges keep helping up to five.** The plurality of k deep judges, averaged over every set of k of the five:

| k | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Luna, natural | 60.1% | 62.7% | 68.4% | 72.1% | 75.0% |
| Luna, planted | 58.0% | 61.0% | 68.1% | 73.7% | 75.0% |
| Haiku | 61.2% | 60.6% | 66.6% | 68.8% | 70.5% |

  (With two judges a tie goes to the first, so two adds little; k = 1 counts failed calls as wrong.)
- **Headroom:** at least one of the five deep judges is right on 86.6% (Luna), 90.6% (planted) and 87.6% (Haiku) of boards, so the plurality leaves 12 to 17 points that a better way of combining the five could in principle recover.

### What this adds to A41 and A42

- A41: one deep judge beats five medium judges. A43: five deep judges beat one deep judge by 9 to 12 points. Depth and breadth both pay, and they add.
- A single call cannot be made to think much longer than A41's long judge. Luna's "xhigh" is its top setting (A41: "high" averaged 7,350 output tokens, "xhigh" 8,930). Haiku given an explicit budget of 38,500 reasoning tokens (A41's "matched" setting) averaged 7,761 output tokens and scored 44.0%, below its 58.1% at "high". On these models, the deep board's extra thinking could not have been spent inside one call; it could only be spent across separate calls.
- A42 (test 1) showed that the same five judgments made in one context collapse to about one answer, so the gain from breadth needs separate calls, not just more text.
- Majority voting over independent samples is a known technique (self-consistency; "more agents" sampling-and-voting). What A43 adds is that it still pays on top of each model's deepest setting, on boards of other workers' proposals.
