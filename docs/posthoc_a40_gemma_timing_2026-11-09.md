# Post hoc: the board's judging step against the sequential chain, timed, on A40's Gemma boards (no new calls)

**Status:** post hoc and descriptive. No model calls. The measures were proposed on 2 November, before the timing export existed, and are the ones its README describes.

**Input:** Alejandro's per-call export from the registered A40 Gemma run on Cerberos (PR #57, `docs/a40_data/gemma_call_timing.csv`): 592 boards on 37 problems from 35 ARC tasks, 5,328 calls, no prompts or answers. Each board has five judges (slots 0 to 4) and four reviewers (slots 1 to 4). Judge 0 is also the chain's first verdict.

**Script and output:** `scripts/a40/gemma_timing_posthoc.py` writes `docs/a40_data/gemma_timing_posthoc.json`. A separate recompute from the CSV gives the same two ratios to three decimals.

## Measures

- **Board:** the slowest of the five judges' call durations. The judges run at once, so the step lasts as long as the slowest.
- **Chain:** judge 0's duration plus reviewers 1 to 4. Each reviewer needs the verdict before it, so the five calls add up.
- **R:** the sum of chain times over the sum of board times. The interval is 95%, from 4,000 bootstrap draws clustered on ARC task (seed 20261026).
- **The same ratio in output tokens:** the slowest judge's completion tokens against the chain's total. If every call decodes at the same speed, this is the time ratio with the run's load taken out.

## Result

| | Board (judging step) | Chain (five reviews) | Chain over board [95%] | Boards where the chain is slower |
| --- | --- | --- | --- | --- |
| Seconds, mean (median) | 654 (603) | 2,463 (2,344) | **3.77 [3.46, 3.99]** | 591 of 592 |
| Output tokens, mean | 10,288 (slowest judge) | 40,966 | **3.98 [3.93, 4.04]** | 592 of 592 |

- **Same work, a quarter of the time.** The five judges together write 42,195 output tokens per board and the chain 40,966, so the two use about the same work. The board's step ends when its slowest judge does.
- **Same accuracy when the chain votes.** In A40 the chain's plurality over its five verdicts matched the board (63.0% against 63.3%; +0.3 [−2.5, +3.6]). The chain's last verdict, the registered answer, is lower (52.0%). Either way the chain needs all five calls.
- **Medians agree.** The median board's ratio is 3.93 in seconds and 4.03 in tokens.

## Cautions

- **Not a race.** The run shared its GPUs with many other boards: calls took a median of about 8 minutes, at about 17 output tokens a second per stream. Durations include that load. The judges and reviewers ran under similar load (a median of 0.059 and 0.055 seconds per output token), and the token ratio, which removes it, gives nearly the same answer.
- **As run, waits included,** the chain's span was 4.9 times the board's. That span includes queueing between calls, so it measures the schedule rather than the method. We do not use it.
- **On a dedicated GPU** (A51's question), Alejandro's step 1 measured each stream about 10% slower with five requests in flight than with one. Applied to the token ratio, this projects a chain about 3.6 times as long as the board's judging step. That projection leaves out prefill, and it is not a measurement.
- Clustering on problem instead of task (37 units, as in A40's analysis) changes nothing material.
