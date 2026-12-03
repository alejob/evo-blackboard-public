# A33: the three roles evolving from pure voters on Claude Haiku 5.5 (registered 2026-10-10, before any call; the commit time is the registration time)

**Status: registered as proposed at 18:56:27 EDT (commit `8817926`); launched on Kevin's word, given at about 19:27 EDT: "Okay, do the 180."** See the launch note and Amendment 1 at the end. Exploratory. It changes no earlier result. It builds on A30 (pull request 30) and A32 (this branch).

## Why

The paper's three-role result (A28, GPT-6 Luna) is that groups starting as pure voters become boards where the board pays, and the boards gain a devil's advocate where the advocate pays, with neither spreading where voting is already right. A33 asks whether the same happens on a second model, with that model's own answers, its own trap tasks and its own thresholds.

A30 showed that Haiku's populations evolve the board where it pays (both registered measures met on ARC-AGI-2 cells). A32 measured the advocate on Haiku's banked pools.

## What is the same as A28, and what is Haiku's own

**Unchanged from A28** (the code is A28's, imported):

- **Rules** (`scripts/a28/common.evolve2`): two genes, the board (5 proposers and 5 deliberators against 10 voters) and the advocate (silent without a board). Population 12; every group a pure voter at generation 0; the top 4 kept by this generation's accuracy; the other 8 bred by uniform crossover with mutation 0.1 a gene; 12 generations; a random-parent control in lockstep.
- **Boards** (`scripts/a28/three_role_evolve.sample_boards`): each generation, 36 boards; a task drawn uniformly from the environment, then 10 of the model's own banked answers on it; voting is the plurality of the 10; the first 5 are posted.
- **Institutions** (`scripts/a23/common`): the plain board is 5 deliberators who read the 5 posted answers with reasons and confidence; the advocate board is A22's (1 advocate and 4 deciders), run where 3 or more posted answers agree, the plain board elsewhere. Each runs once per board per generation, shared by its copies and both arms.
- **Design:** two environments, Trap and Easy; 24 seeds; the two primaries and the secondary measures below.

**Haiku's own:**

- **Answers:** the 36,966 proposer answers Haiku has on file from A30 (at least 90 a task in both environments). No proposer call is made in this run.
- **Environments** (`docs/a32_data/haiku_task_classes.json`, fixed before A32 ran, by A25's rule on Haiku's own answers): **Trap, 35 tasks** (3 or more of 5 random answers agree on a wrong answer in at least 30% of boards); **Easy, 61 tasks** (not a trap, solo rate above .5). Luna had 13 and 49.
- **Seeds** 133101 to 133124; call-seed tag 133100.
- **Model and request** as in A30 and A32: Haiku 5.5 on Anthropic's endpoint, temperature 1.0, medium effort, 32,768 tokens.
- **Transport** (`scripts/a33/three_role_haiku.py`): the Batch API with the answer cache. All 48 populations advance together from one thread. Each pass queues, for every population, the calls its next generation needs (the plain boards' deliberators and the advocates; on the following pass the deciders, who read the advocate's case), sends them as one wave and waits. At most two waves a generation. The calls and the evolution are the ones a synchronous run would give: a test runs both ways on one cache and requires the same result with nothing sent twice.

## What Haiku's bank says to expect (A32)

On Haiku's 864 banked pools: on Trap tasks voting is right 11.9% of the time, the plain board 22.7%, the triggered advocate board 28.6%; on Easy tasks 99.0%, 98.5% and 97.9%.

**The advocate's gain on Trap is not established.** On the Trap tasks' consensus pools it is +7.8 points [−1.6, +17.0] (A32's go indicator, not met; Luna's was +9.5 [+2.5, +17.5]). Most of it sits on three tasks. This run is therefore a real test for the advocate, not a confirmation.

## Primaries (`scripts/a33/analyze_a33.py`)

From the selection arm, per environment and seed: S_board = the mean over generations 1 to 11 of the share of board groups (plain or advocate); S_adv = the mean over generations 1 to 11 (those with any board group) of the advocate's share among board groups.

- **P1, the board evolves where it pays:** the 24-seed mean of S_board(Trap) − S_board(Easy) is above **0.172**.
- **P2, the adversary evolves on top of the board where it pays:** the mean over seeds (both defined) of S_adv(Trap) − S_adv(Easy) is above **0.1949**.

Two primaries, so each threshold is the 97.5th percentile of its null, from A28's replay on Haiku's bank (`scripts/a32/replay.py`; `docs/a33_data/thresholds.json`; 3,000 replays per cell, seeds 20261014 and 20261015). P1's null: no institution pays (the board's and the advocate board's outcomes are voting's on another pool of the same task). P2's null: the advocate adds nothing (its outcome is the plain board's on another pool of the same task).

**Power** (same file):

| | At the banked effect | At half the effect | With the tasks resampled |
| --- | --- | --- | --- |
| P1, board | 1.00 | 1.00 | .96 |
| P2, advocate | .99 | .41 | .81 |
| Both | | | .78 |

- "At the banked effect" is the bar A32 registered (.80 for both): cleared.
- "With the tasks resampled" allows for the uncertainty in the bank itself: 1,000 worlds in which each environment's tasks are redrawn with replacement and one whole experiment is replayed in each. **About one run in five would miss the advocate primary even if the bank is a fair sample.**
- If the advocate in truth adds nothing on Haiku, P2 is met 2.5% of the time by construction.

## Secondary (descriptive, as A28)

Per environment the mean S values with seed bootstrap intervals; seeds with Trap above Easy; the shares of voters, boards and advocate boards by generation in both arms; final-generation counts; the sequence (the first generation at which boards reach half the selection arm, and at which advocates reach half of its boards); and the live payoffs on the run's own boards (board minus voting; advocate board minus plain board on consensus boards), task-clustered. The live advocate payoff on Trap will rest on far more boards than A32's 141 pools.

## Predictions, recorded before the run

1. P1 is met.
2. P2 is met.
3. On Trap the board reaches half the selection arm before the advocate reaches half of its boards, in most seeds where both happen.
4. At the last generation boards hold at least 75% of the Trap selection arm in most seeds, and less than 25% of the Easy selection arm on average.
5. On the run's own Trap consensus boards the advocate board is above the plain board (point estimate).

The replay's expected values: S_board .64 on Trap and .14 on Easy (boards 90% and 16% at the last generation); S_adv .42 on Trap and .10 on Easy. Luna's live contrasts were +0.605 and +0.384.

## What each outcome would mean

- **Both met:** the three-role sequence replicates on a second model with that model's own trap tasks.
- **P1 met, P2 not:** on Haiku the board evolves where it pays and the adversary does not reliably follow. With A32, that would say the advocate's value depends on the model: it needs trap tasks whose right answer is within the group's reach, and Haiku has few.
- **P1 not met:** unexpected given A30 and the bank; the write-up would say so and look for the cause.

## Cost and stop rules

- **Projected: about $180 at batch prices** (replay mean $179, 95th percentile over evolutionary paths $185), from the tokens Haiku's boards actually used on these tasks. About 133,000 calls. If every institution ran on every board in every generation the cost would be $247.
- **What could push it up:** A30's evolution came in 25% above its projection (boards spread faster than assumed, and retried calls went out at full price). Here the replay prices the spread itself, there are no proposer calls, and retried calls have been under 0.1% of board calls. A 10% overrun would be about $200.
- **Ceiling: $225** of this run's own spending, read from its batch ledger. **Balance floor: $60.** A run stopped by a rule keeps every answer already paid for and can be resumed (`--resume`) on Kevin's word; the ceiling is not raised without it.
- **Hold:** OpenRouter holds the maximum cost of each batch at submission (about $0.008 a request, about $85 for the largest wave) and settles to the real cost when the batch finishes.
- **Time:** about 24 waves. On 10 October waves took 5 to 35 minutes, so 4 to 10 hours; on 9 October one batch took 14 hours, so it could run a day or more.
- **Watcher:** `python scripts/a33/run_and_watch.py --detach`.

## Checks before launch

- `tests/test_a33_three_role_haiku.py`: the batch passes against a blocking run on one cache (same evolution, nothing sent twice, the first wave carries every population's boards); the whole pipeline with FakeModel and the analysis; the thresholds on file equal the ones the analysis uses.
- The full-size run (48 populations, 12 generations, 36 boards) was run offline with FakeModel on the real inputs: 20,736 board records, analysis read it.
- No live smoke test: a batch wave can take a day. The first wave is the check, guarded by the circuit breaker, the answer cache and the stop rules, as in A30's stage 2 and A32.

## Limits, stated now

- One more model, the same 158-task pool, the model's own classes: a replication of the mechanism, not of the task lists.
- The Trap environment is three times the size of Luna's and mostly made of tasks Haiku almost never solves, so accuracies there are low for every institution (voting about 7% task-weighted, plain board 11%, advocate board 15%). Selection works on small differences.
- Boards are drawn from banked answers, as in A28; no fresh proposals.

---

# Launch note and Amendment 1 (2026-10-10, committed before any call)

- **Kevin's word:** "Okay, do the 180." The design is the one registered above: 24 seeds, about $180 projected, ceiling $225, balance floor $60. Nothing in the design, the thresholds, the predictions or the analysis is changed.
- **Amendment 1, a safety stop.** The batch client's circuit breaker opens when too many requests come back without an answer; after that nothing more is sent and every further call fails at once. As first written, the run would then have gone on to read its boards from failed calls and finished with a result that meant nothing (no money would have been spent, and the count of failed calls would have shown it). The run now stops instead, before reading any board (`stop_if_breaker_open` in `scripts/a33/three_role_haiku.py`; a test opens the breaker and requires the stop with nothing read and nothing sent). It changes no call.

---

# Results (2026-10-11; run 2026-10-10 19:29:31 to 2026-10-11 00:58:43 EDT)

**The run.** 135,325 calls, as registered; 6 ran out of tokens and were retried; none failed after retry. 23 passes, 147 batches, 329 minutes. Cost: **$181.10** by the run's batch ledger, against $180 projected. The stop rules and Amendment 1's stop never fired. Data: `docs/a33_data/analysis.json` and `docs/a33_data/evolve/`.

## Primaries

| | Estimate | Threshold | Outcome | Seeds with Trap above Easy | Luna (A28) |
| --- | --- | --- | --- | --- | --- |
| **P1**, the board evolves where it pays | **+0.443** | 0.172 | **met** | 22 of 24 | +0.605 |
| **P2**, the adversary evolves on top of it where it pays | **+0.146** | 0.1949 | **not met** | 15 of 24 | +0.384 |

| Environment | Board share, generations 1 to 11 | Advocate share among boards | Last generation, selection arm: voters / plain boards / advocate boards | Last generation, control arm |
| --- | --- | --- | --- | --- |
| Trap | .678 [.617, .735] | .287 [.195, .396] | 9% / 57% / 34% | 56% / 31% / 14% |
| Easy | .235 [.154, .331] | .141 [.089, .201] | 71% / 25% / 4% | 57% / 22% / 21% |

Luna's values: board share .744 on Trap and .139 on Easy; advocate share among boards .495 and .111.

## The live payoffs on the run's own boards (task-clustered 95% intervals)

| | Haiku (this run) | Luna (A28) |
| --- | --- | --- |
| Trap: plain board minus voting | +6.6 [+2.7, +11.4] (9,119 boards: 13.1% against 6.5%) | +16.4 [+5.2, +29.9] |
| Trap, consensus boards: advocate board minus plain board | **+0.5 [−1.0, +2.5]** (4,388 boards on 35 tasks: 13.6% against 13.0%; 157 rescues, 133 losses) | +10.4 [+3.7, +17.8] |
| Easy: plain board minus voting | +0.2 [−1.0, +1.4] | +0.4 [−0.3, +1.2] |
| Easy, consensus boards: advocate board minus plain board | −0.2 [−0.8, +0.4] | −0.3 [−0.7, +0.2] |

**The advocate adds nothing measurable on Haiku's trap tasks.** A32's banked figure (+7.8 [−1.6, +17.0] on 141 pools) did not hold up on thirty times as many boards.

## Predictions

1. *P1 is met.* **Held.**
2. *P2 is met.* **Not held.**
3. *On Trap the board reaches half the selection arm before the advocate reaches half of its boards, in most seeds where both happen.* Held: both happened in 18 seeds, the board first in 13 (median generation 3 for the board, 5.5 for the advocate).
4. *At the last generation boards hold at least 75% of the Trap selection arm in most seeds, and less than 25% of the Easy selection arm on average.* The first half held (23 of 24 seeds); the second did not (28.8%).
5. *On the run's own Trap consensus boards the advocate board is above the plain board (point estimate).* Held by the letter (+0.5 points); not different from zero.

Against the replay: the board share was predicted at .64 on Trap and .14 on Easy and came in at .68 and .24; the advocate's share among boards was predicted at .42 and .10 and came in at .29 and .14. The replay was right about the board and too high on the advocate, for the reason the registration gave: the banked advocate gain was not established.

## Reading

- **The board half of the three-role result replicates on Haiku.** From pure voters, boards take 91% of the Trap selection arm by the last generation (23 of 24 seeds at 75% or more), while voters keep 71% on Easy. The control arms, which drift, end at 44% and 43% boards.
- **The adversary half does not.** Advocates are 29% of Trap's board groups against 14% on Easy. The contrast (+0.146) is below the threshold and close to what a gene that does nothing gives (the null's mean is +0.10: on Easy exact ties go to the genotype with more evaluations, which holds newcomers down, while on Trap a neutral gene drifts in).
- **This is the outcome registered above as "P1 met, P2 not".** Selection adopted the advocate on Luna, where it paid 10 points, and did not on Haiku, where it paid half a point. That is one model each, and it is a reading, not a test.

## Why the advocate does not pay on Haiku (descriptive; looked at after the results, not registered)

Trap consensus boards whose leading answer is wrong, split by whether the right answer is among the five posted:

| | Haiku: boards | Haiku: plain board → advocate board | Luna: boards | Luna: plain board → advocate board |
| --- | --- | --- | --- | --- |
| Right answer posted | 449 (11%) | 51.2% → 51.2% (0.0 [−7.8, +9.5]) | 1,530 (37%) | 51.5% → 73.5% (+22.0 [+9.0, +32.1]) |
| Right answer not posted | 3,641 (89%) | 1.7% → 2.2% (+0.5 [−0.4, +1.5]) | 2,598 (63%) | 8.7% → 12.2% (+3.5 [+0.9, +8.0]) |

Two things differ, not one.

- **Reach.** On Haiku's trap boards the right answer is on the board one time in nine; on Luna's, more than one time in three. The registration expected this.
- **The advocate itself.** Where the right answer is on the board, Luna's deciders reach it 22 points more often with an advocate. Haiku's reach it exactly as often with one as without. The registration did not expect this. The prompts and the board are the same; what differs is the model reading them.

By task, A32's gain survives on one task (2f0c5170: +36 points on 83 boards). On the other two that carried it the gain is +6 and +7 points (c92b942c, 73c3b0d8), and the task that carried A32's losses loses here too (1ae2feb7: −17 points on 84 boards).

## Limits

- One advocate prompt (A22's, written and tuned on Luna) and one model each. A different way of arguing against the leader might help Haiku; this run cannot say.
- Haiku's Trap environment is mostly tasks it almost never solves; every institution is below 15% there.
- The "why" table above was not registered and should be read as description.
