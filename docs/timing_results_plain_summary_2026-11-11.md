# The timing results in plain language (A41 to A51, as of 11 November 2026)

A short guide to the experiments on speed, for readers new to them. Each item gives the result and where the full record is.

- **Board:** five agents answer the puzzle on their own, then five more read all five answers and vote.
- **Single agent** (or "conversation"): one agent that keeps reconsidering its own answer in one conversation, with the same model and settings.

The paper's second claim is that parallel agents often beat serial reasoning because they are faster, not because they are smarter per token. These experiments test that claim.

## What one agent can do with more time

- **A41** (`docs/exploratory_a41_one_long_judge_2026-10-26.md`): one judge allowed to think harder beat the board's five medium-effort judges by 8 to 11 points, while writing a third to two-fifths as many tokens.
- **A46** (`docs/exploratory_a46_one_context_at_group_budget_2026-10-29.md`): one agent reconsidering in one conversation was not distinguished from five independent deep judges (Luna +1.4, Haiku +6.2 points, both intervals including zero). It wrote about half (Luna) and a third (Haiku) of their tokens. This is why the claim that groups beat depth was dropped.

## Who answers sooner

- **A47** (`docs/exploratory_a47_timed_replay_2026-10-29.md`): the single judge took 1.68 times as long as the group on Luna and 1.33 times on Haiku. Their accuracy was not distinguished. The group spent 2 to 3 times as much total call time.
- **A48** (`docs/exploratory_a48_end_to_end_timed_2026-10-29.md`): starting from the bare puzzle, the conversation took 1.60 times as long as the board on Luna. On Haiku the two were not distinguished (0.89).

## Who has the better answer at the same moment

D is the board's accuracy minus the accuracy of the single agent's latest answer at the moment the board finishes.

- **A49** (`docs/exploratory_a49_time_matched_2026-10-29.md`): +7.0 (Luna) and +14.1 (Haiku) points on 36 tasks. Both intervals include zero, so there were too few tasks to tell.
- **A50** (`docs/exploratory_a50_screened_time_matched_2026-10-30.md`), on newly screened tasks no experiment had used:
  - D was +15.0 [+6.7, +23.8] on Luna and +17.5 [+8.8, +26.3] on Haiku.
  - Pooled with A49: +12.6 and +16.8, both above zero.
  - The single agent levelled off and never reached the board's accuracy within 16 rounds.
  - By the board's finish, the board had written about four times as many tokens.
- **Stopping early** (`docs/exploratory_timing_stop_rules_posthoc_2026-11-02.md`, post hoc): the board can stop as soon as three of its five votes agree and still give the same answer. That cut the wait by 26% (Luna) and 18% (Haiku) in A47, and by 7 to 8% in A50.
- **Gemma's reviewers** (`docs/posthoc_a40_gemma_timing_2026-11-09.md`, post hoc): five reviews in sequence took 3.8 times as long as the board's five judges working at once, for the same work. When the sequence votes over its five verdicts, it also matches the board's accuracy.

## On hardware we own (A51, Gemma on Cerberos, registered)

Every result above used commercial APIs, where calls sent at once run on someone else's spare hardware. A51 ran on Alejandro's GPUs. The report is `docs/a51_cerberos_results_2026-11-11.md`, in pull request 59 until it is merged.

- **One problem at a time per GPU:** D = +8.6 [+1.0, +16.2].
- **Three and six problems sharing each GPU:** the board slowed from 1,054 to 1,980 seconds but stayed ahead (+10.5 and +15.2).
- **With the GPU kept full,** the single agent got through 3.9 times as many problems per GPU-hour as the board. In right answers that is about three times as many: 15.6 against 5.1 per GPU-hour.
- **Caveat:** the servers did not replay seeded requests identically, so differences between loads cannot be put down to load alone.

## Bottom line

- **Speed.** Parallel agents turn spare hardware into speed. At the moment the board finishes, its answer is better: on Luna and Haiku through APIs, and on Gemma on our own GPUs.
- **Compute.** The speed costs about 2 to 4.5 times the work. When hardware is the limit, one agent gets more right answers per GPU-hour.
- **Open question for the paper.** At the judging step, one agent given time matched the group (A41, A46). Starting from the bare puzzle (A50), it levelled off below the board within 16 rounds. The paper has to explain the difference.
