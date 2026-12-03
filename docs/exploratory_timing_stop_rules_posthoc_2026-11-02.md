# When can the board stop? Its answer as the judges finish, on A47, A49 and A50 (post hoc, 2026-11-02)

Post hoc and not registered. Kevin's go, 2026-11-02: "Go ahead and do the accuracy. Run it." No model was called; everything below is recomputed from the committed records of A47 (`docs/exploratory_a47_timed_replay_2026-10-29.md`), A49 and A50 (`docs/exploratory_a50_screened_time_matched_2026-10-30.md`). It changes no earlier result.

## Question

A47 and A50 timed the group against one agent reconsidering in one conversation, with the group's answer taken when its last judge finished. The group therefore waits for its slowest member (on Luna in A47, four judges wrote 65,536 tokens without an answer, after 11 to 13 minutes each). How accurate is the group's answer at earlier moments, can it stop sooner without losing accuracy, and is it still ahead of the single agent at those moments?

## Method (`scripts/a50/posthoc_anytime.py`)

- **Boards.** A47: the 128 Luna and 78 Haiku natural boards, judging step only (five deep judges against the one-context judge, launched together). A49 and A50: every pool, the whole board from the bare puzzle (five proposers, then five `half_all_prc` deliberators), against the one-context agent launched with it.
- **When each voter finished and what it answered.** A47: each judge's end from t0 (the rows' `g_judge_end`, retries included) and its answer, from `docs/a47_data/<model>_judge_grids.jsonl`, added by this commit (`scripts/a47/export_judge_grids.py`: one record per judge attempt with a short hash of the grid, as A49's and A50's exports already do). A49, A50: each deliberator's last attempt end from t0 (the committed attempts and launches) and its hashed answer (the committed calls).
- **Rules for when the board answers.**
  - *Full* (registered): plurality of all five, ties to the lowest slot, at the last one's end.
  - *Three agree*: the moment three finished votes name the same grid. With five voters three is a guaranteed plurality, so the answer is always the full board's answer (the script asserts it). If three never agree, the board waits for all five.
  - *First K back*: plurality of the first K to finish, at the K-th end, K = 1 to 5.
  - *Proposers' vote* (A49, A50): the five proposers' plurality when the last proposer is back (T_P), with no deliberation.
- **The one-context arm at a moment t**: its latest answered round ended by t (A50's D rule; in A47, A46's last-turn rule applied at t); wrong before its first answer. **D** is the board's accuracy minus that arm's accuracy at the board's stopping moment, in points.
- **Checks before anything new.** On every board the full rule reproduces the logged answer and finish time (A47's `g_vote_correct` and `T_G`, A49's and A50's `b_correct` and `T_B`), and the one-context arm's answer at the board's finish reproduces A50's logged `c_tb_correct`. A47's conversation turns are timed from the committed attempt records. A scratch version reading the full local logs gave the same numbers.
- **Intervals**: task-clustered bootstrap, 4,000 draws, seed 20261102. Output: `docs/a50_data/posthoc_anytime.json`.

## Results

### Stopping when three agree: same answer, less waiting

| | Boards (tasks) | Wait, full (s) | Wait, three agree (s) | Time saved [95%] | Boards where it stopped early |
| --- | --- | --- | --- | --- | --- |
| A47 Luna | 128 (64) | 161.3 | 120.0 | 25.6% [15.9, 37.4] | 66% |
| A47 Haiku | 78 (39) | 72.2 | 59.3 | 17.9% [11.8, 24.9] | 65% |
| A50 Luna | 240 (60) | 111.6 | 103.7 | 7.1% [5.5, 8.8] | 63% |
| A50 Haiku | 240 (60) | 69.8 | 64.2 | 8.0% [5.8, 10.8] | 74% |
| A49+A50 Luna | 340 (80) | 111.4 | 104.6 | 6.1% [4.8, 7.6] | 58% |
| A49+A50 Haiku | 304 (76) | 73.9 | 68.2 | 7.7% [5.9, 10.0] | 71% |

- **A47's speed ratio.** R (the conversation's wait over the group's) goes from 1.68 to **2.26 [1.97, 2.57]** on Luna and from 1.33 to **1.62 [1.48, 1.78]** on Haiku, at the group's unchanged accuracy (73.4% and 66.7%).
- **Failures account for part of Luna's saving, not all.** 36% of Luna's saved seconds come from the 15 boards with a failed or retried attempt (including the length-outs); on the other 113 boards stopping at three agreeing still saves 21.3%, and R goes from 1.90 to 2.41. Haiku had no failed attempts.
- **A50 saves less** because about half of the board's time is the proposer step, which this rule does not touch: the saving is about a sixth of the deliberation step (7.9 of 50.1 seconds on Luna, 5.6 of 32.7 on Haiku).

### The first answers back are the weaker ones

| | First 1 | First 2 | First 3 | First 4 | All 5 | Average single voter |
| --- | --- | --- | --- | --- | --- | --- |
| A47 Luna: board % (s) | 57.0 (64) | 60.9 (78) | 64.1 (94) | 71.1 (115) | 73.4 (161) | 63.9 |
| A47 Haiku | 55.1 (37) | 57.7 (45) | 57.7 (51) | 64.1 (60) | 66.7 (72) | 59.5 |
| A50 Luna | 53.8 (86) | 58.8 (91) | 60.4 (96) | 64.6 (102) | 66.2 (112) | 57.4 |
| A50 Haiku | 59.2 (55) | 61.2 (58) | 67.9 (61) | 70.0 (64) | 70.4 (70) | 63.0 |

The fastest voter is less accurate than the average voter on all four, and the board's accuracy keeps rising as slower voters arrive. Stopping after a fixed number of answers gives up accuracy; stopping at agreement does not.

### The board is ahead at every stopping point

D, board minus the one-context arm at the same moment, in points:

| | Proposers' vote (T_P) | First 1 | First 3 | Three agree [95%] | Full [95%] |
| --- | --- | --- | --- | --- | --- |
| A47 Luna | | +50.0 | +35.2 | +35.9 [+25.8, +45.3] | +20.3 [+10.9, +29.7] |
| A47 Haiku | | +48.7 | +32.1 | +32.1 [+19.2, +44.9] | +17.9 [+5.1, +30.8] |
| A50 Luna | +14.6 (61.5 s; 47.1 vs 32.5) | +9.6 | +13.8 | +17.5 [+9.2, +25.8] | +15.0 [+6.7, +23.3] |
| A50 Haiku | +21.2 (37.2 s; 50.0 vs 28.8) | +10.4 | +16.3 | +18.3 [+9.6, +26.7] | +17.5 [+8.8, +25.8] |
| A49+A50 Luna | +14.4 | +6.8 | +11.8 | +15.3 [+8.3, +22.6] | +12.6 [+5.6, +19.8] |
| A49+A50 Haiku | +20.7 | +9.5 | +14.5 | +17.8 [+9.9, +25.3] | +16.8 [+9.2, +24.3] |

- **A47, time-matched for the first time.** A47's conversation eventually matched the group's accuracy (71.1% against 73.4% on Luna, 60.3% against 66.7% on Haiku), but at the moment the group finished it was at 53.1% on Luna and 48.7% on Haiku. Its first round, a single deep judgment, usually ends after the fastest of the five judges, so the early-rule D values in A47 mostly reflect the conversation not having answered yet.
- **A50's full-rule D** reproduces the registered +15.0 and +17.5 (its interval here is from 4,000 draws with this note's seed).

## Caveats

- Post hoc on runs registered for other questions; the stopping rules were chosen after seeing the registered results, though "three agree" has no free parameter and cannot change the answer.
- An early stop is replayed, not run: the remaining voters' calls were still in flight, so a live run would also save their tokens and the provider's time, which these numbers do not count.
- The proposer step is untouched: in A49 and A50 the deliberators start when the last proposer is back, and an earlier start would change what they see, which a replay cannot reproduce.
- Commercial APIs only (OpenAI's standard tier for Luna, Anthropic for Haiku), where parallel calls do not share hardware.

## Reproduce

```
python scripts/a47/export_judge_grids.py --runs <A47 run folder>   # only to rebuild the committed judge grids
python scripts/a50/posthoc_anytime.py
pytest tests/test_posthoc_anytime.py
```
