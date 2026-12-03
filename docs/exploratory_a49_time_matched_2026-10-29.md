# A49: the board against the continuing conversation at the board's finish time, on new tasks (registered 2026-10-29, before any paid call)

Exploratory. Kevin approved this test at about $15 (relayed by the coordinator, 2026-10-29). The $15.00 hard cap covers everything, the smoke test included. It changes no earlier result. It builds on A48 (`docs/exploratory_a48_end_to_end_timed_2026-10-29.md`).

## Why

A48 timed the evolved board (5 proposers, then 5 deliberators who read every proposal with its reasons and confidence) from the raw task, against one agent reconsidering in one continuing conversation. After A48's results, the coordinator scored, post hoc, the conversation's latest answer that had finished by the moment the board finished (T_B):
- Luna: board 71.7%, conversation at T_B 39.2%, a difference of +32.5 [+16.7, +45.8];
- Haiku: board 61.4%, conversation at T_B 35.7%, a difference of +25.7 [+7.1, +44.3].

This suggests a refined speed thesis: **when the board finishes, its answer is better than the one the serial reasoner has reached by then.** That claim came from the evolution cells (HILL-12 and HILL-7) and was not registered. A49 tests it on other tasks, with the claim fixed before any paid call.

## Tasks

**Selection is on solve rate only.**
- **Benchmarks:** the same model and benchmark pairs as A48, Luna on ARC-AGI-1 and Haiku on ARC-AGI-2.
- **The middle band.** A task is in the middle band if its single-agent solve rate in that model's 10-agent reward-curve run is between 5% and 50%, inclusive. The runs are A10 for Luna and A30 for Haiku. The rate is the mean, over the curve's 3 pools, of right proposals out of 10. This is A38's definition (`scripts/a38/curve_intervals.py`, `middle`). It reproduces A38's committed counts: 37 tasks for Luna on ARC-AGI-1, and 15 for Haiku on ARC-AGI-2 (24 on ARC-AGI-1). The task atlas, which also counts each task's 10 confirmation pools, would give 33 and 12 instead; it is not used.
- **Excluded: every HILL cell of either model.** These are Luna's HILL-12 (`scripts/a10/split_hill12.json`), Haiku's HILL-7 (`scripts/a30/split_arc2_hill7.json`), and A30's Haiku ARC-AGI-1 HILL-12 (`scripts/a30/split_hill12.json`), which was defined but never evolved on. A48's tasks are exactly the first two cells.
- **The sample.** If more than 24 tasks were eligible for a model, a seeded sample of 24 would be taken. If fewer than 10 are eligible for Haiku on ARC-AGI-2, Haiku's eligible middle-band tasks from ARC-AGI-1 (same exclusions) are added to reach up to 16, by a seeded sample if there are more than needed.
- **The result:**
  - **Luna:** 20 ARC-AGI-1 tasks (37 in the band, 17 of them in a HILL cell). Their mean solve rate in the curve run is 0.252.
  - **Haiku:** 16 tasks, mean solve rate 0.302. These are the 8 eligible ARC-AGI-2 tasks (15 in the band, 7 in HILL-7), plus 8 of the 9 eligible ARC-AGI-1 tasks, drawn by `stable_seed("a49sample", "haiku", "arc1")`. `18419cfa_00` was left out.
  - The lists, solve rates, eligible sets and pool order are in `docs/a49_data/tasks.json` (in this commit), written by `scripts/a49/time_matched.py --task-list`.

**What the registration states plainly (the coordinator's four points):**
1. **A design change made before registration.** The first rule also excluded every task used in A40 to A48. It left no eligible task on either model. A40 to A44 and A47 drew their boards from the confirmation lists, which cover the whole 5% to 50% region, and A45 replayed all 158 curve tasks. We found this before any paid call or commit. The rule was then changed to the one above, and the change is recorded here.
2. **Seen, but new for this claim.** These tasks appeared in A40 to A47 for other comparisons: judging boards of posted proposals, and offline replays of banked answers. None of those runs compared the board with a conversation solving from the raw task. The A48 post hoc claim came only from the HILL cells. So the tasks are new for this claim, though not unseen. Every call in A49 is fresh.
3. **Bias against the board.** Selection is on solve rate only. Excluding every HILL cell removes the tasks where the board pays most, which biases the test against the board. In the curve runs, on these very tasks, the board beat voting by 10 points on Luna (60% against 50%) and by 0 to 4 points on Haiku (62.5% against 58.3% on ARC-AGI-1; 75% against 75% on ARC-AGI-2). In A48, on the HILL cells, the gap was about 30 points.
4. **Haiku mixes two benchmarks.** Its primary result is pooled within the model; each benchmark is also reported separately, as descriptive.

## Arms (`scripts/a49/time_matched.py`)

A48's model, reasoning effort (medium), output limit (32,768 tokens), tiers, providers, request fields and prompts. Luna runs on OpenAI's standard tier through OpenRouter. Haiku runs pinned to Anthropic with no fallbacks, temperature 1.0, and no top_p or seed. Calls are synchronous, never batch. On each pool, the 5 proposers and the conversation's first round are launched at one instant, t0, and every attempt is timed as in A47 and A48.

- **B, the board** (the curves' `half_all_prc` at 10 agents). Five proposers make solo calls in the proposer format (grid, reasons, confidence). Then five deliberators are launched the moment all five proposers have returned, retries included. They use the curves' deliberator prompt, schema, visibility rule (each reads all five proposals in a shuffled order) and vote (the deliberators' plurality, ties to the earliest). **T_B = the latest end among the deliberators' attempts, minus t0.**
- **C, the conversation** (A48's).
  - **Round 1** is a solo call in the proposer format.
  - **Each later round** carries every earlier round back, with the model's reasoning as the provider returns it, followed by A48's continuation message ("Reconsider the task from scratch. Check the rule behind your answer against every worked example, cell by cell. Consider whether another answer fits the worked examples better. Then reply in the same JSON format as before, with your final answer for the test input.").
  - **The 8-round cap is dropped.** After each answered round: if the board has finished and that round ended after T_B, C stops; otherwise it starts another round. So C runs every round that ends before the board finishes, plus the one round that straddles T_B.
  - **Hard cap of 16 rounds.** A round that fails after its one retry ends the conversation, as in A46 and A48.
- **No voting arm and no extra solvers.**
- **Seeds.** Every request seed is `stable_seed("a49", role, model, task, pool, slot or round)`, with roles "cal" (proposers), "del" (deliberators), "vis" (the order a deliberator reads the proposals in) and "seq" (C's rounds). `one_call`'s retry adds 50,021. The smoke test uses "a49smoke". A48 used "a48" and "a48smoke", so no request repeats A48's. Luna's requests carry the seed; Haiku's carry none.
- **Pools.** Every (task, pool) up to 8 per task, in one fixed shuffled order per model (`stable_seed("a49order", model)`). A run with P pools per task takes the pools with index below P, in that order.
- **Pool concurrency: 14 pools in flight,** so 84 calls in flight at the start of each pool (5 proposers and C), close to A48's 88. A pool holds its slot until both arms are done. One model runs at a time.

## Primary measure (fixed before any paid call)

Per model: **D = board accuracy − the accuracy of C's latest round that ended at or before T_B.**
- A pool where no round of C had ended by T_B counts as no answer, scored wrong.
- The 95% interval resamples tasks (all pools of a sampled task together): A40's `clustered`, seed 20261026, **4,000 draws**.
- **Sensitivity:** D on the pools where some round of C had ended by T_B (pools without one excluded).
- A separate script (`scripts/a49/recompute_d.py`) recomputes D, its sensitivity and R_CB from the raw launch and attempt records and the raw call records (each call's answer and whether it was exact). It shares no code with the runner or the analysis, and is run before the primary is trusted.

## Readings, fixed in advance

- **D's interval above 0 on both models:** the board has the better answer when it finishes, on new tasks; the refined speed thesis holds.
- **D's interval below 0 on a model:** the conversation is ahead at matched time on that model.
- **Otherwise:** not distinguished on that model, reported model by model.

## Prediction (written before any paid call; not to be changed after the smoke test)

**D above 0 on both models, about +10 to +25 points on each, with both intervals above 0, so the expected reading is "the refined speed thesis holds". Haiku is the less certain of the two: fewer tasks and pools, and two benchmarks.**

The reasoning:
- **The board's level.** In the curve runs, on these very tasks, the board was right 60% of the time on Luna and about 69% on Haiku (62.5% on its ARC-AGI-1 tasks, 75% on its ARC-AGI-2 tasks). The solo rates were 25% and 30%.
- **Where C stands at T_B.** In A48, C at T_B was about 17 points above a single solve on Luna (39.2% against 22.5%) and about 11 points on Haiku (35.7% against 24.3%). Carrying those gains over puts C at T_B near 42% on Luna and 41% on Haiku here, against boards near 60% and 69%.
- **What pulls D toward zero.** Outside the HILL cells the board's lead over voting is smaller (10 points on Luna, 0 to 4 on Haiku, on these tasks). And where single agents already agree, a conversation that keeps checking its answer can catch up. Both shrink D, most on Haiku's ARC-AGI-2 tasks, where the board and voting tied in the curve.

## Secondary (all descriptive)

- C's accuracy after round k, against its mean elapsed time (the end of round k, minus t0), with the board's (accuracy, mean T_B) point beside it. Accuracy after round k is given two ways: carried forward over all pools (a conversation that stopped earlier keeps its last answer; one with no answered round is wrong), and among the pools that reached round k.
- C's accuracy at its final round (the one that straddles T_B, or round 16).
- The first round at which C's carried-forward accuracy reaches the board's, if any, and the mean time to that round.
- Output tokens per pool spent by each arm up to T_B: the board's 10 calls, and C's rounds that ended by T_B (and all of C's rounds).
- R_CB at the board's finish: Σ (end of C's stopping round) / Σ T_B, with its interval. It is at least 1 by construction and measures how far past the board's finish the straddling round ran. It is recomputed from the raw timing records.
- Haiku's ARC-AGI-2 and ARC-AGI-1 tasks separately; C's rounds, its matched round, and how it stopped.
- Checks: the launch (the proposers' dispatch skew, C's offset, the deliberators' start after the last proposer), retries and failures, provider, service tier and price ratio by arm, and call duration on tokens.

## Budget, sizing rule and stop rules (registered)

- **Smoke test:** the first 2 pools of each model's registered order, with the salt "a49smoke", real API, the full protocol. It is not part of the analysis. The balance is checked first.
- **Projected cost per pool, per model:** the larger of the smoke pools' mean reported cost and A48's measured cost per pool for the same two arms (the board plus its 8-round conversation: Luna $0.044, Haiku $0.080). A48's smoke projection was pulled down by one very easy task, hence the floor.
- **Shares and ceilings.** The full-run budget is $13.50 minus the smoke spend, split into two equal shares; each model's ceiling is its share.
- **P, the pools per task.** For each model, P is the largest value from 3 to 8 (the same on every task of that model) such that P × tasks × projected cost per pool, plus 7 projected pool costs (half the pools in flight, as an allowance), is at most the model's ceiling.
  - If one model fits 8 with money left over in its share, the rule is not changed for the other.
  - If a model does not fit 3 within its share, it may use the other model's unused share; if it still does not fit 3, it is not run, and this is reported.
- **The runner** launches no new pool once the model's measured spend, plus half a projected pool cost for each pool in flight, reaches its ceiling. Pools in flight finish.
- **Hard caps.** The watcher ends a model's run at once if its own spend passes its hard cap (ceiling + $0.74). The hard caps and the smoke spend add up to at most $14.98, so the total can never pass $15.00. A model that reaches its hard cap is stopped and reported.
- **Failures.** A model's run stops launching pools if more than 5% of finished calls have failed after their retry (checked once at least 50 have finished). This is reported.
- **Balance.** No launch unless the balance exceeds $60 plus the run's hard cap. The watcher checks the balance every 2 minutes: a STOP file (no new pools) under $62, and the run ends at once under $60. A30's functions are used, which never print the key.
- **Watchers.** `python scripts/a49/run_and_watch.py --run <model> --detach`, one model at a time, under `caffeinate -i`, logging to `runs/a49/watch_<model>.log` and writing a done-file. The settings (P, ceiling, allowance, hard cap) are written into the watcher's `RUNS` by an addendum commit before the full run.
- **Spend** is OpenRouter's reported cost per attempt, in each run's own ledger.

## Fake test (2026-10-29, offline, the full design)

`--mode fake` was run on every registered pool of both models at the maximum of 8 per task (160 Luna pools, 128 Haiku pools). It used A48's timed fake transport, with every 37th call made to fail.
- **The launch held.** The proposers' dispatch skew was at most 3.7 ms. C's offset from t0 was at most 3.4 ms. The last deliberator went out at most 17.3 ms after the last proposer returned, with 84 threads starting together.
- **The stop rule held.** Every conversation stopped on the round that straddled T_B.
- **The rest of the pipeline ran.** The retries ran: 1 call on Luna and 2 on Haiku failed after retry. The analysis and the separate recompute agreed on D, its sensitivity and R_CB to four decimals.

**Unit tests** (`tests/test_a49_time_matched.py`) check:
- the launch and the board's two stages;
- that C stops on the round that straddles T_B, and the scoring of its latest round by T_B;
- a pool with no round by T_B, and the 16-round cap;
- a failed round, and a proposer retried before the deliberators start;
- the prompts and salted seeds;
- the registered task lists redrawn exactly (and A38's counts);
- the nested pools;
- D and its bootstrap;
- the analysis against the separate recompute;
- the ceiling stopping new pools (where the ARC data exist).

A46's, A47's and A48's tests pass unchanged.

## Smoke test and sizing (2026-10-29, appended before the full run; nothing above is changed)

- **Smoke test:** the first 2 pools of each model's registered order, salt "a49smoke", real API, the full protocol, both models at once, 22:57 to 23:02 Chile time (`runs/a49/smoke_luna`, `runs/a49/smoke_haiku`; not part of the analysis). Balance before: $707.22.
  - **Luna:** 32 calls, none failed or retried.
    - Pool dc2aa30b_00 #5: T_B 266.5 s; C ran 7 rounds; its 6th ended at 251.3 s and its 7th, the straddling round, at 272.8 s.
    - Pool d017b73f_00 #0: T_B 196.8 s; C ran 5 rounds, matched at round 4.
    - Neither the board nor C was right on either pool.
    - $0.1148 as reported ($0.0574 a pool).
  - **Haiku:** 48 calls, none failed; one call needed a second HTTP attempt.
    - Pool 136b0064_00 #5: T_B 93.0 s. C's later rounds were 2 to 4 s each, so it hit the 16-round cap at 81.4 s, before the board finished; its matched round is 16.
    - Pool 45a5af55_00 #2: T_B 121.3 s; C ran 12 rounds, matched at round 11. The straddling round took 45 s (it was the call with the second HTTP attempt).
    - The board was right on both pools; C at T_B on one.
    - $0.1787 as reported ($0.0893 a pool).
  - **Launch:** the proposers' dispatch skew was 0.4 to 0.5 ms, and C's offset from t0 0.3 to 0.6 ms. The deliberators went out 0.4 to 2.2 ms after the last proposer returned.
  - **Reasoning:** returned on every Luna round, and on 25 of 28 Haiku rounds (the 3 others were late rounds with no reasoning, as in A48).
  - **Transport:** every call reports OpenAI or Anthropic and service tier "default", and its reported cost equals its tokens at the tier's prices (ratio 1.000 on all 80).
- **Sizing rule:**
  - Smoke spend: $0.2934. Each model's share is ($13.50 − $0.2934) / 2 = $6.6033, so each ceiling is **$6.60** (rounded down to the cent).
  - Projected cost per pool: Luna $0.0574 (the smoke mean, above A48's floor of $0.044), Haiku $0.0893 (the smoke mean, above the floor of $0.080).
  - **P = 5 pools per task for Luna** (100 pools, 20 tasks; $5.74 projected, $6.14 with the 7-pool cushion; 6 pools would need $7.29).
  - **P = 4 pools per task for Haiku** (64 pools, 16 tasks; $5.72 projected, $6.34 with the cushion; 5 would need $7.77).
- **Allowance** per pool in flight, half a projected pool cost: Luna $0.0287, Haiku $0.0447. **Hard caps** (ceiling + $0.74): $7.34 each. With the smoke spend, at most $14.97.
- **Order:** Haiku first, then Luna, one model at a time (`scripts/a49/run_and_watch.py`, settings in its `RUNS`).

## Results (appended 2026-10-29, 23:40 Chile time, after both runs; analysis as registered; nothing above was changed)

### The runs

- **Haiku:** 64 pools (16 tasks, 4 each), 23:03 to 23:11 Chile time (UTC−3), 8.2 minutes. 1,284 calls (320 proposers, 320 deliberators, 644 conversation rounds). None failed or was retried, and the HTTP client never needed a second attempt. $4.810 as reported ($0.075 a pool).
- **Luna, standard tier:** 100 pools (20 tasks, 5 each), 23:12 to 23:29, 16.9 minutes. 1,529 calls (500, 500 and 529 rounds). None failed or was retried. $3.453 as reported ($0.035 a pool).
- **Spend:** smoke $0.293, Haiku $4.810, Luna $3.453: **$8.556 in all**, under the $15.00 cap. No stop rule fired, and no pool was skipped.
- **Transport:** every call reports OpenAI (Luna) or Anthropic (Haiku) and service tier "default", at the tier's price (ratio 1.000 on all 2,813).
- **Launch:**
  - Luna: the proposers' dispatch stamps were 1.8 ms apart on average (at most 9.5), and C's first round went out 1.8 ms after t0 (at most 5.4). The deliberators went out 1.1 ms (first) and 4.1 ms (last) after the last proposer returned, at most 9.5 ms.
  - Haiku: 2.1 ms (at most 31.4), 2.5 ms (at most 40.2), and 0.8 and 2.7 ms (at most 11.4).
- **The conversation:**
  - **Luna** ran 5.3 rounds on average (median 4). 97 conversations stopped on the round that straddled T_B, and 3 hit the 16-round cap before the board finished. Its latest round by T_B was round 4.3 on average.
  - **Haiku**, whose later rounds are short, ran 10.1 rounds on average (median 9.5). 52 stopped on the straddling round and 12 hit the cap before the board finished; its latest round by T_B was round 9.3 on average.
  - **Every pool had a round of C ended by T_B,** so the registered sensitivity (pools without one excluded) equals the primary on both models.
  - **Reasoning** was returned on every Luna round and on 87.7% of Haiku's. As in A48, Haiku answered some late rounds without reasoning.
- **The separate recompute** from the raw launch, attempt and call records gives the same D, sensitivity and R_CB to four decimals on both models (`docs/a49_data/recompute_d.json`).
- **Data:**
  - `docs/a49_data/analysis.json`;
  - rows, launches, summaries, the timed attempt records (without response bodies), and the call records with each answer replaced by a short hash (enough to recount the vote) in `docs/a49_data/{luna,haiku}_*`, plus the smoke summaries;
  - the full logs in `runs/a49/`.

### Primary: the board against the conversation's answer at the board's finish

| | Pools (tasks) | Board | Conversation at T_B | **D**, board − conversation at T_B [95%] | Tasks + / − | Reading |
| --- | --- | --- | --- | --- | --- | --- |
| Luna, ARC-AGI-1 middle band | 100 (20) | 50.0% | 43.0% | **+7.0 [−6.0, +21.0]** | 7 / 4 | not distinguished |
| Haiku, pooled | 64 (16) | 62.5% | 48.4% | **+14.1 [−3.1, +29.7]** | 9 / 3 | not distinguished |
| Haiku, ARC-AGI-2 (descriptive) | 32 (8) | 62.5% | 50.0% | +12.5 [−12.5, +37.5] | 4 / 2 | |
| Haiku, ARC-AGI-1 (descriptive) | 32 (8) | 62.5% | 46.9% | +15.6 [−6.3, +34.4] | 5 / 1 | |

**By the registered readings: not distinguished on either model, reported model by model.**
- On both models the board's answer at its finish was better on average than the conversation's latest answer by then, by 7 points on Luna and 14 on Haiku, and on more tasks than not.
- But neither interval excludes 0.
- **Sensitivity** (pools with no round of C by T_B excluded): identical, since there were none.
- **On these tasks, the refined speed thesis is not confirmed.** A48's post hoc gaps on the HILL cells (+32.5 and +25.7) are not reproduced at that size.

### Secondary (descriptive)

**The conversation's accuracy after round k, against its mean elapsed time.** The first number is accuracy carried forward over all pools (a conversation that stopped earlier keeps its last answer). The bracket gives the pools that reached round k and the mean end time of round k among them.

| Round k | Luna: accuracy (pools reached, mean seconds) | Haiku: accuracy (pools reached, mean seconds) |
| --- | --- | --- |
| 1 | 28.0% (100, 44.1 s) | 37.5% (64, 36.4 s) |
| 2 | 40.0% (100, 74.8 s) | 51.6% (64, 51.5 s) |
| 3 | 42.0% (92, 91.9 s) | 48.4% (64, 59.2 s) |
| 4 | 45.0% (65, 92.0 s) | 48.4% (60, 64.5 s) |
| 5 | 48.0% (44, 104.7 s) | 48.4% (56, 70.2 s) |
| 6 | 48.0% (29, 117.1 s) | 46.9% (52, 74.7 s) |
| 8 | 48.0% (16, 130.2 s) | 48.4% (40, 86.1 s) |
| 10 | 48.0% (10, 146.6 s) | 50.0% (32, 91.3 s) |
| 12 | 48.0% (8, 139.7 s) | 51.6% (25, 98.7 s) |
| 14 | 49.0% (6, 139.1 s) | 51.6% (22, 104.4 s) |
| 16 | 49.0% (3, 155.0 s) | 51.6% (16, 113.5 s) |
| **The board** | **50.0% at a mean T_B of 110.8 s** (median 86.2; proposers done at 62.4) | **62.5% at a mean T_B of 89.3 s** (median 84.6; proposers done at 50.1) |

(All 16 rounds for both models are in `analysis.json`.)
- **The conversation gains most in its second round** (Luna +12 points, Haiku +14), then levels off: Luna at 48% to 49% from round 5, Haiku at 47% to 52% from round 2.
- **Its carried-forward accuracy never reached the board's** on either model, in up to 16 rounds. So there is no first round at which it does.
- **At its final round** (the straddling round, or round 16) the conversation was right 49.0% of the time on Luna and 51.6% on Haiku, against the board's 50.0% and 62.5%.
- **On Luna** the gap at the end is 1 point, which is why D is small: by the time Luna's board finished, its conversation had already had its second round, where most of its gain lies.

**Output tokens up to T_B, per pool:**
- Luna: the board 42,845; the conversation's rounds ended by T_B 10,606 (13,455 including the straddling round).
- Haiku: the board 79,397; the conversation 19,032 (19,883).
- The board does about 4 times the conversation's work in the same wall-clock time.

**R_CB at the board's finish** (Σ end of C's stopping round / Σ T_B): Luna 1.12 [1.07, 1.16], Haiku 0.99 [0.97, 1.01].
- The registration called this "at least 1 by construction". That holds for pools that stopped on the straddling round, but not for the 3 Luna and 12 Haiku conversations that hit the 16-round cap before the board finished. Those pull Haiku's value just under 1. On the pools that stopped on the straddling round, that round ended 13% past the board's finish in aggregate on Luna (97 pools) and 2.5% on Haiku (52 pools). So the cap bound on a fifth of Haiku's pools, but only after round 16, and Haiku's accuracy was flat from round 2.
- Recomputed from the raw timing records by separate code: the same to four decimals.

**Checks:**
- **Duration is linear in output tokens, at the same speed in every arm** (R² 0.95 to 0.99): Luna 9.4 to 9.8 s per 1,000 output tokens, Haiku 3.9 to 4.0 s, with overheads of 1.2 to 2.0 s (Luna) and 2.8 to 4.3 s (Haiku).
- **Cost per pool as billed:** Luna $0.012 proposers, $0.014 deliberators, $0.009 conversation; Haiku $0.024, $0.021, $0.030.

### The prediction

The registered prediction was D above 0 on both models, about +10 to +25 points each, with both intervals above 0, so the reading "the refined speed thesis holds".
- **It is not supported.**
- Both point estimates are positive. Haiku's +14.1 is inside the predicted range; Luna's +7.0 is below it.
- But neither interval excludes 0, so the reading that fired is "not distinguished" on both models.
- **What the prediction overestimated was the board, not the conversation.**
  - The conversation at T_B was about where predicted (43.0% on Luna against about 42% predicted; 48.4% on Haiku against about 41%).
  - The boards were below their curve accuracy on these same tasks: 50.0% against 60% on Luna, and 62.5% against about 69% on Haiku.

### What this means

- **On tasks of middling difficulty, outside the cells where the board pays most, the board's answer at its finish is not reliably better than the serial reasoner's answer by then.** The gaps (+7 and +14 points) favour the board and agree in direction with A48's post hoc gaps on the HILL cells, but they are about a fifth (Luna) and a half (Haiku) as large, and not distinguished from 0 at these sample sizes.
- **The refined speed thesis therefore rests, for now, on the HILL cells.** These are the tasks where the board's accuracy premium is large, so the board's answer would beat a serial reasoner at any time, not just at T_B.
- **What A49 does show on both models:** a conversation of up to 16 rounds levels off after its second round and does not reach the board's accuracy. Luna came within a point of it (49.0% against 50.0%); Haiku stayed 11 points short (51.6% against 62.5%).

### Caveats

- **Small samples:** 20 and 16 tasks, 100 and 64 pools. An interval about ±13 to ±16 points wide could not resolve gaps of the size seen. The registered sizing gave 5 and 4 pools per task within the $13.50 projection, and the run cost $8.56.
- **Seen tasks.** These tasks were used in A40 to A47 for other comparisons (judging posted boards, offline replays). Every call here is fresh, and no earlier run compared these arms on them.
- **Haiku mixes two benchmarks** (8 ARC-AGI-2 and 8 ARC-AGI-1 tasks). Its two halves are similar (+12.5 and +15.6), each with a wide interval.
- **The 16-round cap** ended 12 of Haiku's 64 conversations (and 3 of Luna's 100) before the board finished. Their matched answer is their round-16 answer. Haiku's accuracy was flat from round 2, so more rounds would probably not have changed D much.
- **One evening sample** (Thursday, 23:03 to 23:29 Chile time), one model after the other, 14 pools in flight, on a key shared with other work.
